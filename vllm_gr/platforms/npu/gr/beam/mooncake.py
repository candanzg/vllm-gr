# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Opt-in same-host prefix sharing for a trusted, single-rank offline Beam worker.

Admission always reserves the full cold path. Only a validated GET can shorten
the worker's query. Physical IDs and scheduler accounting never cross processes.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
from time import perf_counter

import numpy as np

from vllm_gr.user_kv import USER_KV_EXTRA_ARG

logger = logging.getLogger(__name__)
_event: dict[str, object] = {}


def last_event() -> dict:
    """Diagnostics for a single in-process offline worker. No tokens or page IDs."""
    return _event.copy()


def _record(action, **fields):
    _event.clear()
    _event.update(action=action, **fields)


def _elapsed(start):
    return (perf_counter() - start) * 1000


def _prefix_key(namespace, model, cache, tokens):
    plane = next(iter(cache.caches.values()))
    layout = (
        "gr-v2-planar-v1",
        namespace,
        model.model,
        getattr(model, "revision", None),
        tuple(cache.caches),
        str(plane.dtype),
        tuple(plane.shape[2:]),
        len(tokens),
    )
    digest = hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode())
    digest.update(np.asarray(tokens, dtype="<i4").tobytes())
    return "gr-" + digest.hexdigest()


def _suffix_frame(frame, request, tokens):
    # All pending zero/copy operations have run before the HBM restore.
    result = copy.copy(frame)
    req = copy.copy(request)
    req.num_computed_tokens = tokens
    result.scheduled_new_reqs = [req]
    result.num_scheduled_tokens = {req.req_id: len(req.prefill_token_ids) - tokens}
    result.total_num_scheduled_tokens = result.num_scheduled_tokens[req.req_id]
    result.new_block_ids_to_zero = None
    result.kv_cache_block_copies = []
    return result


class MooncakePrefix:
    """One immutable prefix per key. The writer stages on its producing stream."""

    @classmethod
    def configured(cls):
        role = os.getenv("GR_MOONCAKE_ROLE")
        if not role:
            return None
        namespace = os.environ["GR_MOONCAKE_NAMESPACE"]
        port = int(os.environ["GR_MOONCAKE_PORT"])
        if role not in ("reader", "writer") or not namespace or not 1024 <= port <= 65535:
            raise ValueError("Invalid single-host Mooncake configuration")
        return cls(role, namespace, port)

    def __init__(self, role, namespace, port):
        self.role, self.namespace, self.port = role, namespace, port
        self.slot = self.store = self.cache = self.pending = None
        self.copy_ms = None

    def eligible(self, metadata):
        self.pending = None
        _record("disabled")
        items = metadata.session_init.items
        if metadata.user_kv_plan is not None or len(items) != 1:
            return False
        req = items[0].request
        params = getattr(req, "sampling_params", None)
        # A managed cold fallback can have no warm plan. Its identity still
        # belongs to the user cache, including on invalidation or a graph miss.
        extra = getattr(params, "extra_args", None)
        if extra is not None and USER_KV_EXTRA_ARG in extra:
            return False
        return getattr(req, "cache_salt", None) is None and not getattr(
            params, "skip_reading_prefix_cache", False
        )

    def _allocate(self, cache, count):
        if self.cache is not cache or self.slot is None or self.slot.capacity < count:
            from vllm_ascend_native.attention.host_pages import HostPages

            self.close()
            self.slot = HostPages(cache, count)
            self.cache = cache

    def prepare(self, runner, frame):
        self.pending = None
        self.copy_ms = None
        _record("disabled")
        if len(frame.scheduled_new_reqs) != 1 or len(frame.num_scheduled_tokens) != 1:
            return frame
        req = frame.scheduled_new_reqs[0]
        prompt = req.prefill_token_ids
        cache = runner.kv_cache
        if (
            cache is None
            or cache.block_size != 128
            or prompt is None
            or req.prompt_token_ids is None
            or len(prompt) != len(req.prompt_token_ids)
            or req.replay_start != 0
            or len(req.block_ids) != 1
            or getattr(req, "lora_request", None) is not None
            or getattr(req, "mm_features", None)
            or getattr(req, "prompt_embeds", None) is not None
            or frame.kv_cache_block_copies
            or frame.num_scheduled_tokens.get(req.req_id) != len(prompt) - req.num_computed_tokens
        ):
            return frame
        if req.num_computed_tokens:
            _record("local", tokens=req.num_computed_tokens, bytes=0)
            return frame
        count = (len(prompt) - 1) // cache.block_size
        # The tail also needs a private, valid page. An alias here would
        # overwrite a restored prefix during the residual Prefill.
        table = tuple(req.block_ids[0][: count + 1])
        if (
            count <= 0
            or len(table) != count + 1
            or any(type(p) is not int or not 0 < p < cache.num_blocks for p in table)
            or len(set(table)) != len(table)
        ):
            return frame
        pages = table[:-1]
        tokens = count * cache.block_size
        key = _prefix_key(self.namespace, runner.model_config, cache, prompt[:tokens])
        self._allocate(cache, count)
        assert self.slot is not None
        try:
            if self.store is None:
                from vllm_gr.v1.beam.mooncake_store import LocalStore, SocketPublisher

                path = os.getenv("GR_MOONCAKE_PUBLISH_SOCKET")
                if self.role == "writer" and path:
                    self.store = SocketPublisher(path, self.slot.tensor)
                else:
                    self.store = LocalStore(self.port, self.slot.tensor)
            nbytes = count * self.slot.page_bytes
            if self.role == "writer":
                self.pending = (key, pages, nbytes, tokens)
                return frame
            start = perf_counter()
            if not self.store.read(key, nbytes):
                _record("miss", key=key, tokens=0, bytes=0, store_ms=_elapsed(start))
                return frame
            store_ms = _elapsed(start)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            # No NPU write has started. Preserve the original cold execution.
            logger.warning("Mooncake lookup failed: %s", type(exc).__name__)
            _record("error", key=key, tokens=0, bytes=0)
            return frame
        # Device failures must propagate. A failed fence cannot authorize reuse.
        start = perf_counter()
        cache.apply_scheduler_updates(frame)
        self.slot.restore(pages)
        _record(
            "restored",
            key=key,
            tokens=tokens,
            bytes=nbytes,
            store_ms=store_ms,
            copy_ms=_elapsed(start),
        )
        return _suffix_frame(frame, req, tokens)

    def stage(self):
        if self.pending is not None:
            assert self.slot is not None
            start = perf_counter()
            self.slot.save(self.pending[1])
            self.copy_ms = _elapsed(start)

    def publish(self):
        if self.pending is None or self.copy_ms is None:
            return
        assert self.store is not None
        key, _, nbytes, tokens = self.pending
        self.pending = None
        start = perf_counter()
        try:
            self.store.write(key, nbytes)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("Mooncake publish failed: %s", type(exc).__name__)
            _record("error", key=key, tokens=0, bytes=0)
            return
        _record(
            "saved",
            key=key,
            tokens=tokens,
            bytes=nbytes,
            store_ms=_elapsed(start),
            copy_ms=self.copy_ms,
        )

    def close(self):
        if self.store is not None:
            self.store.close()
        self.store = self.cache = self.slot = self.pending = None
