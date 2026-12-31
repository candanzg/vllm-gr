# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""One pinned host slot for a complete prefix from an Ascend V2 KV pool."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from vllm_ascend_native.attention.kv_cache import PagedKVCache


class HostPages:
    """Synchronous, single-owner staging for full prompt pages.

    For n pages, tensor[:n * page_bytes] holds [layer, K/V, n, 128, heads,
    128] in native cache order, independent of the slot's capacity. The store
    must validate the page count, model and layout before restoring. Call on
    the producing stream and hold all pages until the call succeeds.
    """

    def __init__(self, cache: PagedKVCache, capacity: int) -> None:
        if type(capacity) is not int or not 0 < capacity < cache.num_blocks:
            raise ValueError("Host capacity must fit in the usable KV pool")
        layers = tuple(cache.caches.values())
        if not layers:
            raise ValueError("Empty KV cache")
        first = layers[0]
        if (
            first.device.type != "npu"
            or first.dtype not in (torch.float16, torch.bfloat16)
            or first.ndim != 5
            or first.size(0) != 2
            or first.size(1) < cache.num_blocks
            or first.size(2) != 128
            or first.size(3) < 1
            or first.size(4) != 128
            or any(
                not t.is_contiguous()
                or t.device != first.device
                or t.dtype != first.dtype
                or t.shape != first.shape
                for t in layers
            )
        ):
            raise ValueError("Expected homogeneous Ascend LBNHC KV pages")
        self.capacity = capacity
        self._num_blocks = cache.num_blocks
        self._planes = tuple(plane for layer in layers for plane in layer.unbind(0))
        self.page_bytes = first.stride(1) * first.element_size() * len(self._planes)
        self.tensor = torch.empty(
            capacity * self.page_bytes, device="cpu", dtype=torch.uint8, pin_memory=True
        )
        if not self.tensor.is_pinned():
            raise RuntimeError("Host KV storage must be pinned")
        # Copies and gather/scatter share one stream, so a single plane suffices.
        self._scratch = first.new_empty((capacity, *first.shape[2:]))
        self._failed = False

    def save(self, ids: Sequence[int]) -> None:
        """Pack pages in prompt order, synchronizing before host access."""
        self._move(tuple(ids), save=True)

    def restore(self, ids: Sequence[int]) -> None:
        """Restore an externally populated slot to local physical pages."""
        self._move(tuple(ids), save=False)

    def _move(self, ids: tuple[int, ...], *, save: bool) -> None:
        if self._failed:
            raise RuntimeError("Cannot reuse failed KV transfer buffers")
        n = len(ids)
        if (
            not 0 < n <= self.capacity
            or any(type(i) is not int or not 0 < i < self._num_blocks for i in ids)
            or len(set(ids)) != n
        ):
            raise ValueError("Expected distinct non-null logical KV page IDs within capacity")
        scratch = self._scratch[:n]
        host = self.tensor[: n * self.page_bytes].view(scratch.dtype).view(-1, *scratch.shape)
        stream = torch.npu.current_stream(scratch.device)
        try:
            contiguous = all(page == ids[0] + offset for offset, page in enumerate(ids))
            index = None
            if not contiguous:
                index = torch.tensor(ids, dtype=torch.long, device=scratch.device)
            for plane, block in zip(self._planes, host.unbind(0), strict=True):
                device = plane.narrow(0, ids[0], n) if index is None else scratch
                if save:
                    if index is not None:
                        torch.index_select(plane, 0, index, out=scratch)
                    block.copy_(device, non_blocking=True)
                else:
                    device.copy_(block, non_blocking=True)
                    if index is not None:
                        plane.index_copy_(0, index, scratch)
            stream.synchronize()
        except BaseException:
            # A partial transfer must never become a cache hit. Drain all
            # enqueued accesses before propagating the failure to the owner.
            self._failed = True
            stream.synchronize()
            raise
