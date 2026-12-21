# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Persist a preferred first vocabulary slice per loaded model and Decode geometry."""

from __future__ import annotations

import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any

import regex as re
import torch

from vllm_gr.logger import init_logger

logger = init_logger(__name__)

# Decode step, projection rows, K, vocabulary size and slice width.
SliceKey = tuple[int, int, int, int, int]

# Hashing reads the whole model once at load and after every weight update,
# so persistence is skipped for backbones larger than this.
MAX_DIGEST_BYTES = 8 * 2**30
# Cache directories of earlier weights are removed after this age.
DIGEST_RETENTION_SECONDS = 30 * 24 * 60 * 60
_DIGEST_NAME = re.compile(r"[0-9a-f]{64}")


def _cache_disabled() -> bool:
    value = os.environ.get("VLLM_GR_SLICE_ORDER_CACHE", "")
    return value.strip().lower() in ("0", "false", "no", "off")


def _weight_digest(model: torch.nn.Module) -> str | None:
    # Hash the actual loaded parameters, including the backbone. A checkpoint
    # path, parameter addresses and the head alone all survive some updates.
    from blake3 import blake3

    parameters = list(model.named_parameters())
    total_bytes = 0
    for name, tensor in parameters:
        if tensor.is_meta or not tensor.is_contiguous():
            logger.info(
                "Skipping Beam slice calibration cache: parameter %s is %s",
                name,
                "on the meta device" if tensor.is_meta else "non-contiguous",
            )
            return None
        total_bytes += tensor.numel() * tensor.element_size()
    if total_bytes > MAX_DIGEST_BYTES:
        logger.info(
            "Skipping Beam slice calibration cache: parameter bytes (%.1f GiB) exceed "
            "the %.1f GiB digest budget",
            total_bytes / 2**30,
            MAX_DIGEST_BYTES / 2**30,
        )
        return None
    digest = blake3(max_threads=4)
    for name, tensor in parameters:
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}\n".encode())
        # Empty and singleton dimensions can be contiguous with a non-unit
        # stride, which a dtype-changing view rejects. Keep transfers outside
        # this fallback so device failures still propagate.
        try:
            data = tensor.detach().view(-1).view(torch.uint8)
        except RuntimeError as exc:
            logger.info(
                "Skipping Beam slice calibration cache: cannot view parameter %s as bytes (%s)",
                name,
                exc,
            )
            return None
        for chunk in data.split(16 << 20):
            digest.update(chunk.cpu().numpy())
    return digest.hexdigest()


def _save(path: Path, index: int) -> None:
    # Separate files avoid read-modify-write races across steps or shapes.
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # os.open applies the process umask, unlike NamedTemporaryFile's 0600,
        # so workers under other OS users can read hints in a shared cache.
        temporary = path.parent / f".{path.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp"
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        with os.fdopen(descriptor, "wb") as tmp:
            tmp.write(f"{index}\n".encode())
        os.replace(temporary, path)
    except OSError as exc:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink()
        logger.warning("Could not persist Beam slice calibration: %s", exc)


def _prune_digest_directories(directory: Path, keep: str) -> None:
    # Directories for earlier weights accumulate across updates.
    cutoff = time.time() - DIGEST_RETENTION_SECONDS
    try:
        entries = list(directory.iterdir())
    except OSError:
        return
    for entry in entries:
        if entry.name == keep or not _DIGEST_NAME.fullmatch(entry.name):
            continue
        try:
            if not entry.is_symlink() and entry.is_dir() and entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry)
        except OSError:
            continue


class SliceOrderCache:
    """Read small hints at model load. Only the calibration transition queues I/O."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.hints: dict[str, int] = {}
        self._writer: ThreadPoolExecutor | None = None
        for path in directory.glob("*.hint"):
            try:
                if not path.is_file():
                    continue
                with path.open("rb") as stream:
                    raw = stream.read(32)
                index = int(raw)
                if raw == f"{index}\n".encode():
                    self.hints[path.stem] = index
            except (OSError, ValueError):
                continue

    def lookup(self, key: SliceKey) -> int | None:
        return self.hints.get("-".join(map(str, key)))

    def save(self, key: SliceKey, index: int) -> None:
        if self._writer is None:
            self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gr-slice")
        name = "-".join(map(str, key))
        try:
            self._writer.submit(_save, self.directory / f"{name}.hint", index)
        except RuntimeError as exc:
            logger.warning("Could not queue Beam slice calibration: %s", exc)

    def drain(self) -> None:
        if self._writer is not None:
            self._writer.shutdown()
            self._writer = None


def prepare_slice_cache(runner: Any) -> None:
    """Run after a complete load or in-place reload, outside graph capture."""
    from vllm_gr.config import resolve_candidate_width
    from vllm_gr.config.models import ConstraintMode, configured_constraint_mode
    from vllm_gr.ops.cuda.unconstrained_topk_mcap import warmup_flash_sliced
    from vllm_gr.v1.worker.cuda.decode_shapes import (
        admitted_decode_batch_sizes,
        decode_input_widths,
    )
    from vllm_gr.v1.worker.cuda.head_projection import (
        SLICE_AUTO,
        head_slice_plan,
        unconstrained_head_weight,
    )
    from vllm_gr.v1.worker.gr_context import _get_gr_config
    from vllm_gr.v1.worker.lm_head_cache import invalidate_slice_orders

    cfg = _get_gr_config(runner)
    settings = cfg.deployment
    if (
        settings.topk_select != "flash_sliced"
        or settings.head_slice != "auto"
        or cfg.beam_max_width is None
        or cfg.beam_max_decode_steps <= 1
        or configured_constraint_mode(cfg) is not ConstraintMode.NONE
    ):
        return
    weight = unconstrained_head_weight(runner)
    if weight is None:
        return
    # Admission uses the exact beam_batch_sizes allowlist even in eager mode,
    # and supported request width schedules can select any Decode input width
    # up to beam_max_width. Evaluate only those reachable Decode shapes before
    # paying for a model digest and cache lookup.
    batch_sizes = admitted_decode_batch_sizes(cfg, runner.vllm_config.scheduler_config)
    if not batch_sizes:
        return
    widths = decode_input_widths(cfg)
    reachable_rows = {batch * width for batch in batch_sizes for width in widths}
    min_rows = settings.head_slice_min_rows
    max_bytes = int(settings.head_slice_max_mb * 2**20)
    sliced_rows = [
        rows
        for rows in reachable_rows
        if head_slice_plan(
            rows,
            weight.shape[0],
            weight.element_size(),
            SLICE_AUTO,
            min_rows,
            max_bytes,
        )[0]
    ]
    if not sliced_rows:
        return
    # Kernel readiness is independent of whether calibration hints are persisted.
    if weight.is_cuda:
        warmup_flash_sliced(
            weight.device,
            sliced_rows,
            candidate_width=resolve_candidate_width(cfg),
            beam_width=cfg.beam_max_width,
        )
    model = runner.get_model()
    head = model.lm_head
    # Finish queued writes before rescanning a possibly identical weight digest.
    invalidate_slice_orders(head)
    if _cache_disabled():
        logger.info("Beam slice calibration cache disabled by VLLM_GR_SLICE_ORDER_CACHE")
        return
    try:
        root = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
        if not os.path.isabs(root):
            return
        digest = _weight_digest(model)
        if digest is None:
            return
        orders = Path(root) / "vllm_gr" / "slice_orders" / "v1"
        _prune_digest_directories(orders, digest)
        cache = SliceOrderCache(orders / digest)
    except (ImportError, OSError) as exc:
        logger.warning("Could not restore Beam slice calibration: %s", exc)
        return
    head._gr_slice_cache = cache
    logger.info("Loaded %d Beam slice calibration hints", len(cache.hints))
