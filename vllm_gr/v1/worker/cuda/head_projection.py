# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shared eligibility, slicing policy and projection scratch for CUDA Beam Decode."""

from collections import OrderedDict
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, cast

import torch

from vllm_gr.config.models import deployment_for
from vllm_gr.models import projection_capabilities, supports_transposed_head
from vllm_gr.ops.cuda.unconstrained_topk_mcap import LOCAL_TILE_SIZE, slice_histogram
from vllm_gr.ops.sliced_logits import get_vocab_slice

if TYPE_CHECKING:
    from vllm_gr.v1.worker.cuda.slice_order_cache import SliceKey, SliceOrderCache

SLICE_AUTO = -1
HEAD_SLICE_MIN_COLS = 16384
HEAD_SLICE_MAX_COLS = 32768
# Each pending geometry can own two pinned histograms and CUDA events.
MAX_SLICE_ORDERS = 64


def eligible_head(
    worker: Any, *, allow_fp32_output: bool = False
) -> tuple[torch.Tensor, Any] | None:
    """Return a plain local weight only when direct GEMM preserves native semantics."""
    from vllm import envs
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
        VocabParallelEmbedding,
    )

    parallel = getattr(worker, "parallel_config", None)
    if (
        envs.VLLM_BATCH_INVARIANT
        or parallel is None
        or parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or getattr(worker, "lora_config", None) is not None
        or getattr(worker.model_config, "quantization", None) is not None
    ):
        return None
    model = getattr(worker, "model", None)
    head = getattr(model, "lm_head", None)
    processor = getattr(model, "logits_processor", None)
    if (
        not isinstance(head, VocabParallelEmbedding)
        or type(head.quant_method) is not UnquantizedEmbeddingMethod
        or type(processor) is not LogitsProcessor
        or processor.logits_as_input
        or processor.soft_cap is not None
        or processor.scale != 1.0
        or getattr(head, "bias", None) is not None
        or not projection_capabilities(model).direct_head
    ):
        return None
    weight = head.weight
    supports_output_dtype = processor.head_dtype in (None, weight.dtype) or (
        allow_fp32_output and processor.head_dtype == torch.float32
    )
    if (
        not weight.is_cuda
        or not weight.is_contiguous()
        or weight.ndim != 2
        or weight.dtype not in (torch.bfloat16, torch.float16)
        or not supports_output_dtype
        or weight.shape[0] < processor.org_vocab_size
    ):
        return None
    return weight, processor


def unconstrained_head_weight(worker: Any) -> torch.Tensor | None:
    """Check the automatic Decode head without allocating a transposed copy."""
    settings = deployment_for(getattr(worker, "vllm_config", None))
    if settings.unconstrained_head_layout != "transposed":
        return None
    hf_config = getattr(worker.model_config, "hf_config", None)
    if not supports_transposed_head(hf_config):
        return None
    projection = eligible_head(worker)
    if projection is None:
        return None
    weight, processor = projection
    if weight.shape[0] != processor.org_vocab_size or get_vocab_slice(processor):
        return None
    return weight


def projection_accepts(hidden: torch.Tensor, weight_t: torch.Tensor) -> bool:
    return (
        hidden.ndim == 2
        and hidden.shape[0] > 0
        and hidden.shape[1] == weight_t.shape[0]
        and hidden.dtype == weight_t.dtype
        and hidden.device == weight_t.device
        and hidden.is_contiguous()
    )


def head_slice_plan(
    rows: int,
    vocab_size: int,
    itemsize: int,
    cols: int,
    min_rows: int,
    max_bytes: int,
    *,
    alignment: int = LOCAL_TILE_SIZE,
    min_cols: int = HEAD_SLICE_MIN_COLS,
    extra_bytes_per_row: int = 0,
) -> tuple[bool, int]:
    """Plan a slice; constrained reductions also budget their per-row storage."""
    if cols == 0 or rows <= 0 or vocab_size <= 0:
        return False, 0
    forced = cols != SLICE_AUTO
    if not forced:
        cols = -(-(vocab_size // 6) // alignment) * alignment
    cols = min(max(cols - cols % alignment, min_cols), HEAD_SLICE_MAX_COLS)
    while max_bytes > 0 and cols > min_cols:
        if rows * (cols * itemsize + extra_bytes_per_row) <= max_bytes:
            break
        cols = max(cols // 2, min_cols)
    cols -= cols % alignment
    bytes_per_row = cols * itemsize + extra_bytes_per_row
    if bytes_per_row >= vocab_size * itemsize:
        return False, 0
    # Preserve #565's soft tile floor for the existing unconstrained deployment.
    if extra_bytes_per_row and max_bytes > 0 and rows * bytes_per_row > max_bytes:
        return False, 0
    return forced or rows >= min_rows, cols


class SliceOrder:
    """Freeze a shared projection order for one Decode step and geometry."""

    def __init__(self, key: "SliceKey", cache: "SliceOrderCache | None") -> None:
        self.key, self.cache = key, cache
        _, _, top_k, vocab_size, cols = key
        self.starts = tuple(range(0, vocab_size, cols))
        self.cols = cols
        self.last_start = vocab_size - max(top_k, LOCAL_TILE_SIZE)
        self._pending: list[tuple[torch.Tensor, torch.Event]] = []
        self._order: tuple[int, ...] | None = None
        if cache is not None:
            index = cache.lookup(key)
            if index == -1:
                self._order = self.starts
            elif index is not None and 0 <= index < len(self.starts):
                if self.starts[index] <= self.last_start:
                    self._order = self._preferred(index)

    def _preferred(self, index: int) -> tuple[int, ...]:
        # Never trust a persisted permutation. Rebuild every offset exactly once.
        start = self.starts[index]
        return (start,) + tuple(s for s in reversed(self.starts) if s != start)

    def observe(self, tokens: torch.Tensor, valid: torch.Tensor) -> None:
        if self._order is not None or len(self._pending) == 2:
            return
        if torch.cuda.is_current_stream_capturing():
            return
        hist = slice_histogram(tokens, valid, self.cols, len(self.starts))
        host = torch.empty_like(hist, device="cpu", pin_memory=True)
        host.copy_(hist, non_blocking=True)
        ready = torch.Event()
        ready.record(torch.cuda.current_stream(tokens.device))
        self._pending.append((host, ready))

    def order(self) -> tuple[int, ...] | None:
        if self._order is not None or len(self._pending) < 2:
            return self._order
        if torch.cuda.is_current_stream_capturing() or not all(
            event.query() for _, event in self._pending
        ):
            return None
        first, second = (hist.tolist() for hist, _ in self._pending)
        self._pending.clear()
        self._order = self.starts
        winner = first.index(max(first))
        start = self.starts[winner]
        if (
            start <= self.last_start
            and 2 * first[winner] > sum(first)
            and 2 * second[winner] > sum(second)
        ):
            self._order = self._preferred(winner)
        else:
            winner = -1
        if self.cache is not None:
            self.cache.save(self.key, winner)
        return self._order


def head_slice_order(
    head: Any, step: int, rows: int, top_k: int, vocab: int, cols: int
) -> SliceOrder:
    """Bound calibration state across all adapters sharing the same head."""
    plans = getattr(head, "_gr_slice_orders", None)
    if plans is None:
        plans = head._gr_slice_orders = OrderedDict()
    key = (step, rows, top_k, vocab, cols)
    if key in plans:
        plans.move_to_end(key)
    else:
        if len(plans) >= MAX_SLICE_ORDERS:
            # Publish an already complete pair without waiting for pending copies.
            # PyTorch tracks the pinned destination until its async copy completes.
            _, evicted = plans.popitem(last=False)
            evicted.order()
        plans[key] = SliceOrder(key, getattr(head, "_gr_slice_cache", None))
    return cast(SliceOrder, plans[key])


def project_slices(
    hidden: torch.Tensor,
    weight_t: torch.Tensor,
    tile: torch.Tensor,
    *,
    order: tuple[int, ...] | None = None,
) -> Iterator[tuple[int, torch.Tensor]]:
    """Project a compact block, then let its reducer finish before reusing it."""
    rows, cols = tile.shape
    vocab_size = weight_t.shape[1]
    for start in range(0, vocab_size, cols) if order is None else order:
        width = min(cols, vocab_size - start)
        target = tile.view(-1)[: rows * width].view(rows, width)
        weight_tile = weight_t[:, start : start + width]
        if target.dtype == hidden.dtype:
            torch.mm(hidden, weight_tile, out=target)
        else:
            # Match vLLM's CUDA head_dtype override without rounding through
            # the activation dtype or allocating a second output tile.
            torch.mm(hidden, weight_tile, out_dtype=target.dtype, out=target)
        yield start, target


class ProjectionSliceWorkspace:
    """One slice allocation per ModelRunner, never captured by Forward graphs."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.tile: torch.Tensor | None = None
        self.candidates: torch.Tensor | None = None
        self.stats: torch.Tensor | None = None
        self._stream: torch.cuda.Stream | None = None

    def _enter_stream(self) -> None:
        if self.device.type != "cuda":
            return
        stream = torch.cuda.current_stream(self.device)
        if self._stream is not None and self._stream != stream:
            stream.wait_stream(self._stream)
        self._stream = stream

    def _record(self, tensor: torch.Tensor) -> None:
        if self._stream is not None:
            tensor.record_stream(self._stream)

    def acquire_tile(self, rows: int, cols: int, dtype: torch.dtype) -> torch.Tensor:
        self._enter_stream()
        tile = self.tile
        if tile is None or tile.dtype != dtype or tile.shape[0] < rows or tile.shape[1] != cols:
            self.tile = None
            tile = None
            tile = self.tile = torch.empty((rows, cols), dtype=dtype, device=self.device)
        self._record(tile)
        return tile[:rows]

    def acquire_constrained(
        self, rows: int, cols: int, candidate_cols: int, dtype: torch.dtype, max_bytes: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reuse compatible row capacity without exceeding the slice budget."""
        capacity = rows
        tile = self.tile
        if tile is not None and tile.shape[1] == cols and tile.dtype == dtype:
            retained_rows = tile.shape[0]
            retained_bytes = retained_rows * ((cols + candidate_cols) * tile.element_size() + 8)
            if not max_bytes or retained_bytes <= max_bytes:
                capacity = max(rows, retained_rows)
            else:
                # A new Trie can increase candidate storage while the live
                # batch is smaller than the previous high-water allocation.
                self.tile = None
        del tile

        if self.candidates is not None and (
            self.candidates.shape != (capacity, candidate_cols) or self.candidates.dtype != dtype
        ):
            self.candidates = None
        if self.stats is not None and self.stats.shape[0] != capacity:
            self.stats = None
        logits = self.acquire_tile(capacity, cols, dtype)
        candidates = self.candidates
        if candidates is None:
            candidates = self.candidates = torch.empty(
                (capacity, candidate_cols), dtype=dtype, device=self.device
            )
        stats = self.stats
        if stats is None:
            stats = self.stats = torch.empty((capacity, 2), dtype=torch.float32, device=self.device)
        self._record(candidates)
        self._record(stats)
        return logits[:rows], candidates[:rows], stats[:rows]

    def release(self) -> None:
        self.tile = self.candidates = self.stats = None
        self._stream = None

    @property
    def workspace_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.tile, self.candidates, self.stats)
            if t is not None
        )


def worker_slice_workspace(worker: Any, device: torch.device) -> ProjectionSliceWorkspace:
    workspace = getattr(worker, "_gr_head_slice_workspace", None)
    if workspace is None:
        workspace = worker._gr_head_slice_workspace = ProjectionSliceWorkspace(device)
    return cast(ProjectionSliceWorkspace, workspace)


def close_head_slice_workspace(runner: Any) -> None:
    """Release projection storage on full ModelRunner reload or shutdown.

    SliceOrder.order() only polls events. Callers must synchronize the sampling
    stream first to guarantee persistence of a just-completed second batch.
    """
    head = getattr(getattr(runner, "model", None), "lm_head", None)
    cache = getattr(head, "_gr_slice_cache", None)
    if head is not None and cache is not None:
        # The second batch may be the last one before a graceful shutdown.
        for plan in getattr(head, "_gr_slice_orders", {}).values():
            plan.order()
        cache.drain()
    workspace = getattr(runner, "_gr_head_slice_workspace", None)
    if workspace is not None:
        delattr(runner, "_gr_head_slice_workspace")
        workspace.release()
