# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Budget and warm up the optional unconstrained CUDA i64 Decode projection."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import TYPE_CHECKING, Any

import torch

from vllm_gr.logger import init_logger
from vllm_gr.ops.cuda.unconstrained_topk_mcap import (
    LOCAL_TILE_SIZE,
    allocate_mcap_topk_scratch,
    mcap_topk_tiling,
    repair_emit,
    stream_slice,
    unconstrained_topk_mcap_out,
)
from vllm_gr.v1.worker.cuda.decode_shapes import (
    admitted_decode_batch_sizes,
    decode_input_widths,
)
from vllm_gr.v1.worker.cuda.head_projection import (
    HEAD_SLICE_MAX_COLS,
    HEAD_SLICE_MIN_COLS,
    SLICE_AUTO,
    head_slice_plan,
    project_slices,
    unconstrained_head_weight,
)

if TYPE_CHECKING:
    from vllm_gr.config import GRConfig
    from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
        BeamPostprocessWorkspace,
    )

logger = init_logger(__name__)


@dataclass
class AdaptiveHead:
    weight_t: torch.Tensor
    logits: torch.Tensor
    widths: dict[int, int]  # Zero denotes a full projection.

    def buffer(self, rows: int, cols: int) -> torch.Tensor:
        return self.logits[: rows * cols].view(rows, cols)


def projection_width(rows: int, vocab: int, capacity: int, keep: int) -> int:
    """Use score elements for capacity. Never round up to the legacy soft floor."""
    if rows * vocab <= capacity:
        return 0
    # Bound the retained keys entering one Triton merge. For high keep
    # values never enlarge the existing 32-tile merge.
    limit = max(HEAD_SLICE_MAX_COLS, (1024 // keep) * LOCAL_TILE_SIZE)
    cols = min(limit, capacity // (rows * LOCAL_TILE_SIZE) * LOCAL_TILE_SIZE)
    if cols < HEAD_SLICE_MIN_COLS:
        raise ValueError(
            f"gr.head_slice_max_mb is too small for adaptive Decode with {rows} rows. "
            "Increase the budget or reduce the admitted batch sizes."
        )
    return cols


@torch.inference_mode()
def calibrate(plan: AdaptiveHead, rows: int, k: int, keep: int, reference: int) -> int:
    """Compare projection through final i64 emission on the same seeded input."""
    weight = plan.weight_t
    device = weight.device
    vocab = weight.shape[1]
    proposed = plan.widths[rows]
    hidden = torch.randn(
        (rows, weight.shape[0]),
        device=device,
        dtype=weight.dtype,
        generator=torch.Generator(device=device).manual_seed(0),
    )
    temperatures = torch.ones(rows, device=device, dtype=torch.float32)
    scratch = allocate_mcap_topk_scratch(rows, vocab, k, device, keep_limit=keep, select="i64")
    outputs = (
        torch.empty((rows, k), device=device, dtype=torch.int32),
        torch.empty((rows, k), device=device, dtype=torch.float32),
        torch.empty((rows, k), device=device, dtype=torch.bool),
        torch.empty(rows, device=device, dtype=torch.int32),
    )

    def run(cols: int) -> None:
        width = cols or vocab
        tile = plan.buffer(rows, width)
        if not cols:
            torch.mm(hidden, weight, out=tile)
            unconstrained_topk_mcap_out(
                tile, temperatures, k, scratch, *outputs, unit_temperature=True
            )
            return
        for start, logits in project_slices(hidden, weight, tile):
            stream_slice(
                logits,
                temperatures,
                k,
                scratch,
                rows,
                tile_offset=start // LOCAL_TILE_SIZE,
                first=start == 0,
            )
        repair_emit(rows, k, scratch, *outputs)

    # Compilation and correctness checks stay outside the timed interval.
    run(reference)
    expected = tuple(output.clone() for output in outputs)
    run(proposed)
    if not all(
        torch.allclose(a, b, atol=1e-5, rtol=1e-5) if a.is_floating_point() else torch.equal(a, b)
        for a, b in zip(outputs, expected, strict=True)
    ):
        logger.warning("Adaptive Decode kept reference for %d rows after output mismatch", rows)
        return reference
    timings: dict[int, list[float]] = {reference: [], proposed: []}
    for order in ((reference, proposed), (proposed, reference)) * 2:
        for cols in order:
            start = torch.Event(enable_timing=True)
            end = torch.Event(enable_timing=True)
            start.record()
            run(cols)
            end.record()
            end.synchronize()
            timings[cols].append(start.elapsed_time(end))
    baseline, trial = median(timings[reference]), median(timings[proposed])
    logger.info(
        "Adaptive Decode rows=%d K=%d reference=%d (%.3f ms) proposed=%d (%.3f ms)",
        rows,
        k,
        reference,
        baseline,
        proposed,
        trial,
    )
    return proposed if trial < baseline * 0.98 else reference


def prepare_adaptive_head(
    runner: Any,
    config: GRConfig,
    workspace: BeamPostprocessWorkspace,
    *,
    budget: int | None = None,
) -> AdaptiveHead | None:
    """Reserve one shared allocation before KV sizing. Only time fixed-width buckets."""
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
        _get_unconstrained_head_layout,
    )

    batches = admitted_decode_batch_sizes(
        config, runner.vllm_config.scheduler_config, max_batch=workspace.max_batch
    )
    if not batches:
        return None
    layout = _get_unconstrained_head_layout(runner)
    if layout is None:
        raise ValueError("gr.head_slice=adaptive requires a supported transposed CUDA head")
    weight, _ = layout
    settings = config.deployment
    if budget is None:
        budget = settings.head_slice_budget_bytes
    capacity = budget // weight.element_size()
    vocab, k = weight.shape[1], workspace.key.top_k
    _, keep, _, _ = mcap_topk_tiling(vocab, k, settings.topk_keep)
    widths = {
        rows: projection_width(rows, vocab, capacity, keep)
        for rows in {batch * width for batch in batches for width in decode_input_widths(config)}
    }
    size = max(rows * (cols or vocab) for rows, cols in widths.items())
    plan = AdaptiveHead(weight, weight.new_empty(size), widths)
    for batch in batches:
        rows = batch * workspace.key.beam_width
        sliced, cols = head_slice_plan(
            rows,
            vocab,
            weight.element_size(),
            SLICE_AUTO,
            settings.head_slice_min_rows,
            settings.head_slice_budget_bytes,
        )
        reference = cols if sliced else 0
        if reference != widths[rows] and rows * (reference or vocab) <= size:
            widths[rows] = calibrate(plan, rows, k, settings.topk_keep, reference)
        logger.info("Adaptive Decode rows=%d projection columns=%d", rows, widths[rows] or vocab)
    return plan


def profiled_logits_budget(
    available: int, kv_floor: int, weight_bytes: int, rows: int, vocab: int, itemsize: int
) -> int:
    """Keep at least 95% of profiled KV bytes and room for the admitted batch."""
    allowance = min(available // 20, available - kv_floor) - weight_bytes
    if allowance < rows * min(vocab, HEAD_SLICE_MIN_COLS) * itemsize:
        return 0
    return min(allowance, rows * vocab * itemsize)


def reserve_profiled_head(runner: Any, available: int) -> int:
    """After native profiling, charge only new resident storage against KV."""
    from vllm_gr.config.models import ConstraintMode, configured_constraint_mode
    from vllm_gr.v1.worker.gr_context import _get_gr_config

    pool = getattr(runner, "_beam_postprocess_workspaces", None)
    if pool is None or len(pool.keys) != 1 or available <= 0:
        return 0
    workspace = pool.require(pool.keys[0])
    config = _get_gr_config(runner)
    settings = config.deployment
    if (
        workspace.adaptive_head is not None
        or config.beam_max_decode_steps <= 1
        or configured_constraint_mode(config) is not ConstraintMode.NONE
        or config.beam_sid_stage_vocab
        or settings.head_slice not in ("auto", "adaptive")
        or settings.head_slice_max_mb != "auto"
        or settings.topk_select != "i64"
        or torch.version.hip is not None
    ):
        return 0
    batches = admitted_decode_batch_sizes(
        config, runner.vllm_config.scheduler_config, max_batch=workspace.max_batch
    )
    if not batches:
        return 0
    rows = max(batches) * workspace.key.beam_width
    if rows < settings.head_slice_min_rows:
        return 0
    weight = unconstrained_head_weight(runner)
    if weight is None:
        return 0
    layers = runner.get_kv_cache_layer_configs()
    if not layers:
        return 0
    per_request = sum(layer.max_memory_usage_bytes(runner.vllm_config) for layer in layers.values())
    kv_floor = max(batches) * per_request
    cached = getattr(runner.model.lm_head, "_gr_unconstrained_head_layout", None)
    weight_bytes = weight.numel() * weight.element_size() if cached is None else 0
    budget = profiled_logits_budget(
        available, kv_floor, weight_bytes, rows, weight.shape[0], weight.element_size()
    )
    if not budget:
        logger.info("Adaptive Decode kept the existing policy to preserve KV capacity")
        return 0
    plan = prepare_adaptive_head(runner, config, workspace, budget=budget)
    if plan is None:
        return 0
    workspace.adaptive_head = plan
    logits_bytes = plan.logits.numel() * plan.logits.element_size()
    logger.info(
        "Adaptive Decode auto budget: profiled_kv=%d kv_floor=%d head=%d logits=%d",
        available,
        kv_floor,
        weight_bytes,
        logits_bytes,
    )
    return weight_bytes + logits_bytes
