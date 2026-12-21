# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Reachable CUDA Beam Decode shapes from admission and request width schedules."""

from __future__ import annotations

from typing import Any

from vllm_gr.v1.beam.admission import beam_execution_batch_limit


def admitted_decode_batch_sizes(
    config: Any, scheduler_config: Any, *, max_batch: int | None = None
) -> tuple[int, ...]:
    """Return allowed prompt counts within the scheduler and protocol limits."""
    limit = beam_execution_batch_limit(scheduler_config)
    if max_batch is not None:
        limit = min(limit, int(max_batch))
    return tuple(size for size in config.deployment.beam_batch_sizes if size <= limit)


def decode_input_widths(config: Any) -> range:
    """Return every Decode input width a supported CUDA request can reach.

    CUDA accepts request-level dynamic widths and per-parent candidate
    schedules, so a request can use any input width from 1 through the
    configured Beam width.
    """
    width = int(config.beam_max_width or 0)
    return range(1, width + 1)
