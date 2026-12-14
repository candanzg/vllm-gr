# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Verify Ascend ModelRunner V2 identity and measured Beam Decode replay."""

from typing import Any


def runner_identity(worker: Any) -> dict[str, Any]:
    """Read the actual worker class and device before timing; never infer from env."""
    worker = getattr(worker, "worker", worker)
    cls = type(worker.model_runner)
    return {
        "runner": f"{cls.__module__}.{cls.__name__}",
        "native_v2": any(
            base.__module__.startswith("vllm_ascend.worker.v2.") for base in cls.__mro__
        ),
        "device": str(getattr(worker, "device", "")),
    }


def verify_npu_workers(llm: Any) -> list[dict[str, Any]]:
    """Fail loudly when the engine did not land on an NPU worker.

    Return each verified worker's class, device and V2 result so that measured
    metrics retain the evidence and offline review can re-check it.
    """
    infos = llm.collective_rpc(runner_identity)
    if not infos or any("npu" not in str(info.get("device", "")).lower() for info in infos):
        raise RuntimeError(f"NPU benchmark requires an NPU worker, actual workers: {infos}")
    if any(not info.get("native_v2") for info in infos):
        raise RuntimeError(f"NPU benchmark requires the supported Ascend ModelRunner V2: {infos}")
    return [
        {
            "runner": str(info["runner"]),
            "device": str(info.get("device", "")),
            "native_v2": True,
        }
        for info in infos
    ]


def verify_npu_runner(llm: Any) -> list[str]:
    """Return each verified worker's ModelRunner class name."""
    return [worker["runner"] for worker in verify_npu_workers(llm)]


def verify_graph_execution(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    batch_size: int,
    schedule: dict[str, Any],
    beam_width: int,
    *,
    measured_calls: int,
) -> list[dict[str, int]]:
    """Require every measured Decode step to replay on every worker."""
    widths = schedule["dynamic_beam_widths"] or [beam_width] * schedule["generated_steps"]
    expected_shapes = {(batch_size, width) for width in widths[:-1]}
    expected_replays = measured_calls * (len(widths) - 1)
    if (
        not isinstance(before, list)
        or not isinstance(after, list)
        or not before
        or len(before) != len(after)
    ):
        raise RuntimeError("NPU Beam graph capture/replay requires matching worker reports")
    measured = []
    for rank, (baseline, stats) in enumerate(zip(before, after, strict=True)):
        for report in (baseline, stats):
            if not isinstance(report, dict) or not all(
                isinstance(report.get(key), int) for key in ("full_dispatches", "fallbacks")
            ):
                raise RuntimeError(
                    f"NPU Beam graph capture/replay counters missing on worker {rank}"
                )
        captured = {tuple(shape) for shape in stats.get("captured_shapes", ())}
        replays = stats["full_dispatches"] - baseline["full_dispatches"]
        fallbacks = stats["fallbacks"] - baseline["fallbacks"]
        if not expected_shapes.issubset(captured) or replays != expected_replays or fallbacks != 0:
            raise RuntimeError(
                f"NPU Beam graph capture/replay failed on worker {rank}: "
                f"measured {replays}/{expected_replays} Decode replays, {fallbacks} fallbacks, "
                f"missing shapes {sorted(expected_shapes - captured)}"
            )
        measured.append(
            {"full_dispatches": replays, "expected": expected_replays, "fallbacks": fallbacks}
        )
    return measured
