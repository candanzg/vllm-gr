# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Measure Beam V1 latency on Ascend NPU and compare with a fixed JSON baseline.

The first NPU run bootstraps a candidate baseline outside the gate because the
accepted baseline must be calibrated on the target hardware before it can fail
a build.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import pytest

from tests.e2e.test_beam_v1_performance import (
    COUNTS,
    FIXED_WORKLOAD,
    _prepare_triples,
    compare_performance_baseline,
    make_baseline,
    read_measurement,
)
from tests.helpers.baseline import get_baseline_path
from tests.helpers.paths import REPO_ROOT
from tests.helpers.result import get_result_path, write_json

pytestmark = [pytest.mark.npu_test, pytest.mark.l4, pytest.mark.slow, pytest.mark.timeout(0)]


def test_beam_v1_performance_npu(tmp_path: Path) -> None:
    if not (output := os.environ.get("V1_PERF_OUTPUT_DIR", "")):
        pytest.skip("Set V1_PERF_OUTPUT_DIR to opt in to the Beam V1 benchmark")
    output_dir = Path(output).resolve()
    baseline_file = get_baseline_path(
        "beam_v1_performance_npu.json", override=os.environ.get("V1_PERF_BASELINE_FILE")
    )
    if baseline_file.is_relative_to(output_dir):
        pytest.fail("The accepted baseline must be outside the measurement output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    model = str(FIXED_WORKLOAD["model"])
    result_file = get_result_path(output_dir, model, "beam_v1_performance_npu")
    # A failed rerun must not reuse an earlier raw latency measurement.
    (output_dir / "offline.json").unlink(missing_ok=True)

    import torch

    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch-npu is not installed")
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("Ascend NPU is not available")
    write_json(
        output_dir / "runtime.json",
        {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "vllm": version("vllm"),
            "vllm_gr": version("vllm-gr"),
            "device": str(torch.npu.get_device_name()),
            "runner": "v1",
            "beam_graph_enabled": False,
            "graph_replay_verified": False,
        },
    )
    triples = _prepare_triples(tmp_path)
    subprocess.run(
        ["bash", "tests/system/run_beam_v1_performance.sh", "--prefill-grid"],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "VLLM_GR_TARGET_DEVICE": "npu",
            "VLLM_USE_V2_MODEL_RUNNER": "0",
            "TRIPLES_PATH": str(triples),
            "V1_PERF_REPO_ROOT": str(REPO_ROOT),
            "V1_PERF_DRIVER": str(REPO_ROOT / "benchmarks/beam_search/measure_latency.py"),
            "V1_PERF_OUTPUT_DIR": str(output_dir),
            "VLLM_GR_TEST_MODEL": str(FIXED_WORKLOAD["model"]),
            "V1_PERF_MODEL_REVISION": str(FIXED_WORKLOAD["revision"]),
            "V1_PERF_BATCH_SIZES": " ".join(str(size) for size in COUNTS),
            "V1_PERF_INPUT_LEN": str(FIXED_WORKLOAD["input_tokens_including_sid_begin"]),
            "V1_PERF_GENERATED_STEPS": str(FIXED_WORKLOAD["generated_steps"]),
            "V1_PERF_MAX_MODEL_LEN": "8192",
            "V1_PERF_GPU_MEMORY_UTILIZATION": "0.7",
            "V1_PERF_BEAM_WIDTH": "128",
            "V1_PERF_WARMUP_RUNS": "10",
            "V1_PERF_MEASURED_RUNS": "20",
            "V1_PERF_MEASURE_ONLY": "1",
            "V1_PERF_OFFLINE_ONLY": "1",
        },
        check=True,
    )
    measurement = read_measurement(output_dir)
    result = make_baseline(measurement)
    result["comparison"] = {"complete": False, "failures": ["Comparison has not completed"]}
    write_json(result_file, result)
    # Commit and hardware metadata are now preserved in the combined result.
    for name in ("commit.txt", "gpu.csv"):
        (output_dir / name).unlink(missing_ok=True)
    if not baseline_file.is_file():
        candidate = output_dir / "beam_v1_performance_npu.candidate.json"
        write_json(candidate, result)
        pytest.skip(f"NPU baseline is not calibrated; candidate written to {candidate}")
    try:
        report = compare_performance_baseline(baseline_file, result_file)
    except (OSError, ValueError, KeyError, TypeError) as error:
        result["comparison"] = {"complete": False, "failures": [str(error)]}
        write_json(result_file, result)
        pytest.fail(str(error))
    result["comparison"] = report
    write_json(result_file, result)
    print(json.dumps(report, indent=2), flush=True)
    assert not report["failures"], "\n".join(report["failures"])
