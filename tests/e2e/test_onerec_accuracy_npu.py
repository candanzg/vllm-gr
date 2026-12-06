# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""NPU OneRec E2E accuracy gates beyond the Video-100 single-batch case.

Covers the two gaps relative to the GPU accuracy guards: multi-batch accuracy
(B=2/4) and the two NPU decode executions (cascade/xllm). Thresholds reuse the
Video-100 NPU board policy; the offline evaluator is the same module the
benchmark gate uses.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.e2e.test_onerec_video_benchmark import BEAM_WIDTH, build_gr_overrides
from tests.helpers.baseline import get_baseline_path, select_hardware_baseline
from tests.helpers.datasets import download_datasets
from tests.helpers.paths import REPO_ROOT
from tools.ci.read_benchmark_metrics import ACCURACY_KEYS, read_accuracy, read_metrics
from tools.ci.resolve_benchmark_policy import load_policy, resolve_policy

pytestmark = [
    pytest.mark.npu_test,
    pytest.mark.l4,
    pytest.mark.model_test,
    pytest.mark.slow,
    pytest.mark.timeout(5400),
]

PROMPTS = 100
BASELINE_PATH = get_baseline_path("onerec_video_benchmark.json")
THRESHOLD_KEYS = {
    "pass@1": "PASS_AT_1_THRESHOLD",
    "pass@32": "PASS_AT_32_THRESHOLD",
    "recall@32": "RECALL_AT_32_THRESHOLD",
}


def _require_npu() -> str:
    import torch

    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch-npu is not installed")
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("Ascend NPU is not available")
    return str(torch.npu.get_device_name())


def _npu_thresholds(accelerator: str) -> dict[str, float]:
    baseline = load_policy(BASELINE_PATH)
    boards = baseline["device_overrides"].get("npu", {}).get("boards", {})
    _, board = select_hardware_baseline(
        {"hardware_baselines": boards}, accelerator, allow_default=True
    )
    policy = resolve_policy(baseline, "npu", accelerator if board is None else board)
    return {metric: float(policy[name]) for metric, name in THRESHOLD_KEYS.items()}


def _xllm_available() -> bool:
    from vllm_gr.ops.npu._xllm_loader import custom_ops

    return custom_ops() is not None


def _run_accuracy(
    tmp_path: Path, *, batch_size: int, decode_mode: str | None = None
) -> dict[str, float]:
    model = os.environ.get("VLLM_GR_TEST_MODEL", "OpenOneRec/OneRec-1.7B")
    catalog = os.environ.get("CATALOG_PATH")
    if not catalog:
        pytest.skip("CATALOG_PATH must point to the OneRec video catalog")
    dataset = download_datasets()
    from tools.constraints.build_constraint_triples import process_catalog

    triples = tmp_path / "constraint-triples.json"
    process_catalog(catalog, str(triples), begin_token="<|sid_begin|>", end_token="<|sid_end|>")
    label = f"b{batch_size}-{decode_mode or 'default'}"
    overrides = build_gr_overrides(
        Path(model), triples, tmp_path / f"constraint-{label}.safetensors", "npu"
    )
    if decode_mode is not None:
        overrides["npu_decode_execution"] = decode_mode
    result_dir = tmp_path / f"accuracy-{label}"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.open_one_rec.one_rec_acc_test",
            "--model",
            str(model),
            "--dataset-path",
            str(dataset),
            "--dataset-name",
            "onerec",
            "--task-type",
            "video",
            "--use-beam-search",
            "--n",
            str(BEAM_WIDTH),
            # Accuracy is graph-independent; eager keeps B=2/4 and both decode
            # modes inside shared 60.96 GiB cards where capture OOMs.
            "--enforce-eager",
            "--batch-size",
            str(batch_size),
            "--num-prompts",
            str(PROMPTS),
            "--result-dir",
            str(result_dir),
            "--gr",
            json.dumps(overrides),
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "USE_TF": "0"},
        capture_output=True,
        text=True,
        timeout=5100,
    )
    assert completed.returncode == 0, (
        f"NPU accuracy run {label} failed\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    files = list(result_dir.glob("*.json"))
    assert len(files) == 1
    values = read_accuracy(read_metrics(files[0]))
    return dict(zip(ACCURACY_KEYS[:-1], values[:-1], strict=True))


@pytest.mark.parametrize("batch_size", [2, 4])  # type: ignore[misc]
def test_onerec_npu_multibatch_accuracy(tmp_path: Path, batch_size: int) -> None:
    """Accuracy must hold for multi-request batches, not only B=1."""
    accelerator = _require_npu()
    thresholds = _npu_thresholds(accelerator)
    metrics = _run_accuracy(tmp_path, batch_size=batch_size)
    for metric, minimum in thresholds.items():
        assert metrics[metric] >= minimum, (batch_size, metric, metrics[metric], minimum)


@pytest.mark.parametrize("decode_mode", ["cascade", "xllm"])  # type: ignore[misc]
def test_onerec_npu_decode_mode_accuracy(tmp_path: Path, decode_mode: str) -> None:
    """Both NPU incremental decode executions must keep benchmark accuracy."""
    accelerator = _require_npu()
    if decode_mode == "xllm" and not _xllm_available():
        pytest.skip("xllm ops are not installed")
    thresholds = _npu_thresholds(accelerator)
    metrics = _run_accuracy(tmp_path, batch_size=1, decode_mode=decode_mode)
    for metric, minimum in thresholds.items():
        assert metrics[metric] >= minimum, (decode_mode, metric, metrics[metric], minimum)
