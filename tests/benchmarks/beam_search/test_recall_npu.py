# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Host checks for the Ascend V2 five-task Recall gate."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from benchmarks.beam_search import compare_recall_baseline
from benchmarks.beam_search.compare_recall_baseline import (
    TASKS,
    main,
    summarize,
    write_summary,
)
from benchmarks.beam_search.measure_onerec_recall import (
    infer_recall_task,
    recall_gr_config,
)
from tests.benchmarks.beam_search.beam_recall import (
    make_repeated_results,
    set_sid_recall,
)
from tests.e2e import beam_recall_gate as gate
from tests.e2e import test_beam_search_recall_npu as ascend
from tests.helpers.result import write_json

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_ascend_recall_config(tmp_path: Path) -> None:
    config = recall_gr_config(
        beam_width=128,
        batch_size=4,
        buckets=[],
        artifact=tmp_path / "constraints.safetensors",
        artifact_digest="sha256:" + "a" * 64,
        tokenizer_digest="sha256:" + "b" * 64,
        device="npu",
    )
    table = config["constraint_table"]
    assert isinstance(table, dict) and table["backend"] == "npu"
    assert config["decode_graph_batch_size"] == 4
    assert config["decode_graph_widths"] == [128]
    assert config["prefill_graph_enabled"] is False
    assert "prefill_token_buckets" not in config
    assert config["beam_width"] == config["candidate_width"] == [128] * 3


@pytest.mark.parametrize(  # type: ignore[misc]
    "replays,fallbacks", [(2, 0), (1, 0), (2, 1)]
)
def test_ascend_recall_counts_measured_decode_only(
    monkeypatch: pytest.MonkeyPatch, replays: int, fallbacks: int
) -> None:
    before = {"full_dispatches": 10, "fallbacks": 3}
    after = {
        "captured_shapes": [(4, 128)],
        "full_dispatches": 10 + replays,
        "fallbacks": 3 + fallbacks,
    }
    llm = SimpleNamespace(collective_rpc=Mock(side_effect=[[before], [after]]))
    item = {
        "task": "video",
        "batches": [(0, 4)],
        "token_rows": [[1]] * 4,
        "sample_ids": list(range(4)),
        "dataset": {i: {"prompt": "p", "ground_truth": "g"} for i in range(4)},
    }
    monkeypatch.setattr(
        "benchmarks.beam_search.measure_onerec_recall.infer_batch",
        Mock(return_value=[["sid"]] * 4),
    )

    def measure() -> Any:
        return infer_recall_task(
            llm,
            None,
            item,
            SimpleNamespace(beam_width=128),
            4,
            diagnostics_enabled=False,
            device="npu",
        )

    if replays != 2 or fallbacks:
        with pytest.raises(RuntimeError, match="capture/replay failed"):
            measure()
    else:
        runtime = measure()[3]
        assert runtime["stats_api"] == "ascend_v2"
        assert runtime["decode_workers"] == [{"full_dispatches": 2, "expected": 2, "fallbacks": 0}]


@pytest.fixture  # type: ignore[misc]
def recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Any]:
    root = tmp_path / "recorded"
    root.mkdir()
    make_repeated_results(root, monkeypatch, accelerator="Ascend test", native_v2=True)
    workload, _, _, _ = summarize(root, 1)
    for path in root.glob("runs/run-0[123]/*/*_bs4_1000.json"):
        metrics = json.loads(path.read_text())
        metrics["runtime_provenance"] = {
            "accelerator": "Ascend test",
            "runner_classes": ["AscendGRModelRunner"],
            "worker_identities": [
                {"runner": "AscendGRModelRunner", "device": "npu:0", "native_v2": True}
            ],
        }
        metrics["batch_counts"] = {"4": 250}
        metrics["engine_config"]["max_num_batched_tokens"] = 10112
        metrics["effective_max_num_batched_tokens"] = 10112
        metrics["graph_profile"] = {
            "backend": "ascend_v2",
            "decode_batch_size": 4,
            "decode_width": 128,
            "prefill_graph_enabled": False,
        }
        metrics["graph_runtime"] = {
            "stats_api": "ascend_v2",
            "decode_workers": [{"full_dispatches": 500, "expected": 500, "fallbacks": 0}],
            "captured_shapes": [[[4, 128]]],
        }
        write_json(path, metrics)
    return root, workload


@pytest.mark.parametrize(  # type: ignore[misc]
    "error", ["order", "empty", "capture", "missing", "gpu"]
)
def test_ascend_calibration_rejects_invalid_evidence(
    recording: tuple[Path, Any], error: str
) -> None:
    root, workload = recording
    path = next((root / "runs/run-01/video").glob("*_bs4_1000.json"))
    if error == "order":
        workload["tasks"]["video"]["sample_ids"].reverse()
    elif error == "empty":
        set_sid_recall(root, 2, "ad", 0.0)
    elif error == "missing":
        path.unlink()
    else:
        metrics = json.loads(path.read_text())
        if error == "capture":
            metrics["graph_runtime"]["captured_shapes"] = [[]]
        else:
            metrics["graph_runtime"]["stats_api"] = "native_v2"
        write_json(path, metrics)
    with pytest.raises(ValueError):
        summarize(root, 3, device="npu", workload=workload)


@pytest.mark.parametrize(  # type: ignore[misc]
    "outcome", ["calibrate", "pass", "recover", "regress"]
)
def test_ascend_recall_gate(
    recording: tuple[Path, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    root, workload = recording
    output = tmp_path / "output"
    write_json(tmp_path / "beam_v1_recall.json", workload)
    monkeypatch.setattr(
        compare_recall_baseline,
        "recall_baseline_path",
        lambda device, **kw: tmp_path
        / ("beam_v1_recall.json" if device == "cuda" else "beam_v1_recall_npu.json"),
    )
    monkeypatch.setenv("V1_RECALL_OUTPUT_DIR", str(output))
    monkeypatch.setenv("VLLM_GR_TEST_MODEL", "OpenOneRec/OneRec-1.7B")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    monkeypatch.setenv("V1_RECALL_PREFILL_TOKEN_BUCKETS", "12288 16384 22808")
    monkeypatch.delenv("V1_RECALL_BASELINE_FILE", raising=False)
    monkeypatch.delenv("V1_RECALL_REPEATS", raising=False)
    monkeypatch.setenv("V1_RECALL_NPU_CALIBRATE", "1" if outcome == "calibrate" else "0")
    if outcome != "calibrate":
        candidate, _, _, _ = summarize(root, 3, device="npu", workload=workload)
        write_json(tmp_path / "beam_v1_recall_npu.json", candidate)
        if outcome in ("recover", "regress"):
            for run in range(1, 4 if outcome == "regress" else 3):
                set_sid_recall(root, run, "video", 0.01)

    hub = SimpleNamespace(snapshot_download=Mock(return_value=str(tmp_path / "model")))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "test-commit\n")
    monkeypatch.setattr(shutil, "which", lambda _: None)
    triples = {key: tmp_path / key for key in ("sid2pid", "sid2iid")}
    monkeypatch.setattr(gate, "_prepare_inputs", lambda _: (tmp_path, triples))
    calls = []

    def measure(command: list[str], env: dict[str, str], log: Path) -> None:
        assert env["VLLM_GR_TARGET_DEVICE"] == "npu"
        assert "VLLM_USE_V2_MODEL_RUNNER" not in env
        assert command[command.index("--device") + 1] == "npu"
        assert "--prefill-token-buckets" not in command
        assert command[command.index("--num-prompts") + 1] == "1000"
        tasks = command[command.index("--task-types") + 1 : command.index("--num-prompts")]
        calls.append(tasks)
        run = Path(command[command.index("--result-dir") + 1])
        for task in tasks:
            shutil.copytree(root / "runs" / run.name / task, run / task)
        log.write_text("Ascend V2\n")

    monkeypatch.setattr(gate, "_run_logged", measure)
    if outcome == "regress":
        with pytest.raises(AssertionError, match="Recall gate failed.*video"):
            ascend.test_beam_search_recall_npu(tmp_path)
    else:
        ascend.test_beam_search_recall_npu(tmp_path)
    repeats = 1 if outcome == "pass" else 3
    assert calls == [["video", "ad", "label_cond", "interactive"], ["product"]] * repeats
    report = json.loads((output / "b4_repeat_summary.json").read_text())
    assert report["repeat_count"] == repeats
    assert bool(report["baseline_failures"]) == (outcome == "regress")
    if outcome == "calibrate":
        assert report["baseline_hardware"] is None
        saved = json.loads((output / "b4_baseline_candidate.json").read_text())
        assert saved["source_ci"]["calibration_repeats"] == 3
        assert set(saved["calibration_sid_recall32"]) == set(TASKS)
        assert not (tmp_path / "beam_v1_recall_npu.json").exists()
    else:
        assert report["baseline_hardware"] == "Ascend test"


def test_ascend_requires_a_reviewed_device_reference(
    recording: tuple[Path, Any], tmp_path: Path
) -> None:
    root, workload = recording
    candidate, _, _, _ = summarize(root, 3, device="npu", workload=workload)
    candidate["runtime_provenance"]["accelerator"] = "NVIDIA L4"
    path = tmp_path / "baseline.json"
    write_json(path, candidate)
    with pytest.raises(ValueError, match="No baseline for accelerator"):
        summarize(root, 1, path, device="npu", workload=workload)


def test_ascend_rejects_metrics_from_a_different_commit(recording: tuple[Path, Any]) -> None:
    root, workload = recording
    path = root / "runs/run-02/ad/model_ad_bw128_bs4_1000.json"
    metrics = json.loads(path.read_text())
    metrics["commit"] = "0" * 40
    write_json(path, metrics)
    with pytest.raises(ValueError, match="run 2/ad: metrics commit .* does not match"):
        write_summary(root, 3, device="npu", workload=workload)
    assert not (root / "b4_baseline_candidate.json").exists()


@pytest.mark.parametrize(  # type: ignore[misc]
    "identity",
    [
        None,
        [{"runner": "LegacyV1", "device": "npu:0", "native_v2": True}],
        [{"runner": "AscendGRModelRunner", "device": "cuda:0", "native_v2": True}],
        [{"runner": "AscendGRModelRunner", "device": "npu:0", "native_v2": False}],
    ],
)
def test_ascend_rejects_worker_identities_that_contradict_the_replay(
    recording: tuple[Path, Any], identity: Any
) -> None:
    root, workload = recording
    path = root / "runs/run-01/video/model_video_bw128_bs4_1000.json"
    metrics = json.loads(path.read_text())
    if identity is None:
        metrics["runtime_provenance"].pop("worker_identities")
    else:
        metrics["runtime_provenance"]["worker_identities"] = identity
    write_json(path, metrics)
    with pytest.raises(ValueError, match="video: Ascend V2 B=4 Decode replay was not verified"):
        summarize(root, 3, device="npu", workload=workload)


def test_ascend_calibration_preserves_the_measured_job_provenance(
    recording: tuple[Path, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, workload = recording
    write_json(
        root / "source_ci.json",
        {"build_url": "https://buildkite.example/42", "job_id": "job-42"},
    )
    monkeypatch.setenv("BUILDKITE_BUILD_URL", "https://buildkite.example/99")
    monkeypatch.setenv("BUILDKITE_JOB_ID", "job-99")
    candidate, _, _, _ = summarize(root, 3, device="npu", workload=workload)
    assert candidate["source_ci"]["build_url"] == "https://buildkite.example/42"
    assert candidate["source_ci"]["job_id"] == "job-42"
    assert candidate["source_ci"]["commit"] == "test-commit"

    (root / "source_ci.json").unlink()
    candidate, _, _, _ = summarize(root, 3, device="npu", workload=workload)
    assert candidate["source_ci"]["build_url"] == "https://buildkite.example/99"
    assert candidate["source_ci"]["job_id"] == "job-99"


def test_ascend_cli_uses_the_checked_in_reference_by_default(
    recording: tuple[Path, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, workload = recording
    candidate, _, _, _ = summarize(root, 3, device="npu", workload=workload)
    write_json(tmp_path / "beam_v1_recall_npu.json", candidate)
    write_json(tmp_path / "beam_v1_recall.json", workload)
    monkeypatch.setattr(
        compare_recall_baseline,
        "recall_baseline_path",
        lambda device, **kw: tmp_path
        / ("beam_v1_recall.json" if device == "cuda" else "beam_v1_recall_npu.json"),
    )
    monkeypatch.delenv("V1_RECALL_BASELINE_FILE", raising=False)
    monkeypatch.delenv("V1_RECALL_NPU_CALIBRATE", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("V1_RECALL_PREFILL_TOKEN_BUCKETS", "12288 16384 22808")
    monkeypatch.setattr(
        sys,
        "argv",
        ["compare_recall_baseline", "--device", "npu", "--result-dir", str(root), "--repeats", "3"],
    )
    main()
    result = json.loads((root / "b4_repeat_summary.json").read_text())
    summary = (root / "b4_repeat_summary.md").read_text()
    assert result["baseline_hardware"] == "Ascend test"
    assert result["baseline_failures"] == []
    assert "Calibration only" not in summary


def test_ascend_cli_requires_explicit_calibration_without_a_reference(
    recording: tuple[Path, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, workload = recording
    write_json(tmp_path / "beam_v1_recall.json", workload)
    monkeypatch.setattr(
        compare_recall_baseline,
        "recall_baseline_path",
        lambda device, **kw: tmp_path
        / ("beam_v1_recall.json" if device == "cuda" else "beam_v1_recall_npu.json"),
    )
    monkeypatch.delenv("V1_RECALL_BASELINE_FILE", raising=False)
    monkeypatch.delenv("V1_RECALL_NPU_CALIBRATE", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["compare_recall_baseline", "--device", "npu", "--result-dir", str(root), "--repeats", "3"],
    )
    with pytest.raises(SystemExit, match="V1_RECALL_NPU_CALIBRATE"):
        main()


def test_ascend_calibration_cannot_bypass_a_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("V1_RECALL_OUTPUT_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("V1_RECALL_BASELINE_FILE", str(tmp_path / "accepted.json"))
    monkeypatch.setenv("V1_RECALL_NPU_CALIBRATE", "1")
    with pytest.raises(pytest.fail.Exception, match="Refusing to bypass"):
        ascend.test_beam_search_recall_npu(tmp_path)
