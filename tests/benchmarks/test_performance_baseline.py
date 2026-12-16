# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check the fixed latency gate using recorded measurements, without a GPU."""

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from tests.benchmarks.beam_search.test_beam_v1_performance_ab import (
    BASE_SHA,
    PR_SHA,
    rewrite_artifact_identity,
    write_pass,
)
from tests.e2e.test_beam_v1_performance_gpu import (
    compare_performance_baseline,
    load_baseline,
    make_baseline,
    make_calibrated_baseline,
    read_measurement,
)
from tests.helpers import baseline as baseline_helpers
from tests.helpers import result as result_helpers
from tests.helpers.paths import REPO_ROOT
from tests.helpers.result import write_json

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def record(root: Path, sha: str, samples: list[float | list[float]]) -> Path:
    write_pass(root, sha, samples)
    (root / "gpu.csv").write_text(
        "name, memory.total [MiB], driver_version\nNVIDIA L4, 23034 MiB, 580.0\n",
        encoding="utf-8",
    )
    write_json(
        root / "runtime.json",
        {
            "python": "3.12",
            "torch": "2.13",
            "vllm": "0.30",
            "vllm_gr": "0.30",
            "device": "NVIDIA L4",
            "runner": "v1",
        },
    )
    return root


def compare_recordings(
    root: Path, baseline: dict[str, Any], measurement: dict[str, Any]
) -> dict[str, Any]:
    baseline_file, result_file = root / "accepted.json", root / "measured.json"
    # Invalid-reference cases deliberately include JSON NaN to test the reader.
    baseline_file.write_text(json.dumps(baseline), encoding="utf-8")
    write_json(result_file, make_baseline(measurement))
    result: dict[str, Any] = compare_performance_baseline(baseline_file, result_file)
    return result


def prepare_benchmark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recordings: list[Path],
    baseline: dict[str, Any],
    *,
    fail_on_call: int | None = None,
) -> Mock:
    """Run the GPU benchmark with recorded measurements and a fixed baseline."""
    from tests.e2e import test_beam_v1_performance_gpu as benchmark

    baseline_file = tmp_path / "baseline.json"
    write_json(baseline_file, baseline)
    output = tmp_path / "results"
    monkeypatch.setenv("V1_PERF_OUTPUT_DIR", str(output))
    monkeypatch.setenv("V1_PERF_BASELINE_FILE", str(baseline_file))
    monkeypatch.setenv("BUILDKITE_JOB_ID", "current-job")
    monkeypatch.setenv("BUILDKITE_BUILD_URL", "https://buildkite.com/example/builds/1")
    monkeypatch.setenv("BUILDKITE_RETRY_COUNT", "0")
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "NVIDIA L4"),
            version=SimpleNamespace(cuda="13.0"),
            __version__="2.13.0",
        ),
    )
    monkeypatch.setattr(benchmark, "version", lambda _: "0.30.0")
    monkeypatch.setattr(benchmark, "_prepare_triples", lambda _: tmp_path / "triples.json")

    def measure(*args: Any, **kwargs: Any) -> None:
        if fail_on_call is not None and run.call_count == fail_on_call:
            raise subprocess.CalledProcessError(1, "measure")
        directory = Path(kwargs["env"]["V1_PERF_OUTPUT_DIR"])
        for path in recordings[run.call_count - 1].iterdir():
            (directory / path.name).write_bytes(path.read_bytes())

    run = Mock(side_effect=measure)
    monkeypatch.setattr(subprocess, "run", run)
    return run


def test_json_baseline_compares_one_run_from_another_commit(tmp_path: Path) -> None:
    reference = read_measurement(record(tmp_path / "reference", BASE_SHA, [100, 200, 400]))
    candidate = read_measurement(record(tmp_path / "current", PR_SHA, [100, 200, 400]))
    path = tmp_path / "baseline.json"
    write_json(path, make_baseline(reference))

    result = compare_recordings(tmp_path, load_baseline(path), candidate)

    assert result["complete"] and not result["failures"]
    assert len(result["rows"]) == 9
    assert result["baseline_commit"] == BASE_SHA
    assert result["candidate_commit"] == PR_SHA
    assert "constraint_table.safetensors" not in path.read_text(encoding="utf-8")


def test_performance_uses_the_current_gpu_profile(tmp_path: Path) -> None:
    l4 = read_measurement(record(tmp_path / "reference", BASE_SHA, [100, 200, 400]))
    a100 = copy.deepcopy(l4)
    a100["runtime"]["device"] = "NVIDIA A100"
    a100["hardware"] = a100["hardware"].replace("NVIDIA L4", "NVIDIA A100")
    a100["commit"] = PR_SHA
    baseline = {
        "schema_version": 1,
        "hardware_baselines": {"NVIDIA A100": make_baseline(a100), "NVIDIA L4": make_baseline(l4)},
    }
    current = read_measurement(record(tmp_path / "current", PR_SHA, [100, 200, 400]))
    report = compare_recordings(tmp_path, baseline, current)
    assert not report["failures"]
    assert report["baseline_hardware"] == "NVIDIA L4"
    assert report["baseline_commit"] == BASE_SHA
    assert len(report["rows"]) == 9


@pytest.mark.parametrize(("scale", "failures"), [(1.02, 0), (1.03, 0), (1.030001, 9)])  # type: ignore[misc]
def test_json_baseline_keeps_three_percent_boundary(
    tmp_path: Path, scale: float, failures: int
) -> None:
    baseline = make_baseline(read_measurement(record(tmp_path / "base", BASE_SHA, [100] * 3)))
    measured = read_measurement(record(tmp_path / "current", PR_SHA, [100 * scale] * 3))
    result = compare_recordings(tmp_path, baseline, measured)
    assert result["max_regression_percent"] == 3.0
    assert len(result["failures"]) == failures


def test_json_baseline_gates_p90_independently_of_mean(tmp_path: Path) -> None:
    baseline = make_baseline(read_measurement(record(tmp_path / "base", BASE_SHA, [100] * 3)))
    measured = read_measurement(
        record(tmp_path / "current", PR_SHA, [[100.0] * 17 + [105.0] * 3, 100, 100])
    )
    result = compare_recordings(tmp_path, baseline, measured)
    assert len(result["failures"]) == 1
    assert "B=1 p90" in result["failures"][0]
    assert result["cv_percent"]["1"]["measured"] > 0


def test_calibration_averages_run_statistics_without_inventing_samples(tmp_path: Path) -> None:
    measurements = [
        read_measurement(
            record(
                tmp_path / f"run-{number}",
                BASE_SHA,
                [[100.0] * 17 + [120.0] * 3, 100, 100] if number == 1 else [100] * 3,
            )
        )
        for number in range(4)
    ]
    originals = copy.deepcopy(measurements)
    baseline = make_calibrated_baseline(measurements)
    path = tmp_path / "calibrated.json"
    write_json(path, baseline)

    assert load_baseline(path) == baseline
    assert baseline["reference"]["cases"]["1"]["mean"] == 100.75
    assert baseline["reference"]["cases"]["1"]["p50"] == 100
    assert baseline["reference"]["cases"]["1"]["p90"] == 105
    assert "samples_ms" not in baseline["reference"]["cases"]["1"]
    assert baseline["calibration"]["measurements"] == originals == measurements


@pytest.mark.parametrize("invalid", ["few_runs", "workload", "statistics", "samples"])  # type: ignore[misc]
def test_calibrated_baseline_rejects_inconsistent_data(tmp_path: Path, invalid: str) -> None:
    measurements = [
        read_measurement(record(tmp_path / f"run-{number}", BASE_SHA, [100] * 3))
        for number in range(4)
    ]
    baseline = make_calibrated_baseline(measurements)
    if invalid == "few_runs":
        del baseline["calibration"]["measurements"][2:]
    elif invalid == "workload":
        baseline["calibration"]["measurements"][-1]["settings"]["max_model_len"] += 1
    elif invalid == "statistics":
        baseline["reference"]["cases"]["1"]["p90"] += 1
    else:
        baseline["calibration"]["measurements"][0]["cases"]["1"]["samples_ms"][0] += 1
    path = tmp_path / "invalid.json"
    write_json(path, baseline)
    with pytest.raises(ValueError):
        load_baseline(path)


@pytest.mark.parametrize(("scale", "failures"), [(1.0, 0), (1.03, 0), (1.030001, 9), (0.95, 0)])  # type: ignore[misc]
def test_calibrated_gate_preserves_the_latency_regression_rule(
    tmp_path: Path, scale: float, failures: int
) -> None:
    measurements = [
        read_measurement(record(tmp_path / f"run-{number}", BASE_SHA, [value] * 3))
        for number, value in enumerate((98, 100, 102, 104))
    ]
    baseline = make_calibrated_baseline(measurements)
    measured = read_measurement(record(tmp_path / "current", PR_SHA, [101 * scale] * 3))
    report = compare_recordings(tmp_path, baseline, measured)
    assert report["baseline_calibration_runs"] == 4
    assert report["max_regression_percent"] == 3.0
    assert len(report["failures"]) == failures


@pytest.mark.parametrize("field", ["settings", "prompt", "constraints"])  # type: ignore[misc]
def test_json_baseline_rejects_changed_settings_or_workload(tmp_path: Path, field: str) -> None:
    baseline = make_baseline(read_measurement(record(tmp_path / "base", BASE_SHA, [100] * 3)))
    root = record(tmp_path / "current", PR_SHA, [100] * 3)
    if field == "settings":
        setup = json.loads((root / "setup.json").read_text(encoding="utf-8"))
        setup["benchmark_driver_sha256"] = "f" * 64
        write_json(root / "setup.json", setup)
    elif field == "prompt":
        (root / "prompt_token_ids.json").write_text('"different"', encoding="utf-8")
    else:
        rewrite_artifact_identity(root, "sha256:" + "c" * 64, value=2)
    with pytest.raises(ValueError, match="differs from the baseline"):
        compare_recordings(tmp_path, baseline, read_measurement(root))


def test_driver_version_is_provenance_and_gpu_model_remains_blocking(tmp_path: Path) -> None:
    reference = read_measurement(record(tmp_path / "reference", BASE_SHA, [100, 200, 400]))
    root = record(tmp_path / "current", PR_SHA, [100, 200, 400])
    (root / "gpu.csv").write_text(
        "name, memory.total [MiB], driver_version\nNVIDIA L4, 23034 MiB, 580.178.05\n",
        encoding="utf-8",
    )
    candidate = read_measurement(root)
    assert candidate["hardware"] != reference["hardware"]
    report = compare_recordings(tmp_path, make_baseline(reference), candidate)
    assert report["complete"] and not report["failures"]

    runtime = json.loads((root / "runtime.json").read_text(encoding="utf-8"))
    runtime["device"] = "NVIDIA A100"
    write_json(root / "runtime.json", runtime)
    with pytest.raises(ValueError, match="NVIDIA A100"):
        compare_recordings(tmp_path, make_baseline(reference), read_measurement(root))


def test_checked_in_l4_performance_baseline_matches_measure_latency() -> None:
    path = baseline_helpers.get_baseline_path("beam_v1_performance.json")
    baseline = load_baseline(path, accelerator="NVIDIA L4")
    driver = REPO_ROOT / "benchmarks/beam_search/measure_latency.py"
    digest = hashlib.sha256(driver.read_bytes()).hexdigest()
    assert baseline["reference"]["settings"]["benchmark_driver_sha256"] == digest
    assert baseline["reference"]["runtime"]["device"] == "NVIDIA L4"


def test_json_baseline_preserves_normalized_constraint_identity_across_runtimes(
    tmp_path: Path,
) -> None:
    baseline = make_baseline(read_measurement(record(tmp_path / "base", BASE_SHA, [100] * 3)))
    root = record(tmp_path / "current", PR_SHA, [100] * 3)
    rewrite_artifact_identity(root, "sha256:" + "d" * 64)
    result = compare_recordings(tmp_path, baseline, read_measurement(root))
    assert not result["failures"]


@pytest.mark.parametrize(
    "invalid", ["nan", "few_samples", "missing_case", "statistic", "identity", "schema"]
)  # type: ignore[misc]
def test_json_baseline_rejects_invalid_reference(tmp_path: Path, invalid: str) -> None:
    measured = read_measurement(record(tmp_path / "run", BASE_SHA, [100] * 3))
    baseline = copy.deepcopy(make_baseline(measured))
    reference = baseline["reference"]
    if invalid == "nan":
        reference["cases"]["1"]["samples_ms"][0] = float("nan")
    elif invalid == "few_samples":
        reference["cases"]["1"]["samples_ms"].pop()
    elif invalid == "missing_case":
        del reference["cases"]["4"]
    elif invalid == "statistic":
        reference["cases"]["1"]["p90"] = 1e6
    elif invalid == "identity":
        reference["fingerprints"]["constraints"] = ""
    else:
        baseline["schema_version"] = True
    with pytest.raises(ValueError):
        compare_recordings(tmp_path, baseline, measured)


def test_json_baseline_missing_file_fails_without_bootstrapping(tmp_path: Path) -> None:
    path = tmp_path / "missing.json"
    with pytest.raises(ValueError, match="Missing baseline"):
        load_baseline(path)
    assert not path.exists()


@pytest.mark.parametrize("outcome", ["passed", "missing", "regression"])  # type: ignore[misc]
@pytest.mark.parametrize("override", [False, True])  # type: ignore[misc]
def test_performance_case_writes_one_result_for_pass_failure_or_missing_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str, override: bool
) -> None:
    from tests.e2e import test_beam_v1_performance_gpu as benchmark

    recordings = [
        record(tmp_path / f"recorded-{value}", PR_SHA, [value] * 3)
        for value in (100, 104, 108, 112)
    ]
    measured = read_measurement(recordings[0])
    default_baseline = tmp_path / "tests/baseline/beam_v1_performance.json"
    monkeypatch.setattr(baseline_helpers, "BASELINE_DIR", default_baseline.parent)
    monkeypatch.setattr(result_helpers, "time_ns", lambda: 1796285350123456789)
    baseline = tmp_path / "custom-baseline.json" if override else default_baseline
    if outcome != "missing":
        reference = (
            read_measurement(record(tmp_path / "reference", BASE_SHA, [90] * 3))
            if outcome == "regression"
            else measured
        )
        write_json(baseline, make_baseline(reference))
    accepted = baseline.read_bytes() if baseline.exists() else None
    output = tmp_path / "results"
    monkeypatch.setenv("V1_PERF_OUTPUT_DIR", str(output))
    monkeypatch.setenv("BUILDKITE_JOB_ID", "current-job")
    monkeypatch.setenv("BUILDKITE_BUILD_URL", "https://buildkite.com/example/builds/1")
    monkeypatch.setenv("BUILDKITE_RETRY_COUNT", "2")
    monkeypatch.setenv("VLLM_GR_TEST_MODEL", "/local/path")
    monkeypatch.setenv("V1_PERF_MODEL_REVISION", "not-the-pin")
    monkeypatch.setenv("V1_PERF_BATCH_SIZES", "8")
    monkeypatch.setenv("V1_PERF_INPUT_LEN", "16")
    monkeypatch.setenv("V1_PERF_GENERATED_STEPS", "9")
    monkeypatch.setenv("V1_PERF_MAX_MODEL_LEN", "128")
    monkeypatch.setenv("V1_PERF_GPU_MEMORY_UTILIZATION", "0.1")
    monkeypatch.setenv("V1_PERF_BEAM_WIDTH", "32")
    monkeypatch.setenv("V1_PERF_WARMUP_RUNS", "1")
    monkeypatch.setenv("V1_PERF_MEASURED_RUNS", "2")
    if override:
        monkeypatch.setenv("V1_PERF_BASELINE_FILE", str(baseline))
    else:
        monkeypatch.setenv("V1_PERF_BASELINE_FILE", "")
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "NVIDIA L4"),
            version=SimpleNamespace(cuda="13.0"),
            __version__="2.13.0",
        ),
    )
    monkeypatch.setattr(benchmark, "version", lambda _: "0.30.0")
    monkeypatch.setattr(benchmark, "_prepare_triples", lambda _: tmp_path / "triples.json")

    def measure(*args: Any, **kwargs: Any) -> None:
        directory = Path(kwargs["env"]["V1_PERF_OUTPUT_DIR"])
        for path in recordings[run.call_count - 1].iterdir():
            (directory / path.name).write_bytes(path.read_bytes())

    run = Mock(side_effect=measure)
    monkeypatch.setattr(subprocess, "run", run)
    if outcome == "passed":
        benchmark.test_beam_v1_performance(tmp_path)
    elif outcome == "missing":
        with pytest.raises(pytest.fail.Exception, match="Missing baseline"):
            benchmark.test_beam_v1_performance(tmp_path)
    else:
        with pytest.raises(AssertionError, match="offline B=1 mean"):
            benchmark.test_beam_v1_performance(tmp_path)
    assert run.call_count == 4
    env = run.call_args.kwargs["env"]
    assert env["VLLM_GR_TEST_MODEL"] == "OpenOneRec/OneRec-1.7B"
    assert env["V1_PERF_MODEL_REVISION"] == "cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b"
    assert env["V1_PERF_BATCH_SIZES"] == "1 2 4"
    assert env["V1_PERF_INPUT_LEN"] == "1024"
    assert env["V1_PERF_GENERATED_STEPS"] == "3"
    assert env["V1_PERF_MAX_MODEL_LEN"] == "8192"
    assert env["V1_PERF_GPU_MEMORY_UTILIZATION"] == "0.7"
    assert env["V1_PERF_BEAM_WIDTH"] == "128"
    assert env["V1_PERF_WARMUP_RUNS"] == "10"
    assert env["V1_PERF_MEASURED_RUNS"] == "20"
    result_file = output / "result_OneRec-1.7B_beam_v1_performance_1796285350123456789.json"
    assert list(output.glob("result_*.json")) == [result_file]
    stored = load_baseline(result_file)
    assert stored["reference"] == measured
    assert not (output / "commit.txt").exists()
    assert not (output / "gpu.csv").exists()
    report = stored["comparison"]
    assert report["complete"] is (outcome != "missing")
    assert bool(report["failures"]) is (outcome != "passed")
    if outcome == "missing":
        assert not baseline.exists()
        assert str(baseline) in report["failures"][0]
    else:
        assert baseline.read_bytes() == accepted

    candidate = output / "beam_v1_performance.json"
    document = load_baseline(candidate, accelerator="NVIDIA L4")
    assert set(document) == {"schema_version", "reference", "calibration", "source"}
    assert document["schema_version"] == 2
    assert document["calibration"]["measurements"] == [read_measurement(p) for p in recordings]
    assert document["reference"]["cases"]["1"]["mean"] == 106
    sources = document["source"]["calibration_runs"]
    assert len(sources) == 4
    assert all(s["commit"] == PR_SHA and s["job_id"] == "current-job" for s in sources)
    resolved_candidate = candidate.resolve()
    expected_artifact_path = (
        resolved_candidate.relative_to(REPO_ROOT).as_posix()
        if resolved_candidate.is_relative_to(REPO_ROOT)
        else str(candidate)
    )
    assert all(s["artifact_path"] == expected_artifact_path for s in sources)
    assert all(
        s["build_url"] == "https://buildkite.com/example/builds/1"
        and s["attempt"] == 3
        and s["artifact_id"] is None
        and s["artifact_url"] is None
        and s["artifact_sha256"] is None
        for s in sources
    )
    assert load_baseline(result_file)["candidate"] == {
        "complete": True,
        "runs": 4,
        "failures": [],
    }
    assert not compare_performance_baseline(candidate, result_file)["failures"]


def test_failed_measurement_cannot_publish_a_stale_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.e2e import test_beam_v1_performance_gpu as benchmark

    candidate = tmp_path / "beam_v1_performance.json"
    write_json(candidate, {"stale": True})
    monkeypatch.setenv("V1_PERF_OUTPUT_DIR", str(tmp_path))
    monkeypatch.delenv("V1_PERF_BASELINE_FILE", raising=False)
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    )
    with pytest.raises(AssertionError, match="visible CUDA device"):
        benchmark.test_beam_v1_performance(tmp_path)
    assert not candidate.exists()


@pytest.mark.parametrize("failed_call", [2, 3, 4])  # type: ignore[misc]
def test_candidate_failure_keeps_a_passing_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_call: int
) -> None:
    from tests.e2e import test_beam_v1_performance_gpu as benchmark

    recorded = record(tmp_path / "recorded", PR_SHA, [100] * 3)
    baseline = make_baseline(read_measurement(record(tmp_path / "reference", BASE_SHA, [100] * 3)))
    run = prepare_benchmark(
        tmp_path, monkeypatch, [recorded] * 4, baseline, fail_on_call=failed_call
    )

    benchmark.test_beam_v1_performance(tmp_path)

    assert run.call_count == failed_call
    output = tmp_path / "results"
    result = load_baseline(next(output.glob("result_*.json")))
    assert result["comparison"]["complete"] and not result["comparison"]["failures"]
    assert result["candidate"]["complete"] is False
    assert result["candidate"]["runs"] == failed_call - 1
    assert result["candidate"]["failures"]
    assert not (output / "beam_v1_performance.json").exists()


@pytest.mark.parametrize("failed_call", [2, 3, 4])  # type: ignore[misc]
def test_candidate_failure_does_not_mask_a_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_call: int
) -> None:
    from tests.e2e import test_beam_v1_performance_gpu as benchmark

    recorded = record(tmp_path / "recorded", PR_SHA, [100] * 3)
    baseline = make_baseline(read_measurement(record(tmp_path / "reference", BASE_SHA, [90] * 3)))
    prepare_benchmark(tmp_path, monkeypatch, [recorded] * 4, baseline, fail_on_call=failed_call)

    with pytest.raises(AssertionError, match="offline B=1 mean"):
        benchmark.test_beam_v1_performance(tmp_path)

    output = tmp_path / "results"
    result = load_baseline(next(output.glob("result_*.json")))
    assert result["comparison"]["complete"] and result["comparison"]["failures"]
    assert result["candidate"]["complete"] is False
    assert result["candidate"]["runs"] == failed_call - 1
    assert not (output / "beam_v1_performance.json").exists()


def test_candidate_commit_mismatch_prevents_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.e2e import test_beam_v1_performance_gpu as benchmark

    first = record(tmp_path / "recorded-1", PR_SHA, [100] * 3)
    second = record(tmp_path / "recorded-2", BASE_SHA, [100] * 3)
    baseline = make_baseline(read_measurement(record(tmp_path / "reference", BASE_SHA, [100] * 3)))
    run = prepare_benchmark(tmp_path, monkeypatch, [first, second], baseline)

    benchmark.test_beam_v1_performance(tmp_path)

    assert run.call_count == 2
    output = tmp_path / "results"
    result = load_baseline(next(output.glob("result_*.json")))
    assert result["candidate"]["complete"] is False
    assert "same commit" in result["candidate"]["failures"][0]
    assert not (output / "beam_v1_performance.json").exists()


@pytest.mark.parametrize("corruption", ["setup-list", "null-case", "missing-mean"])  # type: ignore[misc]
def test_candidate_malformed_measurement_keeps_a_passing_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corruption: str
) -> None:
    from benchmarks.beam_search.compare_latency_ab import CROSS_RUNTIME_SETUP_KEYS
    from tests.e2e import test_beam_v1_performance_gpu as benchmark

    recorded = record(tmp_path / "recorded", PR_SHA, [100] * 3)
    corrupted = record(tmp_path / "corrupted", PR_SHA, [100] * 3)
    if corruption == "setup-list":
        # Membership checks pass, then setup[key] raises TypeError.
        write_json(corrupted / "setup.json", list(CROSS_RUNTIME_SETUP_KEYS))
    else:
        data = json.loads((corrupted / "offline.json").read_text(encoding="utf-8"))
        if corruption == "null-case":
            data["cases"][0] = None
        else:
            del data["cases"][0]["group_latency_ms"]
        write_json(corrupted / "offline.json", data)
    baseline = make_baseline(read_measurement(record(tmp_path / "reference", BASE_SHA, [100] * 3)))
    run = prepare_benchmark(tmp_path, monkeypatch, [recorded, corrupted], baseline)

    benchmark.test_beam_v1_performance(tmp_path)

    assert run.call_count == 2
    output = tmp_path / "results"
    result = load_baseline(next(output.glob("result_*.json")))
    assert result["comparison"]["complete"] and not result["comparison"]["failures"]
    assert result["candidate"]["complete"] is False
    assert result["candidate"]["failures"]
    assert not (output / "beam_v1_performance.json").exists()


def test_candidate_null_case_does_not_mask_a_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.e2e import test_beam_v1_performance_gpu as benchmark

    recorded = record(tmp_path / "recorded", PR_SHA, [100] * 3)
    corrupted = record(tmp_path / "corrupted", PR_SHA, [100] * 3)
    data = json.loads((corrupted / "offline.json").read_text(encoding="utf-8"))
    data["cases"][0] = None
    write_json(corrupted / "offline.json", data)
    baseline = make_baseline(read_measurement(record(tmp_path / "reference", BASE_SHA, [90] * 3)))
    prepare_benchmark(tmp_path, monkeypatch, [recorded, corrupted], baseline)

    with pytest.raises(AssertionError, match="offline B=1 mean"):
        benchmark.test_beam_v1_performance(tmp_path)

    output = tmp_path / "results"
    result = load_baseline(next(output.glob("result_*.json")))
    assert result["comparison"]["complete"] and result["comparison"]["failures"]
    assert result["candidate"]["complete"] is False
    assert not (output / "beam_v1_performance.json").exists()


def test_artifact_path_is_relative_only_inside_the_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.e2e import test_beam_v1_performance_gpu as benchmark

    repository = (tmp_path / "repo").resolve()
    monkeypatch.setattr("tests.e2e.test_beam_v1_performance_gpu.REPO_ROOT", repository)
    inside = repository / "v1_performance_results/beam_v1_performance.json"
    outside = tmp_path / "external/beam_v1_performance.json"
    assert benchmark._artifact_path(inside) == "v1_performance_results/beam_v1_performance.json"
    assert benchmark._artifact_path(outside) == str(outside)


@pytest.mark.parametrize("outcome", ["passed", "regression"])  # type: ignore[misc]
def test_failed_diagnostic_update_keeps_the_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    from tests.e2e import test_beam_v1_performance_gpu as benchmark

    recorded = record(tmp_path / "recorded", PR_SHA, [100] * 3)
    reference = 100 if outcome == "passed" else 90
    baseline = make_baseline(
        read_measurement(record(tmp_path / "reference", BASE_SHA, [reference] * 3))
    )
    prepare_benchmark(tmp_path, monkeypatch, [recorded] * 4, baseline)
    # Fail the second atomic result update, which records the candidate.
    updates = {"count": 0}

    def write_json_that_fails(path: Path, value: dict[str, Any]) -> None:
        if path.name.startswith("result_") and path.name.endswith(".tmp"):
            updates["count"] += 1
            if updates["count"] == 2:
                raise OSError(28, "No space left on device")
        write_json(path, value)

    monkeypatch.setattr("tests.e2e.test_beam_v1_performance_gpu.write_json", write_json_that_fails)

    if outcome == "passed":
        benchmark.test_beam_v1_performance(tmp_path)
    else:
        with pytest.raises(AssertionError, match="offline B=1 mean"):
            benchmark.test_beam_v1_performance(tmp_path)

    stored = load_baseline(next((tmp_path / "results").glob("result_*.json")))
    assert stored["comparison"]["complete"] is True
    assert bool(stored["comparison"]["failures"]) is (outcome == "regression")
    assert "candidate" not in stored


@pytest.mark.parametrize("outcome", ["passed", "regression"])  # type: ignore[misc]
def test_missing_saved_comparison_fails_the_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    from tests.e2e import test_beam_v1_performance_gpu as benchmark

    recorded = record(tmp_path / "recorded", PR_SHA, [100] * 3)
    reference = 100 if outcome == "passed" else 90
    baseline = make_baseline(
        read_measurement(record(tmp_path / "reference", BASE_SHA, [reference] * 3))
    )
    prepare_benchmark(tmp_path, monkeypatch, [recorded] * 4, baseline)

    def write_json_that_fails(path: Path, value: dict[str, Any]) -> None:
        if path.name.startswith("result_") and path.name.endswith(".tmp"):
            raise OSError(28, "No space left on device")
        write_json(path, value)

    monkeypatch.setattr("tests.e2e.test_beam_v1_performance_gpu.write_json", write_json_that_fails)
    if outcome == "passed":
        with pytest.raises(AssertionError, match="does not contain the completed comparison"):
            benchmark.test_beam_v1_performance(tmp_path)
    else:
        with pytest.raises(AssertionError, match="offline B=1 mean"):
            benchmark.test_beam_v1_performance(tmp_path)

    stored = json.loads(next((tmp_path / "results").glob("result_*.json")).read_text())
    assert stored["comparison"]["complete"] is False


def test_candidate_cannot_replace_the_checked_in_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.e2e import test_beam_v1_performance_gpu as benchmark

    checked_in = tmp_path / "checked/tests/baseline"
    monkeypatch.setattr(baseline_helpers, "BASELINE_DIR", checked_in)
    monkeypatch.setenv("V1_PERF_OUTPUT_DIR", str(checked_in))
    monkeypatch.setenv("V1_PERF_BASELINE_FILE", str(tmp_path / "custom-baseline.json"))
    with pytest.raises(pytest.fail.Exception, match="must not replace the checked-in baseline"):
        benchmark.test_beam_v1_performance(tmp_path)


def test_performance_case_cannot_overwrite_accepted_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.e2e import test_beam_v1_performance_gpu as benchmark

    accepted = tmp_path / "result_OneRec-1.7B_beam_v1_performance_1796285350123456789.json"
    accepted.write_text("preserve accepted data", encoding="utf-8")
    monkeypatch.setenv("V1_PERF_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("V1_PERF_BASELINE_FILE", str(accepted))
    with pytest.raises(pytest.fail.Exception, match="outside the measurement output"):
        benchmark.test_beam_v1_performance(tmp_path)
    assert accepted.read_text(encoding="utf-8") == "preserve accepted data"
