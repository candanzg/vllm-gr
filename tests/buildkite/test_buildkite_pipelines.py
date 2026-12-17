# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check test and benchmark entry points in the Buildkite pipelines."""

import json
import shlex

import pytest
import yaml

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_weekly_full_recall_gpu() -> None:
    root = REPO_ROOT / ".buildkite"
    schedule = json.loads((root / "schedules/weekly-gpu-recall.json").read_text())
    assert schedule["cronline"] == "30 23 * * 6 Asia/Shanghai"
    assert schedule["branch"] == "main" and schedule["env"] == {"WEEKLY_GPU_RECALL": "1"}
    steps = yaml.safe_load((root / "ci-steps.yml").read_text())["steps"]
    jobs = {step["key"]: step for step in steps if "key" in step}
    upload = jobs["upload-cuda-weekly-pipeline"]
    assert 'build.env("WEEKLY_GPU_RECALL") == "1"' in upload["if"]
    assert (
        'build.branch == "main"' in upload["if"] and "build.pull_request.id == null" in upload["if"]
    )
    assert upload["depends_on"] == "cuda-image-build"
    for key in ("npu-image-build", "upload-merge-pipeline", "upload-cuda-nightly-pipeline"):
        assert 'build.env("WEEKLY_GPU_RECALL") != "1"' in jobs[key]["if"]
    pipeline = REPO_ROOT / shlex.split(upload["command"])[-1]
    (job,) = yaml.safe_load(pipeline.read_text())["steps"]
    assert job["depends_on"] == upload["key"]
    assert job["mirror_hardwares"] == "l4_1"
    args = shlex.split(job["command"])
    assert "l5 and gpu_test" in args and "--run-slow" in args and "--strict-test-levels" in args
    assert args[-1] == "tests/e2e/test_beam_search_recall_full_gpu.py"
    assert (REPO_ROOT / args[-1]).is_file()
    output = job["env"]["V1_FULL_RECALL_OUTPUT_DIR"]
    assert f"{output}/*.json" in job["artifact_paths"]
    assert f"{output}/*.log" in job["artifact_paths"]


def test_buildkite_ready_runs_migrated_benchmarks() -> None:
    ready = yaml.safe_load((REPO_ROOT / ".buildkite/test-cuda-ready.yml").read_text())
    jobs = {step["key"]: step for step in ready["steps"] if "key" in step}
    assert "beam-v1-performance" in jobs
    assert "decode-benchmark" in jobs
    beam = jobs["beam-v1-performance"]
    assert "test_beam_v1_performance_gpu.py" in beam["command"]
    output = beam["env"]["V1_PERF_OUTPUT_DIR"]
    assert f"{output}/result_*.json" in beam["artifact_paths"]
    assert f"{output}/beam_v1_performance.json" in beam["artifact_paths"]
    assert "test_beam_search_recall_gpu.py" in jobs["decode-benchmark"]["command"]
    assert "[compare]" not in jobs["beam-v1-performance"]["command"]
    assert "find-beam" not in jobs["beam-v1-performance"]["command"]
    merge = yaml.safe_load((REPO_ROOT / ".buildkite/test-cuda-merge.yml").read_text())
    assert "tests/e2e/test_beam_v1_performance_gpu.py" not in yaml.safe_dump(merge)


def test_buildkite_nightly_targets_exist() -> None:
    for platform in ("cuda", "npu"):
        nightly = yaml.safe_load(
            (REPO_ROOT / f".buildkite/test-{platform}-nightly.yml").read_text()
        )
        for step in nightly["steps"]:
            for job in step.get("steps", (step,)):
                for arg in shlex.split(job["command"]):
                    if arg.startswith("tests/"):
                        target = arg.split("::", 1)[0]
                        assert (REPO_ROOT / target).exists(), f"{job['key']}: {target}"


def test_buildkite_npu_decode_benchmark() -> None:
    ready = yaml.safe_load((REPO_ROOT / ".buildkite/test-npu-ready.yml").read_text())
    (job,) = [step for step in ready["steps"] if step.get("key") == "npu-decode-benchmark"]
    assert job["depends_on"] == "upload-npu-ready-pipeline"
    assert job["mirror_hardwares"] == "a2b3_npu_1"
    assert job["timeout_in_minutes"] == 360
    args = shlex.split(job["command"])
    assert args[args.index("-m", args.index("pytest")) + 1] == "l4 and npu_test"
    assert "--run-slow" in args and "--strict-test-levels" in args
    assert args[-1] == "tests/e2e/test_beam_search_recall_npu.py"
    assert (REPO_ROOT / args[-1]).is_file()
    output = job["env"]["V1_RECALL_OUTPUT_DIR"]
    assert output == "v1_recall_results_npu"
    for suffix in ("json", "log", "txt", "md"):
        assert f"{output}/**/*.{suffix}" in job["artifact_paths"]
    baseline = REPO_ROOT / "tests/baseline/beam_v1_recall_npu.json"
    assert (job["env"].get("V1_RECALL_NPU_CALIBRATE") == "1") == (not baseline.exists())
