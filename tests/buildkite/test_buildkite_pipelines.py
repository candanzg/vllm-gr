# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check test and benchmark entry points in the Buildkite pipelines."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize(  # type: ignore[misc]
    "platform,image,hardware,other_image",
    [("gpu", "cuda", "l4_1", "npu"), ("npu", "npu", "a2b3_npu_1", "cuda")],
)
def test_weekly_full_recall(platform: str, image: str, hardware: str, other_image: str) -> None:
    root = REPO_ROOT / ".buildkite"
    flag = f"WEEKLY_{platform.upper()}_RECALL"
    schedule = json.loads((root / f"schedules/weekly-{platform}-recall.json").read_text())
    assert schedule["cronline"] == "30 23 * * 6 Asia/Shanghai"
    assert schedule["branch"] == "main" and schedule["env"] == {flag: "1"}
    steps = yaml.safe_load((root / "ci-steps.yml").read_text())["steps"]
    jobs = {step["key"]: step for step in steps if "key" in step}
    upload = jobs[f"upload-{image}-weekly-pipeline"]
    assert f'build.env("{flag}") == "1"' in upload["if"]
    assert (
        'build.branch == "main"' in upload["if"] and "build.pull_request.id == null" in upload["if"]
    )
    assert upload["depends_on"] == f"{image}-image-build"
    for key in (
        f"{other_image}-image-build",
        "upload-merge-pipeline",
        "upload-npu-merge-pipeline",
        "upload-cuda-nightly-pipeline",
        "upload-npu-nightly-pipeline",
    ):
        assert f'build.env("{flag}") != "1"' in jobs[key]["if"]
    pipeline = REPO_ROOT / shlex.split(upload["command"])[-1]
    (job,) = yaml.safe_load(pipeline.read_text())["steps"]
    assert job["depends_on"] == upload["key"]
    assert job["mirror_hardwares"] == hardware
    args = shlex.split(job["command"])
    assert (
        f"l5 and {platform}_test" in args
        and "--run-slow" in args
        and "--strict-test-levels" in args
    )
    assert args[-1] == f"tests/e2e/test_beam_search_recall_full_{platform}.py"
    assert (REPO_ROOT / args[-1]).is_file()
    if platform == "gpu":
        assert job["env"]["V1_RECALL_GPU_MEMORY_UTILIZATION"] == "0.7"
    else:
        assert job["env"]["VLLM_GR_TARGET_DEVICE"] == "npu"
        assert job["env"]["VLLM_PLUGINS"] == "vllm_gr,vllm_gr_ascend"
    output = job["env"]["V1_FULL_RECALL_OUTPUT_DIR"]
    assert f"{output}/*.json" in job["artifact_paths"]
    assert f"{output}/*.log" in job["artifact_paths"]


def test_weekly_npu_recall_keeps_cuda_image_for_l1_parity() -> None:
    steps = yaml.safe_load((REPO_ROOT / ".buildkite/ci-steps.yml").read_text())["steps"]
    jobs = {step["key"]: step for step in steps if "key" in step}
    conditions = {key: " ".join(job["if"].split()) for key, job in jobs.items() if "if" in job}
    main = 'build.branch == "main" && build.pull_request.id == null'
    parity = 'build.env("L1_PARITY") == "1"'
    assert conditions["upload-l1-parity"] == f"{main} && {parity}"
    assert jobs["upload-l1-parity"]["depends_on"] == "cuda-image-build"
    assert conditions["npu-image-build"].startswith(
        f'({main} && (build.env("WEEKLY_GPU_RECALL") != "1" || '
        'build.env("WEEKLY_NPU_RECALL") == "1")) || '
    )
    # On a non-PR main build with only WEEKLY_NPU_RECALL set, all other
    # alternatives are false. L1 parity must independently enable CUDA.
    assert set(conditions["cuda-image-build"].split(" || ")) == {
        'build.branch != "main"',
        "build.pull_request.id != null",
        'build.env("WEEKLY_NPU_RECALL") != "1"',
        'build.env("WEEKLY_GPU_RECALL") == "1"',
        parity,
    }


def test_weekly_flags_do_not_suppress_pr_jobs() -> None:
    steps = yaml.safe_load((REPO_ROOT / ".buildkite/ci-steps.yml").read_text())["steps"]
    conditions = {s["key"]: " ".join(s["if"].split()) for s in steps if "if" in s}
    # A pull request always builds the CUDA image, even with an NPU-only flag.
    assert conditions["cuda-image-build"].startswith(
        'build.branch != "main" || build.pull_request.id != null || '
    )
    for key in ("upload-merge-pipeline", "upload-npu-merge-pipeline"):
        assert conditions[key] == (
            'build.env("NIGHTLY") != "1" && '
            '((build.branch == "main" && build.pull_request.id == null && '
            'build.env("WEEKLY_GPU_RECALL") != "1" && build.env("WEEKLY_NPU_RECALL") != "1") || '
            '(build.pull_request.id != null && build.pull_request.base_branch == "main" && '
            'build.pull_request.draft == false && build.pull_request.labels includes "merge-test"))'
        )


@pytest.mark.parametrize(  # type: ignore[misc]
    "base,draft,labels,weekly",
    [
        ("main", False, {"weekly-test"}, True),
        ("main", True, {"weekly-test"}, False),
        ("release", False, {"weekly-test"}, False),
        ("main", False, {"nightly-test"}, False),
        ("main", False, set(), False),
    ],
)
def test_weekly_pr_selection(base: str, draft: bool, labels: set[str], weekly: bool) -> None:
    steps = yaml.safe_load((REPO_ROOT / ".buildkite/ci-steps.yml").read_text())["steps"]
    conditions = {s["key"]: " ".join(s["if"].split()) for s in steps if "if" in s}
    assert "build.pull_request.id != null" in conditions["cuda-image-build"].split(" || ")
    # The first branch is schedule-only. Evaluate the actual PR guards and
    # label alternatives for each upload and its NPU image dependency.
    guards = {
        "build.pull_request.id != null": True,
        'build.pull_request.base_branch == "main"': base == "main",
        "build.pull_request.draft == false": not draft,
    }
    selected = {"cuda-image-build"}
    for key in ("npu-image-build", "upload-cuda-weekly-pipeline", "upload-npu-weekly-pipeline"):
        scheduled, pr = conditions[key].split(") || (")
        assert scheduled.startswith('(build.branch == "main" && build.pull_request.id == null && ')
        *terms, alternatives = pr.removesuffix(")").split(" && ")
        assert set(terms) == set(guards)
        checks = alternatives.removeprefix("(").removesuffix(")").split(" || ")
        if all(guards[t] for t in terms) and any(
            f'build.pull_request.labels includes "{label}"' in checks for label in labels
        ):
            selected.add(key)

    uploads = {"upload-cuda-weekly-pipeline", "upload-npu-weekly-pipeline"}
    assert selected & uploads == (uploads if weekly else set())
    if weekly:
        assert {"cuda-image-build", "npu-image-build"} <= selected


def test_buildkite_ready_runs_migrated_benchmarks() -> None:
    ready = yaml.safe_load((REPO_ROOT / ".buildkite/test-cuda-ready.yml").read_text())
    jobs = {step["key"]: step for step in ready["steps"] if "key" in step}
    assert "beam-v1-performance" in jobs
    assert jobs["beam-v1-performance"]["label"] == "Beam Search Performance Test"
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


@pytest.mark.parametrize(  # type: ignore[misc]
    ("pipeline", "key"),
    [("ready", "unit-tests"), ("merge", "merge-unit-tests")],
)
def test_cuda_unit_jobs_select_only_cpu_tests(pipeline: str, key: str) -> None:
    config = yaml.safe_load((REPO_ROOT / f".buildkite/test-cuda-{pipeline}.yml").read_text())
    job = next(step for step in config["steps"] if step.get("key") == key)
    args = shlex.split(job["command"])
    assert args[args.index("-m") + 1] == (
        "(l1) and (cpu_test and not gpu_test and not npu_test and not mlu_test)"
    )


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


def _assert_single_pytest_target(args: list[str], name: str) -> None:
    collected = subprocess.run(
        [sys.executable, *args[1:], "--collect-only", "-q"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert collected.returncode == 0, collected.stdout + collected.stderr
    assert f"<Function {name}>" in collected.stdout
    assert collected.stdout.count("<Function ") == 1


def test_npu_nightly_offline_benchmark_matrix(tmp_path: Path) -> None:
    nightly = yaml.safe_load((REPO_ROOT / ".buildkite/test-npu-nightly.yml").read_text())
    (job,) = [step for step in nightly["steps"] if step.get("key") == "npu-e2e-benchmark"]
    assert job["depends_on"] == "upload-npu-nightly-pipeline"
    assert job["mirror_hardwares"] == "a2b3_npu_1"
    assert job["env"]["VLLM_GR_TARGET_DEVICE"] == "npu"
    assert job["env"]["VLLM_PLUGINS"] == "vllm_gr,vllm_gr_ascend"
    assert "generated_data/benchmark_e2e/**/vllm-gr-npu-e2e.json" in job["artifact_paths"]
    preflight, separator, command = job["command"].partition("&&")
    assert separator
    check = shlex.split(preflight)
    assert check[:2] == ["python", "-c"]
    # Isolate the probe from any installed accelerator runtime on the CI host.
    (tmp_path / "torch.py").write_text(
        "import os, types\nnpu = types.SimpleNamespace(is_available=lambda: os.environ['VISIBLE'] == '1')\n"
    )
    for installed, visible in ((False, True), (True, False), (True, True)):
        if installed:
            (tmp_path / "torch_npu.py").touch()
        result = subprocess.run(
            [sys.executable, "-S", *check[1:]],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": "", "VISIBLE": str(int(visible))},
            capture_output=True,
            text=True,
        )
        assert (result.returncode == 0) == (installed and visible), result.stderr

    args = shlex.split(command)
    assert args[args.index("-m", args.index("pytest")) + 1] == "l4 and npu_test"
    assert "--run-slow" in args and "--strict-test-levels" in args
    assert args[-1] == "tests/e2e/test_npu_offline_benchmark.py"
    _assert_single_pytest_target(args, "test_npu_offline_benchmark_matrix")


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


def test_npu_ready_beam_search_performance() -> None:
    ready = yaml.safe_load((REPO_ROOT / ".buildkite/test-npu-ready.yml").read_text())
    (job,) = [s for s in ready["steps"] if s.get("key") == "npu-beam-search-performance"]
    assert job["label"] == "NPU Beam Search Performance Test"
    assert job["depends_on"] == "upload-npu-ready-pipeline"
    assert job["mirror_hardwares"] == "a2b3_npu_1"
    assert job["timeout_in_minutes"] == 180
    args = shlex.split(job["command"])
    assert args[args.index("-m", args.index("pytest")) + 1] == "l4 and npu_test"
    assert "--strict-test-levels" in args and "--run-slow" in args
    assert args[-1] == "tests/e2e/test_beam_search_performance_npu.py"
    assert (REPO_ROOT / args[-1]).is_file()
    root = job["env"]["PERF_OUTPUT_DIR"]
    assert root == "performance_results_npu"
    baseline = REPO_ROOT / "tests/baseline/beam_search_performance_npu.json"
    assert baseline.is_file()
    assert job["env"]["VLLM_GR_TARGET_DEVICE"] == "npu"
    assert job["env"]["VLLM_PLUGINS"] == "vllm_gr,vllm_gr_ascend"
    document = json.loads(baseline.read_text(encoding="utf-8"))
    assert set(document) == {"schema_version", "hardware_baselines"}
    assert document.get("schema_version") == 2
    assert isinstance(document.get("hardware_baselines"), dict)
    assert "V1_PERF_NPU_CALIBRATE" not in job["env"]
    _assert_single_pytest_target(args, "test_beam_search_performance_npu")
    assert set(job["artifact_paths"]) >= {
        f"{root}/result_*.json",
        f"{root}/{baseline.name}",
        f"{root}/run-*/result.json",
        f"{root}/run-*/b*/measurement.json",
        f"{root}/**/*.log",
    }
