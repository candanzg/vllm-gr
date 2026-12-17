# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Weekly full-split OneRec Recall@32 gate. Do not reuse the sampled L4 workload."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.beam_recall_full import GROUPS, METRICS, MODES, SETTINGS
from tests.e2e.beam_recall_gate import _run_logged
from tests.helpers.baseline import (
    MetricRule,
    compare_baseline,
    get_baseline_path,
    read_baseline,
)
from tests.helpers.paths import REPO_ROOT
from tests.helpers.result import read_json, write_json

pytestmark = [
    pytest.mark.gpu_test,
    pytest.mark.l5,
    pytest.mark.model_test,
    pytest.mark.slow,
    pytest.mark.timeout(0),
]

BASELINE = get_baseline_path("beam_search_recall_accuracy_full.json")
LIMIT_PERCENT = 3.0


def _snapshots(reference: dict[str, Any]) -> tuple[Path, Path]:
    from huggingface_hub import snapshot_download

    model = snapshot_download(repo_id=reference["model"], revision=reference["model_revision"])
    files = [f"{task}/{task}_test.parquet" for tasks in GROUPS.values() for task in tasks]
    dataset = snapshot_download(
        repo_id=reference["dataset"],
        repo_type="dataset",
        revision=reference["dataset_revision"],
        allow_patterns=[
            f"benchmark_data/{path}" for path in [*files, "sid2pid.json", "sid2iid.json"]
        ],
    )
    return Path(model), Path(dataset) / "benchmark_data"


def _measure(reference: dict[str, Any], work: Path, output: Path) -> dict[str, Any]:
    model, data = _snapshots(reference)
    # The mirror revision identifies the same benchmark files used in calibration.
    result = {
        key: reference[key]
        for key in (
            "model",
            "model_revision",
            "dataset",
            "dataset_revision",
            "modelscope_revision",
            "item_mapping",
        )
    }
    result.update(
        schema_version=1,
        metric_scale="fraction",
        sample_selection="full test split",
        vllm_gr_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip(),
        settings=SETTINGS,
        constraint_table_digests={},
        constraint_workload_digests={},
        tasks={},
    )
    env = {**os.environ, "VLLM_GR_TARGET_DEVICE": "cuda", "PYTHONUNBUFFERED": "1"}
    for kind, tasks in GROUPS.items():
        for mode in MODES:
            name = f"{kind.lower()}-{mode}"
            part = work / f"{name}.json"
            _run_logged(
                [
                    sys.executable,
                    "-m",
                    "tests.e2e.beam_recall_full",
                    str(model),
                    str(data),
                    kind,
                    mode,
                    str(part),
                ],
                env,
                output / f"{name}.log",
            )
            group = read_json(part)
            runtime = result.setdefault("runtime", group["runtime"])
            assert runtime == group["runtime"], "Inconsistent runtime across Recall measurements"
            if mode == "constrained":
                digests = group["digests"]
                result["constraint_table_digests"][kind] = {
                    "artifact": digests["artifact"],
                    "tokenizer": digests["tokenizer"],
                }
                result["constraint_workload_digests"][kind] = digests["workload"]
            assert set(group["tasks"]) == set(tasks)
            for task in tasks:
                measured = group["tasks"][task]
                row = result["tasks"].setdefault(task, {"item_type": kind})
                count = measured["sample_count"]
                mode_count = row.setdefault("sample_count", count)
                assert mode_count == count, f"{task}: modes differ in size"
                digest = row.setdefault(
                    "prompt_workload_digest", measured["prompt_workload_digest"]
                )
                assert digest == measured["prompt_workload_digest"], (
                    f"{task}: modes differ in ordered prompts"
                )
                row[mode] = measured["metrics"]
    return result


def _check_result(path: Path) -> None:
    expected, actual = read_baseline(BASELINE), read_json(path)
    assert actual.keys() == expected.keys()
    for field in (
        "schema_version",
        "sample_selection",
        "metric_scale",
        "model",
        "model_revision",
        "dataset",
        "dataset_revision",
        "modelscope_revision",
        "item_mapping",
        "constraint_workload_digests",
    ):
        assert actual[field] == expected[field], f"Full Recall workload mismatch: {field}"
    assert actual["runtime"].keys() == expected["runtime"].keys()
    assert actual["runtime"]["dtype"] == expected["runtime"]["dtype"]
    # Whole-file artifact digests embed runtime tokenizer metadata and may
    # differ across environments; retain them for diagnostics only.
    assert actual["constraint_table_digests"].keys() == GROUPS.keys()
    for kind, digests in actual["constraint_table_digests"].items():
        assert digests.keys() == {"artifact", "tokenizer"}, f"constraint digests for {kind}"
        assert all(
            isinstance(value, str) and value.startswith("sha256:") and len(value) == 71
            for value in digests.values()
        ), f"invalid constraint digests for {kind}"
    assert actual["settings"] == expected["settings"] == SETTINGS
    tasks = {task: kind for kind, names in GROUPS.items() for task in names}
    assert actual["tasks"].keys() == expected["tasks"].keys() == tasks.keys()
    rules = []
    for task, kind in tasks.items():
        row, baseline = actual["tasks"][task], expected["tasks"][task]
        assert (
            row.keys()
            == baseline.keys()
            == {
                "sample_count",
                "item_type",
                "prompt_workload_digest",
                *MODES,
            }
        )
        assert row["item_type"] == baseline["item_type"] == kind
        assert row["sample_count"] == baseline["sample_count"] > 0, f"{task}: incomplete split"
        assert row["prompt_workload_digest"] == baseline["prompt_workload_digest"], (
            f"tasks.{task}.prompt_workload_digest: ordered prompts differ from the baseline"
        )
        for mode in MODES:
            assert row[mode].keys() == baseline[mode].keys() == set(METRICS)
            for metric in METRICS:
                key = f"tasks.{task}.{mode}.{metric}"
                assert 0 <= row[mode][metric] <= 1, f"{key}: invalid Recall"
                rules.append(
                    MetricRule(key, (-LIMIT_PERCENT, LIMIT_PERCENT), higher_is_better=True)
                )
    report = compare_baseline(BASELINE, path, rules)
    failures = [
        f"{r['parameter']}: measured={r['result_value']:.10g}, baseline={r['baseline_value']:.10g}, "
        f"relative error={abs(r['change_percent']):.8g}%"
        for r in report["rows"]
        if r["status"] == "FAIL"
    ]
    if failures:
        raise AssertionError(f"Relative error exceeds {LIMIT_PERCENT:g}%:\n" + "\n".join(failures))


def test_beam_search_recall_full_gpu(tmp_path: Path) -> None:
    if not (directory := os.environ.get("V1_FULL_RECALL_OUTPUT_DIR", "")):
        pytest.skip("Set V1_FULL_RECALL_OUTPUT_DIR to run the full OneRec GPU gate")
    output = Path(directory).resolve()
    output.mkdir(parents=True, exist_ok=True)
    path = output / BASELINE.name
    if path.exists():
        pytest.fail(f"Refusing to overwrite an existing result or baseline: {path}")
    result = _measure(read_baseline(BASELINE), tmp_path, output)
    # Preserve the measured artifact even when the subsequent comparison fails.
    write_json(path, result)
    print(f"Full Recall result: {path}")
    _check_result(path)
