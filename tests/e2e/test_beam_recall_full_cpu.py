# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise the weekly full-split gate without downloading weights or using CUDA."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.e2e import beam_recall_full as worker
from tests.e2e import test_beam_search_recall_full_gpu as gate
from tests.helpers.result import read_json, write_json

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_top_32_of_128_and_incomplete_batches() -> None:
    assert worker.WIDTH == 128
    assert list(worker._batches([[1]] * 7)) == [(0, 4), (4, 6), (6, 7)]
    assert list(worker._batches([[1] * 20000] * 4)) == [(0, 2), (2, 4)]
    assert (
        worker._choose_item(
            [
                {"iid": 11, "count_after_downsample": 2},
                {"iid": 3, "count_after_downsample": 1},
                {"iid": 9, "count_after_downsample": 2},
            ]
        )
        == 9
    )

    def text(i: int) -> str:
        return f"<|sid_begin|><s_a_0><s_b_0><s_c_{i}><|sid_end|>"

    tokenizer = SimpleNamespace(
        encode=lambda *a, **kw: [1], decode=lambda tokens, **kw: text(tokens[0])
    )
    beams = [SimpleNamespace(token_ids=(i,), cumulative_logprob=-i) for i in range(1, 129)]
    output = SimpleNamespace(prompt_token_ids=(1,), sequences=beams)
    engine = SimpleNamespace(beam_search=lambda batch, *a, **kw: [output] * len(batch))
    rows = [
        {"prompt": "p", "ground_truth": text(32), "metadata": {"answer_pid": [42]}},
        {"prompt": "q", "ground_truth": text(33), "metadata": {"answer_iid": "[43]"}},
    ]
    args = (engine, SimpleNamespace(max_tokens=5), tokenizer, rows, {32: 42, 33: 43}, False)
    assert worker._measure_task(*args) == {"sid_recall@32": 0.5, "item_recall@32": 0.5}
    beams.pop()
    with pytest.raises(ValueError, match="128 finite"):
        worker._measure_task(*args)


@pytest.mark.parametrize("factor", [0.97, 1.03, 0.96999, 1.03001])  # type: ignore[misc]
def test_relative_limit_and_saved_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, factor: float
) -> None:
    output = tmp_path / "out"
    monkeypatch.setenv("V1_FULL_RECALL_OUTPUT_DIR", str(output))
    monkeypatch.setattr(gate, "_snapshots", lambda ref: (tmp_path, tmp_path))
    baseline = read_json(gate.BASELINE)
    calls: list[tuple[str, str]] = []

    def measure(command: list[str], env: dict[str, str], log: Path) -> None:
        kind, mode, part = command[-3:]
        calls.append((kind, mode))
        result: dict[str, Any] = {
            "runtime": dict(baseline["runtime"], device="NVIDIA L4"),
            "tasks": {},
        }
        if mode == "constrained":
            result["digest"] = baseline["constraint_table_digests"][kind]
        for task in worker.GROUPS[kind]:
            row = baseline["tasks"][task]
            metrics = {key: value * factor for key, value in row[mode].items()}
            result["tasks"][task] = {"sample_count": row["sample_count"], "metrics": metrics}
        write_json(tmp_path / part, result)

    monkeypatch.setattr(gate, "_run_logged", measure)
    if 0.97 <= factor <= 1.03:
        gate.test_beam_search_recall_full_gpu(tmp_path)
    else:
        with pytest.raises(AssertionError, match="Relative error exceeds 3%") as exc:
            gate.test_beam_search_recall_full_gpu(tmp_path)
        assert str(exc.value).count("relative error=") == 20
    assert len(calls) == len(set(calls)) == 4
    result = read_json(output / gate.BASELINE.name)
    assert result.keys() == baseline.keys()
    assert result["runtime"]["device"] == "NVIDIA L4"
    assert result["settings"]["beam_width"] == result["settings"]["candidate_width"] == 128
    assert result["tasks"]["product"]["item_type"] == "IID"
    assert sum(row["sample_count"] for row in result["tasks"].values()) == 130259
    assert read_json(gate.BASELINE) == baseline


def test_single_failure_and_incomplete_split(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    result = read_json(gate.BASELINE)
    result["settings"] = worker.SETTINGS
    video = result["tasks"]["video"]
    video["unconstrained"]["item_recall@32"] *= 0.96
    write_json(path, result)
    with pytest.raises(AssertionError, match=r"tasks\.video\.unconstrained\.item_recall@32"):
        gate._check_result(path)
    video["sample_count"] -= 1
    write_json(path, result)
    with pytest.raises(AssertionError, match="incomplete split"):
        gate._check_result(path)
    del result["tasks"]["ad"]
    write_json(path, result)
    with pytest.raises(AssertionError):
        gate._check_result(path)
