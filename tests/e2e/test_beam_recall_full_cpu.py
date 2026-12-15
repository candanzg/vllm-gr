# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise the weekly full-split gate without downloading weights or using CUDA."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest

from tests.e2e import beam_recall_full as worker
from tests.e2e import beam_recall_full_gate as gate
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
@pytest.mark.parametrize("device", ["cuda", "npu"])  # type: ignore[misc]
def test_relative_limit_and_saved_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, factor: float, device: Literal["cuda", "npu"]
) -> None:
    output = tmp_path / "out"
    monkeypatch.setenv("V1_FULL_RECALL_OUTPUT_DIR", str(output))
    monkeypatch.setattr(gate, "_snapshots", lambda ref: (tmp_path, tmp_path))
    baseline = read_json(gate.BASELINES["cuda"])
    if device == "npu":
        # Use synthetic metadata and distinct scores only in this isolated fixture.
        baseline["settings"] = worker.SETTINGS
        runtime = baseline["runtime"]
        del runtime["cuda"]
        runtime.update(device="Ascend910B1", torch_npu="test", vllm_ascend="test")
        baseline["tasks"]["video"]["constrained"]["sid_recall@32"] *= 0.5
        reference = tmp_path / "beam_search_recall_accuracy_full_npu.json"
        assert gate.BASELINES["npu"].name == reference.name
        write_json(reference, baseline)
        monkeypatch.setitem(gate.BASELINES, "npu", reference)
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    name = "Ascend910B1" if device == "npu" else "NVIDIA L4"
    calls: list[tuple[str, str]] = []

    def measure(command: list[str], env: dict[str, str], log: Path) -> None:
        assert command[command.index("--device") + 1] == env["VLLM_GR_TARGET_DEVICE"] == device
        if device == "npu":
            assert "VLLM_USE_V2_MODEL_RUNNER" not in env
            assert env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
        kind, mode, part = command[-3:]
        calls.append((kind, mode))
        result: dict[str, Any] = {
            "runtime": dict(baseline["runtime"], device=name),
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
        gate.run_full_recall(tmp_path, device=device)
    else:
        with pytest.raises(AssertionError, match="Relative error exceeds 3%") as exc:
            gate.run_full_recall(tmp_path, device=device)
        assert str(exc.value).count("relative error=") == 20
    assert len(calls) == len(set(calls)) == 4
    result = read_json(output / gate.BASELINES[device].name)
    assert result.keys() == baseline.keys()
    assert result["runtime"]["device"] == name
    assert result["settings"]["beam_width"] == result["settings"]["candidate_width"] == 128
    assert result["tasks"]["product"]["item_type"] == "IID"
    assert sum(row["sample_count"] for row in result["tasks"].values()) == 130259
    assert read_json(gate.BASELINES[device]) == baseline


def test_single_failure_and_incomplete_split(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    result = read_json(gate.BASELINES["cuda"])
    result["settings"] = worker.SETTINGS
    video = result["tasks"]["video"]
    video["unconstrained"]["item_recall@32"] *= 0.96
    write_json(path, result)
    with pytest.raises(AssertionError, match=r"tasks\.video\.unconstrained\.item_recall@32"):
        gate._check_result(path, "cuda")
    video["sample_count"] -= 1
    write_json(path, result)
    with pytest.raises(AssertionError, match="incomplete split"):
        gate._check_result(path, "cuda")
    del result["tasks"]["ad"]
    write_json(path, result)
    with pytest.raises(AssertionError):
        gate._check_result(path, "cuda")


def test_npu_requires_its_own_reference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("V1_FULL_RECALL_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setitem(gate.BASELINES, "npu", tmp_path / "missing.json")
    with pytest.raises(pytest.fail.Exception, match="Missing npu full Recall baseline"):
        gate.run_full_recall(tmp_path, device="npu")
