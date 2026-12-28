# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise the weekly full-split gate without downloading weights or using CUDA."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest

from benchmarks.beam_search.recall_diagnostics import (
    prompt_workload_digest,
    token_digest,
)
from tests.e2e import beam_search_recall_full as worker
from tests.e2e import beam_search_recall_full_gate as gate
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
        encode=lambda *a, **kw: [1],
        decode=lambda tokens, **kw: text(tokens[3]),
        convert_tokens_to_ids=lambda token: {"<|sid_begin|>": 7, "<|sid_end|>": 8}[token],
    )
    beams = [
        SimpleNamespace(token_ids=(7, 0, 0, i, 8), cumulative_logprob=-i) for i in range(1, 129)
    ]
    output = SimpleNamespace(prompt_token_ids=(1,), sequences=beams)
    engine = SimpleNamespace(beam_search=lambda batch, *a, **kw: [output] * len(batch))
    rows = [
        {"prompt": "p", "ground_truth": text(32), "metadata": {"answer_pid": [42]}},
        {"prompt": "q", "ground_truth": text(33), "metadata": {"answer_pid": "[43]"}},
    ]
    params = SimpleNamespace(max_tokens=5, begin_token="<|sid_begin|>", end_token="<|sid_end|>")
    args = (engine, params, tokenizer, rows, {32: 42, 33: 43}, "PID", False)
    measurement = worker._measure_task(*args)
    assert measurement == {
        "metrics": {"sid_recall@32": 0.5, "item_recall@32": 0.5},
        "prompt_workload_digest": prompt_workload_digest(
            (token_digest([1]), token_digest([1])), 7, 8
        ),
    }
    beams.pop()
    with pytest.raises(ValueError, match="128 finite"):
        worker._measure_task(*args)


@pytest.mark.parametrize("device", ["cuda"])  # type: ignore[misc]
def test_drop_limit_and_saved_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: Literal["cuda"]
) -> None:
    output = tmp_path / "out"
    monkeypatch.setenv("V1_FULL_RECALL_OUTPUT_DIR", str(output))
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    monkeypatch.setenv("V1_RECALL_GPU_MEMORY_UTILIZATION", "0.7")
    monkeypatch.setattr(gate, "_snapshots", lambda ref: (tmp_path, tmp_path))
    baseline = read_json(gate.BASELINE)
    name = "NVIDIA L4"
    memory = 0.7
    runtime = dict(baseline["runtime"], device=name, gpu_memory_utilization=memory)
    calls: list[tuple[str, str]] = []

    def measure(command: list[str], env: dict[str, str], log: Path) -> None:
        assert command[command.index("--device") + 1] == env["VLLM_GR_TARGET_DEVICE"] == device
        kind, mode, part = command[-3:]
        assert "VLLM_USE_V2_MODEL_RUNNER" not in env
        assert env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
        assert env["V1_RECALL_GPU_MEMORY_UTILIZATION"] == "0.7"
        calls.append((kind, mode))
        result: dict[str, Any] = {
            "constraint_mode": "table" if mode == "constrained" else "none",
            "item_mapping_digest": baseline["item_mapping_digests"][kind],
            "settings": dict(worker.SETTINGS),
            "runtime": dict(runtime),
            "tasks": {},
        }
        if mode == "constrained":
            digests = baseline["constraint_table_digests"][kind]
            result["digests"] = {
                "artifact": digests["artifact"],
                "tokenizer": digests["tokenizer"],
                "workload": baseline["constraint_workload_digests"][kind],
            }
        for task in worker.GROUPS[kind]:
            row = baseline["tasks"][task]
            metrics = {key: value + 0.01 for key, value in row[mode].items()}
            result["tasks"][task] = {
                "sample_count": row["sample_count"],
                "prompt_workload_digest": row["prompt_workload_digest"],
                "metrics": metrics,
            }
        write_json(tmp_path / part, result)

    monkeypatch.setattr(gate, "_run_logged", measure)
    gate.run_full_recall(tmp_path, device=device)
    assert len(calls) == len(set(calls)) == 4
    result = read_json(output / gate.BASELINE.name)
    assert result.keys() == baseline.keys()
    assert result["runtime"]["device"] == name
    assert result["runtime"]["gpu_memory_utilization"] == memory
    assert result["settings"]["beam_width"] == result["settings"]["candidate_width"] == 128
    assert result["tasks"]["product"]["item_type"] == "IID"
    assert sum(row["sample_count"] for row in result["tasks"].values()) == 130259
    assert result["constraint_workload_digests"] == baseline["constraint_workload_digests"]
    assert result["item_mapping_digests"] == baseline["item_mapping_digests"]
    assert read_json(gate.BASELINE) == baseline


def test_every_score_uses_absolute_drop(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    baseline = read_json(gate.BASELINE)
    for task, row in baseline["tasks"].items():
        for mode in worker.MODES:
            for metric in worker.METRICS:
                key = f"tasks.{task}.{mode}.{metric}"
                score = row[mode][metric]

                result = read_json(gate.BASELINE)
                result["settings"] = worker.SETTINGS
                result["tasks"][task][mode][metric] = score + 0.01
                write_json(path, result)
                gate._check_result(path, "cuda")

                lower = score - 0.099
                if lower >= 0:
                    result["tasks"][task][mode][metric] = lower
                    write_json(path, result)
                    gate._check_result(path, "cuda")
                else:
                    result["tasks"][task][mode][metric] = 0
                    write_json(path, result)
                    gate._check_result(path, "cuda")

                dropped = score - gate.MAX_RECALL_DROP
                result["tasks"][task][mode][metric] = dropped
                write_json(path, result)
                pattern = key.replace(".", r"\.")
                if dropped < 0:
                    with pytest.raises(AssertionError, match=f"{pattern}: invalid Recall"):
                        gate._check_result(path, "cuda")
                else:
                    with pytest.raises(AssertionError, match=pattern):
                        gate._check_result(path, "cuda")


def test_single_failure_and_incomplete_split(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    result = read_json(gate.BASELINE)
    result["settings"] = worker.SETTINGS
    interactive = result["tasks"]["interactive"]
    interactive["constrained"]["item_recall@32"] -= gate.MAX_RECALL_DROP
    write_json(path, result)
    with pytest.raises(AssertionError, match=r"tasks\.interactive\.constrained\.item_recall@32"):
        gate._check_result(path, "cuda")
    video = result["tasks"]["video"]
    video["sample_count"] -= 1
    write_json(path, result)
    with pytest.raises(AssertionError, match="incomplete split"):
        gate._check_result(path, "cuda")
    del result["tasks"]["ad"]
    write_json(path, result)
    with pytest.raises(AssertionError):
        gate._check_result(path, "cuda")


def test_swapped_prompts_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    result = read_json(gate.BASELINE)
    result["settings"] = worker.SETTINGS
    video, ad = result["tasks"]["video"], result["tasks"]["ad"]
    video["prompt_workload_digest"], ad["prompt_workload_digest"] = (
        ad["prompt_workload_digest"],
        video["prompt_workload_digest"],
    )
    write_json(path, result)
    with pytest.raises(AssertionError, match=r"tasks\.video\.prompt_workload_digest"):
        gate._check_result(path, "cuda")


@pytest.mark.parametrize(  # type: ignore[misc]
    "change",
    [
        {"beam_width": 32},
        {"candidate_width": 64},
        {"candidate_width": None},
        {"length_penalty": 0.0},
        {"max_model_len": 8192},
        {"max_num_batched_tokens": 40960},
    ],
)
def test_mismatched_settings_are_rejected(tmp_path: Path, change: dict[str, Any]) -> None:
    path = tmp_path / "result.json"
    result = read_json(gate.BASELINE)
    result["settings"] = {**worker.SETTINGS, **change}
    if change.get("candidate_width") is None and "candidate_width" in change:
        del result["settings"]["candidate_width"]
    write_json(path, result)
    with pytest.raises(AssertionError):
        gate._check_result(path, "cuda")


def test_constraint_payload_digest_and_raw_diagnostics(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    result = read_json(gate.BASELINE)
    result["settings"] = worker.SETTINGS
    # Whole-file artifact digests embed tokenizer metadata and may differ
    # across environments without changing the constraint payload.
    result["constraint_table_digests"]["PID"] = {
        "artifact": "sha256:" + "0" * 64,
        "tokenizer": "sha256:" + "1" * 64,
    }
    write_json(path, result)
    gate._check_result(path, "cuda")
    result["constraint_workload_digests"]["PID"] = "sha256:" + "2" * 64
    write_json(path, result)
    with pytest.raises(AssertionError, match="constraint_workload_digests"):
        gate._check_result(path, "cuda")


def _sample_inputs() -> tuple[Any, ...]:
    def pieces(tokens: list[int]) -> list[str]:
        if len(tokens) < 4:
            return ["invalid"] * len(tokens)
        result = ["<|sid_begin|>", "<s_a_0>", "<s_b_0>", f"<s_c_{tokens[3]}>"]
        if len(tokens) == 5:
            result.append("<|sid_end|>" if tokens[4] == 8 else "<other>")
        return result

    tokenizer = SimpleNamespace(
        encode=lambda text, **kw: [int(text)],
        decode=lambda tokens, **kw: "".join(pieces(tokens)),
        convert_ids_to_tokens=pieces,
        convert_tokens_to_ids=lambda token: {"<|sid_begin|>": 7, "<|sid_end|>": 8}[token],
    )
    beams = [
        SimpleNamespace(token_ids=(7, 0, 0, i, 8), cumulative_logprob=-i)
        for i in range(1, worker.WIDTH + 1)
    ]

    def search(batch: list[dict[str, Any]], *args: Any, **kwargs: Any) -> list[Any]:
        return [
            SimpleNamespace(prompt_token_ids=tuple(row["prompt_token_ids"]), sequences=beams)
            for row in batch
        ]

    params = SimpleNamespace(max_tokens=5, begin_token="<|sid_begin|>", end_token="<|sid_end|>")
    rows = [
        {
            "prompt": prompt,
            "ground_truth": "".join(pieces([7, 0, 0, 32, 8])),
            "metadata": {"answer_pid": [32]},
        }
        for prompt in ("1", "2")
    ]
    mapping = {i: i for i in range(1, worker.WIDTH + 1)}
    return SimpleNamespace(beam_search=search), params, tokenizer, rows, mapping, beams


@pytest.mark.parametrize("constrained", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "kind,required,other",
    [("IID", "answer_iid", "answer_pid"), ("PID", "answer_pid", "answer_iid")],
)
def test_item_recall_uses_catalog_answer(
    kind: str, required: str, other: str, constrained: bool
) -> None:
    engine, params, tokenizer, rows, mapping, _ = _sample_inputs()
    args = (engine, params, tokenizer, rows, mapping, kind, constrained)
    for row in rows:
        row["metadata"] = {required: "[32]", other: [33]}
    assert worker._measure_task(*args)["metrics"]["item_recall@32"] == 1.0
    del rows[0]["metadata"][required]
    with pytest.raises(KeyError, match=required):
        worker._measure_task(*args)


def test_constrained_tail_and_ranking() -> None:
    engine, params, tokenizer, rows, mapping, beams = _sample_inputs()
    args = (engine, params, tokenizer, rows, mapping, "PID")
    assert worker._measure_task(*args, constrained=True)["metrics"] == dict.fromkeys(
        worker.METRICS, 1.0
    )
    beams[-1].token_ids = (7,)
    with pytest.raises(RuntimeError, match="expected five SID tokens"):
        worker._measure_task(*args, constrained=True)
    beams[-1].token_ids = (7, 0, 0, 129, 8)
    with pytest.raises(ValueError, match="outside catalog"):
        worker._measure_task(*args, constrained=True)
    beams[32].cumulative_logprob = 0.0
    with pytest.raises(ValueError, match="non-increasing"):
        worker._measure_task(*args, constrained=False)


@pytest.mark.parametrize(  # type: ignore[misc]
    "candidate",
    [(7, 0, 0, 129, 8), (7, 0, 0, 32), (7, 0, 0, 32, 9)],
    ids=["outside-catalog", "missing-end", "wrong-end"],
)
def test_unconstrained_invalid_candidates_keep_rank(candidate: tuple[int, ...]) -> None:
    engine, params, tokenizer, rows, mapping, beams = _sample_inputs()
    args = (engine, params, tokenizer, rows, mapping, "PID")
    beams[0].token_ids = (7,)
    beams[31].token_ids = candidate
    beams[32].token_ids = (7, 0, 0, 32, 8)
    assert worker._measure_task(*args, constrained=False)["metrics"] == dict.fromkeys(
        worker.METRICS, 0.0
    )


def test_ordered_prompt_digest_from_encoded_rows() -> None:
    engine, params, tokenizer, rows, mapping, _ = _sample_inputs()
    first = worker._measure_task(engine, params, tokenizer, rows, mapping, "PID", True)
    second = worker._measure_task(engine, params, tokenizer, rows[::-1], mapping, "PID", True)
    assert first["metrics"] == second["metrics"]
    assert first["prompt_workload_digest"] != second["prompt_workload_digest"]


def test_output_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("V1_FULL_RECALL_OUTPUT_DIR", raising=False)
    with pytest.raises(pytest.skip.Exception, match="Set V1_FULL_RECALL_OUTPUT_DIR"):
        gate.run_full_recall(tmp_path, device="cuda")
    monkeypatch.setenv("V1_FULL_RECALL_OUTPUT_DIR", str(tmp_path))
    path = tmp_path / gate.BASELINE.name
    path.write_text("untouched")
    with pytest.raises(pytest.fail.Exception, match="Refusing to overwrite"):
        gate.run_full_recall(tmp_path, device="cuda")
    assert path.read_text() == "untouched"


@pytest.mark.parametrize(  # type: ignore[misc]
    "logs", [("pid-constrained.log", "iid-constrained.log"), ("iid-unconstrained.log",)]
)
def test_retry_preserves_worker_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, logs: tuple[str, ...]
) -> None:
    monkeypatch.setenv("V1_FULL_RECALL_OUTPUT_DIR", str(tmp_path))
    for name in logs:
        (tmp_path / name).write_text(name, encoding="utf-8")
    monkeypatch.setattr(gate, "_measure", lambda *args: pytest.fail("unexpected measurement"))
    with pytest.raises(pytest.fail.Exception, match="Refusing to overwrite"):
        gate.run_full_recall(tmp_path, device="cuda")
    assert {p.name: p.read_text(encoding="utf-8") for p in tmp_path.iterdir()} == {
        name: name for name in logs
    }


def test_entrypoint_is_checked(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    result = read_json(gate.BASELINE)
    result["runtime"]["entrypoint"] = "other"
    write_json(path, result)
    with pytest.raises(AssertionError, match="entrypoint"):
        gate._check_result(path, "cuda")


def test_memory_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("V1_RECALL_GPU_MEMORY_UTILIZATION", raising=False)
    assert worker._memory_utilization() == 0.9
    monkeypatch.setenv("V1_RECALL_GPU_MEMORY_UTILIZATION", "0.7")
    assert worker._memory_utilization() == 0.7
    for invalid in ("0", "1", "nan", "inf", "invalid"):
        monkeypatch.setenv("V1_RECALL_GPU_MEMORY_UTILIZATION", invalid)
        with pytest.raises(ValueError):
            worker._memory_utilization()


def test_progress_crosses_boundary(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    engine, params, tokenizer, rows, mapping, _ = _sample_inputs()
    # A single longer first prompt forces a batch of two before the four-row batches.
    monkeypatch.setattr(worker, "TOKEN_BUDGET", 8)
    tokenizer.encode = lambda text, **kw: [1, 2] if text == "long" else [int(text)]
    prompts = rows * 2050
    prompts[0] = dict(prompts[0], prompt="long")
    worker._measure_task(engine, params, tokenizer, prompts, mapping, "PID", False)
    assert "Scored 4098/4100 prompts" in capsys.readouterr().out


def test_missing_shared_baseline_fails_before_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("V1_FULL_RECALL_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(gate, "BASELINE", tmp_path / "missing.json")
    with pytest.raises(pytest.fail.Exception, match="Missing full Recall baseline"):
        gate.run_full_recall(tmp_path, device="cuda")


@pytest.mark.parametrize("device", ["cuda"])  # type: ignore[misc]
@pytest.mark.parametrize("mode", worker.MODES)  # type: ignore[misc]
def test_worker_startup_settings(tmp_path: Path, device: Literal["cuda"], mode: str) -> None:
    from vllm_gr.config.parser import resolve_startup_config

    path = tmp_path / "table.safetensors"
    digests = None
    if mode == "constrained":
        digests = {"artifact": "sha256:" + "a" * 64, "tokenizer": "sha256:" + "b" * 64}
    config, _, _ = resolve_startup_config({}, worker._gr_settings(device, path, digests))
    assert config.deployment.beam_width == (worker.WIDTH,) * 3
    assert config.deployment.candidate_width == (worker.WIDTH,) * 3
    constraint = config.constraint_config
    if digests is None:
        assert constraint.mode.value == "none" and constraint.table is None
    else:
        assert constraint.mode.value == "table"
        assert constraint.table is not None and constraint.table.enabled
        assert constraint.table.backend.value == "cuda"
        assert constraint.table.artifact_digest == digests["artifact"]


def test_resolved_catalog_matches_requested_group(tmp_path: Path) -> None:
    from vllm_gr.config import ConstraintConfig, ConstraintMode, ConstraintTableSpec

    digest = "sha256:" + "a" * 64
    table = ConstraintTableSpec(
        enabled=True,
        path=str(tmp_path / "catalog"),
        artifact_digest=digest,
        tokenizer_digest=digest,
    )
    constrained = ConstraintConfig(ConstraintMode.TABLE, table)
    assert worker._check_catalog(constrained, "constrained", digest) == "table"
    assert worker._check_catalog(ConstraintConfig(), "unconstrained", None) == "none"
    with pytest.raises(ValueError, match="Expected constraint mode none"):
        worker._check_catalog(constrained, "unconstrained", None)
    with pytest.raises(ValueError, match="Expected constraint mode table"):
        worker._check_catalog(ConstraintConfig(), "constrained", digest)
    with pytest.raises(ValueError, match="compiled artifact"):
        worker._check_catalog(constrained, "constrained", "sha256:" + "b" * 64)
    with pytest.raises(ValueError, match="enabled table"):
        worker._check_catalog(ConstraintConfig(ConstraintMode.TABLE), "constrained", digest)
    with pytest.raises(ValueError, match="active table"):
        worker._check_catalog(ConstraintConfig(ConstraintMode.NONE, table), "unconstrained", None)


@pytest.mark.parametrize("both_modes", [False, True])  # type: ignore[misc]
def test_selected_item_change_fails_within_score_tolerance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, both_modes: bool
) -> None:
    reference = read_json(gate.BASELINE)
    entries = [
        {"iid": 32, "count_after_downsample": 2},
        {"iid": 232, "count_after_downsample": 1},
    ]
    original = worker._item_mapping_digest({7: worker._choose_item(entries), 3: 10})
    assert original == worker._item_mapping_digest({3: 10, 7: 32})
    entries[1]["count_after_downsample"] = 3
    changed = worker._item_mapping_digest({7: worker._choose_item(entries), 3: 10})
    assert changed != original
    monkeypatch.setattr(gate, "_snapshots", lambda ref: (tmp_path, tmp_path))
    reference["item_mapping_digests"]["IID"] = original
    path = tmp_path / "baseline.json"
    write_json(path, reference)
    monkeypatch.setattr(gate, "BASELINE", path)
    monkeypatch.setenv("V1_FULL_RECALL_OUTPUT_DIR", str(tmp_path / "out"))

    def measure(command: list[str], env: dict[str, str], log: Path) -> None:
        kind, mode, part = command[-3:]
        modified = kind == "IID" and (both_modes or mode == "unconstrained")
        digest = reference["item_mapping_digests"][kind]
        tasks = {}
        for task in worker.GROUPS[kind]:
            row = reference["tasks"][task]
            metrics = row[mode].copy()
            if modified:
                metrics["item_recall@32"] *= 0.98
            tasks[task] = dict(row, metrics=metrics)
        write_json(
            Path(part),
            {
                "constraint_mode": "table" if mode == "constrained" else "none",
                "item_mapping_digest": changed if modified else digest,
                "settings": worker.SETTINGS,
                "runtime": reference["runtime"],
                "digests": {
                    **reference["constraint_table_digests"][kind],
                    "workload": reference["constraint_workload_digests"][kind],
                },
                "tasks": tasks,
            },
        )

    monkeypatch.setattr(gate, "_run_logged", measure)
    reason = "item_mapping_digests" if both_modes else "modes differ in item mapping"
    with pytest.raises(AssertionError, match=reason):
        gate.run_full_recall(tmp_path, device="cuda")


def test_unconstrained_iid_rejects_constrained_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference = read_json(gate.BASELINE)
    product = reference["tasks"]["product"]
    monkeypatch.setattr(gate, "GROUPS", {"IID": ("product",)})
    monkeypatch.setattr(gate, "_snapshots", lambda ref: (tmp_path, tmp_path))

    def measure(command: list[str], env: dict[str, str], log: Path) -> None:
        write_json(
            Path(command[-1]),
            {
                "constraint_mode": "table",
                "item_mapping_digest": reference["item_mapping_digests"]["IID"],
                "settings": worker.SETTINGS,
                "runtime": reference["runtime"],
                "digests": {
                    **reference["constraint_table_digests"]["IID"],
                    "workload": reference["constraint_workload_digests"]["IID"],
                },
                "tasks": {"product": dict(product, metrics=product["constrained"])},
            },
        )

    monkeypatch.setattr(gate, "_run_logged", measure)
    with pytest.raises(AssertionError, match="iid-unconstrained: wrong constraint mode"):
        gate._measure(reference, tmp_path, tmp_path, "cuda")
