# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Measure the full OneRec splits in a fresh CUDA engine per catalog and mode."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterator
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from typing import Any

from benchmarks.beam_search.compare_latency_ab import artifact_workload_digest
from benchmarks.beam_search.recall_diagnostics import (
    prompt_workload_digest,
    token_digest,
)
from benchmarks.beam_search.sid_validation import validate_sid_tokens
from benchmarks.open_one_rec.tasks.recommendation import utils as sid
from benchmarks.open_one_rec.tasks.recommendation import utils_by_pid as item
from tests.helpers.result import write_json

GROUPS = {"PID": ("video", "ad", "label_cond", "interactive"), "IID": ("product",)}
MODES = ("constrained", "unconstrained")
METRICS = ("sid_recall@32", "item_recall@32")
WIDTH = 128
RECALL_K = 32
MAX_MODEL_LEN = 40960
TOKEN_BUDGET = 65536
SETTINGS: dict[str, Any] = {
    "beam_width": WIDTH,
    "candidate_width": WIDTH,
    "sid_steps": 3,
    "max_tokens": 5,
    "temperature": 0,
    "ignore_eos": True,
    "seed": 0,
    "batch_sizes": [4, 2, 1],
    "tensor_parallel_size": 1,
    "enable_prefix_caching": True,
    "async_scheduling": True,
    "enable_chunked_prefill": False,
    "enforce_eager": True,
    "beam_graph_enabled": False,
    "prefill_graph_enabled": False,
    "input_truncation": False,
    "sid_stage_vocab": False,
}


def _choose_item(entries: list[dict[str, int]]) -> int:
    # Preserve the calibration tie break even when the JSON lists a larger ID first.
    return min(
        (
            (-row["count_after_downsample"], int(row.get("pid", row.get("iid", 0))))
            for row in entries
        ),
        default=(0, 0),
    )[1]


def _compile_table(
    model: Path, tokenizer: Any, mapping: dict[int, int], path: Path
) -> tuple[dict[str, Any], dict[str, str]]:
    from transformers import AutoConfig

    from benchmarks.open_one_rec.tools.convert_catalog import _build_sid_tokens
    from vllm_gr.constraints.artifact import save_constraint_table_artifact
    from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
    from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest

    digest = compute_tokenizer_digest(tokenizer)
    compiler = ConstraintTableArtifactCompiler(
        tokenizer, int(AutoConfig.from_pretrained(model).vocab_size), tokenizer_digest=digest
    )
    table = compiler.compile_catalog([_build_sid_tokens(k)[1:4] for k in sorted(mapping)])
    artifact_digest = save_constraint_table_artifact(table, path)
    # The whole-file digest embeds runtime tokenizer metadata. Keep the raw
    # digests for diagnostics and compare the tokenizer-independent payload.
    workload_digest = artifact_workload_digest(
        path.parent,
        {"artifact_digest": artifact_digest, "tokenizer_digest": digest},
        artifact_path=path,
    )
    return (
        {
            "path": str(path),
            "format": "constraint_table_v1",
            "backend": "cuda",
            "max_top_k": WIDTH,
            "digests": {"artifact": artifact_digest, "tokenizer": digest},
        },
        {"artifact": artifact_digest, "tokenizer": digest, "workload": workload_digest},
    )


def _batches(prompts: list[list[int]]) -> Iterator[tuple[int, int]]:
    start = 0
    while start < len(prompts):
        for size in SETTINGS["batch_sizes"]:
            end = start + size
            # One extra SID begin token per prompt. Never discard a short tail.
            if end <= len(prompts) and sum(len(p) + 1 for p in prompts[start:end]) <= TOKEN_BUDGET:
                yield start, end
                start = end
                break
        else:
            raise ValueError(f"Prompt {start} exceeds the prefill budget")


def _measure_task(
    engine: Any,
    params: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    mapping: dict[int, int],
    constrained: bool,
) -> dict[str, Any]:
    @lru_cache(maxsize=131072)
    def decode(tokens: tuple[int, ...]) -> tuple[str, int]:
        if constrained:
            validate_sid_tokens(tokenizer, list(tokens), "Full Recall")
        text = tokenizer.decode(list(tokens), skip_special_tokens=False)
        codes = item.extract_sid_codes_from_text(text)
        key = item.encode_sid(*codes) if codes is not None else None
        if constrained and key not in mapping:
            raise ValueError(f"Constrained SID outside catalog: {text!r}")
        # Unconstrained decoding can produce malformed or out-of-catalog candidates.
        # They retain their rank and receive no item credit, as in the baseline.
        return sid.extract_id_from_generation(text), mapping.get(key, 0) if key is not None else 0

    prompts = [tokenizer.encode(row["prompt"], add_special_tokens=False) for row in rows]
    if not prompts or any(not p or len(p) + params.max_tokens > MAX_MODEL_LEN for p in prompts):
        raise ValueError("Empty split or invalid prompt length, refusing to truncate")
    sid_total = item_total = 0.0
    for start, end in _batches(prompts):
        batch = [{"prompt_token_ids": ids} for ids in prompts[start:end]]
        outputs = engine.beam_search(batch, params, output_mode="compact")
        for request, row, output in zip(batch, rows[start:end], outputs, strict=True):
            if output.prompt_token_ids != tuple(request["prompt_token_ids"]):
                raise ValueError("Beam result does not match the submitted prompt")
            beams = output.sequences
            if len(beams) != WIDTH or any(not math.isfinite(b.cumulative_logprob) for b in beams):
                raise ValueError(f"Expected {WIDTH} finite beam scores for each prompt")
            # Beam width is the search budget. Only the first 32 ranked outputs count.
            sids, items = zip(*(decode(tuple(b.token_ids)) for b in beams[:RECALL_K]), strict=True)
            truth = row["metadata"].get("answer_pid")
            if truth is None:
                truth = row["metadata"]["answer_iid"]
            if isinstance(truth, str):
                truth = json.loads(truth)
            sid_total += sid.compute_recall_at_k(
                list(sids), sid.extract_ids_from_answer(row["ground_truth"]), RECALL_K
            )
            item_total += item.compute_recall_at_k(
                list(items), item.extract_ids_from_answer(truth), RECALL_K
            )
        if end % 4096 == 0:
            print(f"Scored {end}/{len(rows)} prompts", flush=True)
    return {
        "metrics": {
            "sid_recall@32": sid_total / len(rows),
            "item_recall@32": item_total / len(rows),
        },
        "prompt_workload_digest": prompt_workload_digest(
            (token_digest(prompt) for prompt in prompts),
            tokenizer.convert_tokens_to_ids(params.begin_token),
            tokenizer.convert_tokens_to_ids(params.end_token),
        ),
    }


def measure_group(model: Path, data: Path, kind: str, mode: str, output: Path) -> None:
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer

    from benchmarks.open_one_rec.open_one_rec_loader import DataLoaderWrapper
    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    tokenizer = AutoTokenizer.from_pretrained(model)
    raw = item.load_pid_mapping(str(data / f"sid2{kind.lower()}.json"))
    mapping = {code: _choose_item(entries) for code, entries in raw.items()}
    del raw
    constrained = mode == "constrained"
    steps = SETTINGS["sid_steps"]
    gr: dict[str, Any] = {
        "worker_decision": True,
        "beam_width": [WIDTH] * steps,
        "candidate_width": [WIDTH] * steps,
        "max_decode_steps": steps,
        "beam_graph_enabled": SETTINGS["beam_graph_enabled"],
        "prefill_graph_enabled": SETTINGS["prefill_graph_enabled"],
        "sid_stage_vocab": SETTINGS["sid_stage_vocab"],
        "constraint_mode": "table" if constrained else "none",
    }
    result: dict[str, Any] = {"tasks": {}}
    if constrained:
        table, result["digests"] = _compile_table(
            model, tokenizer, mapping, output.with_suffix(".safetensors")
        )
        gr["constraint_table"] = table

    params = BeamSearchParams(
        beam_width=WIDTH,
        max_tokens=SETTINGS["max_tokens"],
        temperature=SETTINGS["temperature"],
        ignore_eos=SETTINGS["ignore_eos"],
        begin_token="<|sid_begin|>",
        end_token="<|sid_end|>",
        include_stop_str_in_output=True,
    )
    with GRLLM(
        model=str(model),
        dtype="bfloat16",
        gr=gr,
        attention_config={"backend": "CUSTOM"},
        tensor_parallel_size=SETTINGS["tensor_parallel_size"],
        seed=SETTINGS["seed"],
        async_scheduling=SETTINGS["async_scheduling"],
        enable_prefix_caching=SETTINGS["enable_prefix_caching"],
        enable_chunked_prefill=SETTINGS["enable_chunked_prefill"],
        enforce_eager=SETTINGS["enforce_eager"],
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=TOKEN_BUDGET,
        max_num_seqs=WIDTH,
        max_logprobs=2 * WIDTH,
        gpu_memory_utilization=0.9,
    ) as engine:
        result["runtime"] = {
            "device": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
            "torch": str(torch.__version__),
            "vllm": version("vllm"),
            "entrypoint": "GRLLM.beam_search",
            "dtype": "bfloat16",
        }
        loader = DataLoaderWrapper(tokenizer=tokenizer, data_dir=str(data))
        for task in GROUPS[kind]:
            count = pq.read_metadata(data / task / f"{task}_test.parquet").num_rows
            rows = loader.load_data(task, split="test", sample_ids=list(range(count)))
            if len(rows) != count:
                raise ValueError(f"{task}: loaded {len(rows)} of {count} test rows")
            print(f"Measuring {task} {mode} on all {count} prompts", flush=True)
            measurement = _measure_task(
                engine, params, tokenizer, list(rows.values()), mapping, constrained
            )
            result["tasks"][task] = {
                "sample_count": count,
                "prompt_workload_digest": measurement["prompt_workload_digest"],
                "metrics": measurement["metrics"],
            }
            del rows
    write_json(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("kind", choices=GROUPS)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    measure_group(args.model, args.data, args.kind, args.mode, args.output)
