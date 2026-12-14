# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Measure one exact Ascend Decode batch size in a fresh engine process."""

import argparse
import hashlib
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

from benchmarks.beam_search.compare_latency_ab import COUNTS
from benchmarks.beam_search.measure_latency import _measure_offline_batch, write_json
from tests.e2e.run_offline_benchmark_npu import (
    read_graph_execution,
    validate_runner_environment,
    verify_npu_workers,
)
from tests.helpers.paths import REPO_ROOT
from tests.helpers.result import read_json


def prompt_rows(tokenizer: Any, setup: dict[str, Any]) -> list[list[int]]:
    # Match the pinned CUDA driver's four-row prompt file even for B=1 and B=2.
    text = Path(setup["prompt"]).read_text(encoding="utf-8").strip()
    newline = tokenizer.encode("\n", add_special_tokens=False)
    if not text or len(newline) != 1:
        raise ValueError("Expected a fixed prompt and a single newline token")
    length = setup["input_tokens_including_sid_begin"] - 1
    rows = []
    for index in range(max(COUNTS)):
        ids = tokenizer.encode(f"{text}\nRequest {index}", add_special_tokens=False)[-length:]
        rows.append([int(newline[0])] * (length - len(ids)) + list(map(int, ids)))
    return rows


def engine_config(setup: dict[str, Any], count: int) -> dict[str, Any]:
    """Build one engine configuration without mutating the prepared setup."""
    table = setup["gr"]["constraint_table"]
    return dict(
        setup["gr"],
        constraint_table={**table, "backend": "platform"},
        beam_batch_sizes=[count],
        decode_graph_batch_size=count,
        decode_graph_widths=[setup["beam_width"]],
        prefill_graph_enabled=False,
    )


def measure_batch(setup: dict[str, Any], count: int, output: Path) -> None:
    validate_runner_environment()
    import torch
    import torch_npu
    from huggingface_hub import snapshot_download
    from torch_npu.utils import get_cann_version

    from vllm_gr.entrypoints import gr
    from vllm_gr.sampling_params import BeamSearchParams

    if not Path(gr.__file__).resolve().is_relative_to(REPO_ROOT / "vllm_gr"):
        raise RuntimeError(f"Unexpected GR runtime: {gr.__file__}")
    table = setup["gr"].get("constraint_table")
    if (
        not torch_npu.npu.is_available()
        or not isinstance(table, dict)
        or table.get("backend") != "npu"
    ):
        raise RuntimeError("Expected Ascend hardware and the NPU constraint backend")
    model = snapshot_download(repo_id=setup["model"], revision=setup["revision"])
    width = setup["beam_width"]
    steps = setup["generated_steps"]
    config = engine_config(setup, count)
    params = BeamSearchParams(
        beam_width=width,
        max_tokens=steps + 2,
        temperature=0.0,
        ignore_eos=True,
        include_stop_str_in_output=True,
        begin_token="<|sid_begin|>",
        end_token="<|sid_end|>",
    )
    with gr.GRLLM(
        model=model,
        trust_remote_code=True,
        gr=config,
        attention_config={"backend": "CUSTOM"},
        async_scheduling=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_model_len=setup["max_model_len"],
        max_num_batched_tokens=setup["max_model_len"],
        max_num_seqs=max(COUNTS),
        max_logprobs=width,
        gpu_memory_utilization=setup["gpu_memory_utilization"],
        enforce_eager=False,
        seed=0,
    ) as llm:
        from vllm_gr.platforms import get_vendor_platform

        platform_cls = type(get_vendor_platform())
        platform_identity = f"{platform_cls.__module__}.{platform_cls.__qualname__}"
        workers = verify_npu_workers(llm)
        tokenizer = llm.get_tokenizer()
        rows = prompt_rows(tokenizer, setup)
        prompt_file = output / "prompt_token_ids.json"
        write_json(
            prompt_file,
            {
                "input_tokens_including_sid_begin": setup["input_tokens_including_sid_begin"],
                "prompts": rows,
            },
        )
        prompts = [{"prompt_token_ids": tokens} for tokens in rows[:count]]

        def call() -> float:
            return float(
                _measure_offline_batch(llm, prompts, params, tokenizer, rows, count, width)
            )

        for _ in range(setup["warmup_runs"]):
            call()
        before = read_graph_execution(llm, required=True)
        samples = [call() for _ in range(setup["measured_runs"])]
        after = read_graph_execution(llm, required=True)
        report = {
            "batch_size": count,
            "samples_ms": samples,
            "prompt": "sha256:" + hashlib.sha256(prompt_file.read_bytes()).hexdigest(),
            "runtime": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "torch_npu": torch_npu.__version__,
                "cann": get_cann_version("CANN"),
                "vllm": version("vllm"),
                "vllm_gr": version("vllm-gr"),
                "platform": platform_identity,
                "device": torch_npu.npu.get_device_name(0),
                "runner": workers[0]["runner"],
                "runner_classes": [worker["runner"] for worker in workers],
                "worker_identities": workers,
            },
            "before": before,
            "after": after,
        }
        write_json(output / "measurement.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setup", type=Path)
    parser.add_argument("batch_size", type=int, choices=COUNTS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    measure_batch(read_json(args.setup), args.batch_size, args.output)
