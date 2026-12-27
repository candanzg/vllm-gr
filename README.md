# Qwen3-30B-A3B beam search on Ascend 950DT

These are measurements from vLLM-GR on one Ascend 950DT per model instance, using BF16 and tensor parallel size 1. The original implementation was [vllm-project/vllm-gr@78250c5652c6](https://github.com/vllm-project/vllm-gr/commit/78250c5652c671bc251331a75f2404e0947a3a52). The measurements predate [#1344](https://github.com/vllm-project/vllm-gr/pull/1344).

## Original measurements

- [64 scenarios](baseline-64.csv) give the request mean, p50, p99, minimum, maximum, cached length, graph counts and memory budget. [All 16,000 timed batches](baseline-batches.csv) give the original wall times as integer nanoseconds. The first measured batch in each scenario is numbered 1.
- Each combination of batch size (1 or 4), input length (1,024 / 4,096 / 8,192 / 10,240), beam width (128 or 256), search (unconstrained or table-constrained) and prefix reuse (miss or hit) has 10 warm-up batches and 400 timed requests. A batch of 4 has one wall time shared by the 4 requests. Repeat that time four times to reconstruct the 400 request observations. Do not divide it by 4.
- Calculate percentiles by linear interpolation at `(n - 1) * p` in the sorted samples. Every scenario replays one TND prefill and two full decode graphs per batch. The initial sweep is descriptive. Each row of an ABBA comparison uses its own contemporaneous A.
- [Original latency matrix](baseline.png) · [Execution path](execution.png) · [Paired comparison](effect.png)

## Inputs and timing

- The software stack was vLLM 0.36.0, PyTorch 2.14.0, torch_npu 2.14.0 and CANN 9.3.0.P036. The model was Qwen/Qwen3-30B-A3B. Model config SHA-256 was `2850ddb3bf7aecad20b611e2d44f3077fc8193f4827c93beddd4c02ad63c2297`. Weight index SHA-256 was `df0d481ec595c55a0ba58426d517390c6214a566ec4ff1c8fc4bbce9f57b3c24`.
- For a batch of size B and length L, the zero-based measured step i uses `numpy.random.default_rng([0x1253, L, 0, B * i]).integers(1000, 32000, size=(B, L), dtype=numpy.int32)`. Warm-up steps use the third seed value 1 and absolute step numbers 10 through 1. The original sweep runs a miss then a hit on the same inputs, with exactly L - 128 cached tokens per request for the hit. The ABBA comparisons use unique uncached inputs for all 500 measured steps. The same seeds are replayed across arms.
- Generate exactly three tokens with temperature 0, EOS ignored and beam and per-parent candidate widths fixed at W on all three steps. The synthetic table contains 16,384 valid triples of token IDs. For i from 0 to 255 and j, k from 0 to 7, use `(1000+i, 1256+(i+j)%256, 1512+(i+j+k)%256)`. This gives 256 first-step choices and eight valid children per parent thereafter.
- Run `GRLLM` with the Ascend backend, async scheduling enabled, chunked prefill disabled, prefix caching enabled, block size 128, and prefill and beam graphs enabled. The TND token buckets are 128 × B and B × L for each tested input length L. Full decode uses batch B and width W. The model length limit was 10,368. A 10,240-token batch-1 run used 1,107,296,256 KV bytes.
- Wall timing surrounds the offline `beam_search` call with `concurrency_limit=1` and compact outputs, through device synchronization. There is no client network, request queue or tokenization in this metric.

## Direct comparisons and diagnostics

[Source mapping](revisions.csv) records the measured revisions and the sign-off commits with identical Git trees. Step 0 is the original code. Steps 1 through 5 are cumulative. Steps 1 and 2 overlap when the second pattern matches. Step 5 uses the optional compiled 950DT projection. Without that library, the existing fused QKV path remains available.

| Experiment | A → B | Scope |
|---|---|---|
| S1 | 0 → 1 | Shared NeoX coefficients for remaining long-prompt rotary nodes |
| S2 | 1 → 2 | Match explicit Q and K head counts |
| S3 | 2 → 3 | Route only the requested row through the last MoE |
| S4 | 3 → 4 | Bind only the final attention suffix for validated full prompts |
| S5 | 4 → 5 | Optional native QKV projection, Q/K normalization and RoPE |
| Base-v4 | 0 → 4 | Independent four-step comparison |
| Base-v5 | 0 → 5 | Direct comparison used for the five-step headline result |
| Event-v4 | 0 → 4 | Separate phase instrumentation, four cases |
| Event-v5 | 4 → 5 | Separate phase instrumentation, unconstrained 128 and table 256 only |

- [ABBA summary](abba-summary.csv) and [56,000 unprofiled measured requests](abba-requests.csv) cover all seven comparisons. Each case uses 10,240 input tokens, batch 1 and a cache miss. Each of A1, B1, B2 and A2 starts a fresh engine, warms up 10 times and times 500 requests. Each case stays on one physical device across all four rounds. Cases can run concurrently on different devices. S4 used two separate two-case allocations. Average the two A rounds and the two B rounds. For each arm, compute p50 and p99 over the pooled 1,000 observations per case. Overall percentage reduction is 100 times the difference of the four equally weighted case means divided by the A mean. Percentages from different runs must not be added.
- [Device-event summary](phase-summary.csv) and [12,000 event-instrumented requests](phase-events.csv) measure prefill and the two decode steps. The end-to-end wall clock also includes work outside these intervals. Event-v5 did not reproduce a clear prefill improvement. These calls and separate stack traces are excluded from the uninstrumented ABBA.
- [Output checks](output-check-64.csv) compare the original and five-step source on three batches per shape, with the first three seeds of the original sweep. Sequence ordering and cumulative scores were checked. This is a synthetic output-equivalence check. It does not measure recommendation quality or latency gains across all 64 shapes.
- [SHA-256 checksums](SHA256SUMS) cover the published CSV and PNG files. The tables exclude warm-up rows, account names, storage paths, scheduling identifiers, prompt contents, generated tokens and raw traces.
