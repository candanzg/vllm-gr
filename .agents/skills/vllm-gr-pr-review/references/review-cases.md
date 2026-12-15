# Worked vLLM-GR review cases

These cases illustrate a few regression risks. Follow other paths the diff
affects, too. For example, if configuration serialization changes, check
whether a [worker can recover the same settings](../../../../tests/engine/test_gr_config_transport.py)
after the driver removes the original file.

Each case starts with a hypothetical edit. Before reporting a finding,
locate the corresponding line in the actual diff and verify that the
reviewed runner reaches it.

When a new feature or recurring regression exposes a distinct risk, add a
case here and link it from the relevant section of the [review skill](../SKILL.md).
Trace a concrete input through the implementation and show which assertion
would catch the failure. Link to the code and the regression test.

## Beam candidate scores

Suppose selection ranks children by step logprob alone. In the
[CPU reference](../../../../vllm_gr/v1/beam/cpu_reference.py), follow
`_enumerate_candidates` through `_score_order` and `_next_item_state`.
Take two active beams, width two and no stop tokens.

| Parent | Prior | Child tokens | Step logprobs | Cumulative scores |
| --- | --- | --- | --- | --- |
| 10 | 0.0 | 20, 21 | -1.0, -0.2 | -1.0, -0.2 |
| 11 | -0.1 | 22, 23 | 0.0, -0.3 | -0.1, -0.4 |

Tokens 22 and 21 win. Stable grouping by parent stores paths `(10, 21)`
and `(11, 22)` with scores `[-0.2, -0.1]`. That order is valid. A check
of token IDs alone would even pass if the second score were stored as zero.

To expose a ranking error, repeat
[`test_next_selection_scores_then_groups_stably_by_parent`](../../../../tests/v1/beam/test_beam_cpu_reference.py)
with only the second prior changed to `-1.1`. Both survivors must now come
from parent 10. Ranking by step score keeps 22 and discards 20, changing
the paths available to the next Decode step.

## Multi-request KV offsets

Suppose an intermediate NPU step localizes only the parent indices. In
[`advance_beams_xllm`](../../../../vllm_gr/v1/worker/npu/v2/beam_state.py),
inspect both inputs to `suffix.reorder_xllm` after `beam_search_group`.
For two requests at synthetic width four, the second row starts at four.

| Second request | Operator output | Request-local input |
| --- | --- | --- |
| Parents | `[4, 6, 6, 7]` | `[0, 2, 2, 3]` |
| Cumulative child counts | `[5, 5, 7, 8]` | `[1, 1, 3, 4]` |

Leaving the prefix global describes eight children in a four-row slot.
The reorder can copy the wrong KV history into the next step. A single
request hides the error because its offset is zero.

Check both arrays and the writes. The
[two-slot host test](../../../../tests/v1/beam/test_beam_decision.py)
starts the second slot with keys `[20, 21, 22, 23]` and values
`[40, 41, 42, 43]`. Expect `[20, 22, 22, 23]` and `[40, 42, 42, 43]`.
That test exercises `_finalize_decision`. For V2, run
[`test_v2_xllm_decision_updates_beams_and_packed_kv`](../../../../tests/kernels/test_select_unshared_kv_npu.py)
on Ascend with its two requests at width 64. Check the consumer before
flagging offset arithmetic. The separate `reorder_to` path adds an offset
because it gathers from flattened storage. Compare the writes with the
[per-request scalar reference](../../../../tests/v1/beam/test_per_parent_widths_npu.py).

## Scheduler cleanup

Suppose the [scheduler](../../../../vllm_gr/v1/core/sched/beam_async_scheduler.py)
releases the owner as soon as a stage reports completion. Queue B while A
has two dispatches in flight. The first receipt says `finished=True` and
`resources_released=False`. A must stay in `DRAINING`. Admitting B here
would let it reuse state still needed by A's lookahead dispatch.

Trace `update_gr_from_output` and `_drain_resources` through both outcomes
in the [scheduler tests](../../../../tests/v1/engine/test_async_scheduling_scheduler.py).

- If the last receipt confirms release, check that A emits its terminal
  result once, closes and lets B run without an extra retirement.
- If worker resources remain after draining, check the zero-token retirement.
  Match session ID, owner generation and retirement ID. A wrong generation
  must leave A in control. After valid release and admission of B, a duplicate
  receipt for A must leave B in control.

## CUDA and Ascend replay

Suppose a OneRec Recall gate accepts any positive lifetime replay count.
Warmup can then hide a measured fallback even when predictions match.
Compare before and after counters for each worker in the measured window.

- On **CUDA V2**, for two full B=4 batches, trace
  [`graph_delta`](../../../../benchmarks/beam_search/measure_onerec_recall.py).
  With the shape captured, expect `prefill_graph_full_dispatches` to increase
  from 3 to 5 while the piecewise and none counters stay flat. The
  [CUDA gate test](../../../../tests/benchmarks/beam_search/test_v1_gate_validation.py)
  must reject an increment in either fallback mode or a worker missing both replays.
- On **Ascend V2**, for one B=4, width 128 call with three SID steps, trace
  [`verify_graph_execution`](../../../../benchmarks/beam_search/runtime_checks_npu.py).
  With `(4, 128)` captured, expect two Decode replays. The
  [Ascend gate test](../../../../tests/benchmarks/beam_search/test_recall_npu.py)
  accepts `full_dispatches` going from 10 to 12 with `fallbacks` steady at 3.
  It rejects a final count of 11 or an increase to 4 fallbacks.

These tests use synthetic counters. If the gate still rejects both failures
and device counters are missing, report the unverified replay claim as a
validation gap. The review can still have zero findings.

## Upstream patch compatibility

Suppose [`load_gr_model`](../../../../vllm_gr/v1/worker/runner.py) moves
`fence_attention_selection_cache` out of `finally` onto the success path.
Check `GR-PATCH-000` in the [inventory](../../../../docs/design/patch_inventory.yaml)
and the [worker platform installation](../../../../vllm_gr/platforms/__init__.py).
At the supported vLLM revision, a native custom backend and Beam can share
the same `CUSTOM` selector key when attention geometry, head count and cache
dtype match. The key lacks engine identity.

Fail GR loading after it resolves an attention layer. A later native engine
in the same process could reuse the cached Beam backend. Check the pinned
[`_cached_get_attn_backend` signature](../../../../tests/contract/test_upstream_patch_contracts.py),
then exercise the [platform tests](../../../../tests/platforms/test_platform_attention_seam.py)
in both engine orders and after a failed GR load. Assert that the native
engine resolves its own backend even on the failure path. A signature check
alone cannot catch stale selections.
