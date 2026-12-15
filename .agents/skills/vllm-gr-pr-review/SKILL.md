---
name: vllm-gr-pr-review
description: Review or re-review a vllm-gr pull request, commit, branch diff, or local changes for concrete regressions. Trace affected GR contracts and evaluate the evidence for the reviewed revision.
---

# Review a vLLM-GR change

## Establish the review target

- For a PR, record its base and head SHAs. Read the complete merge-base-to-head
  diff, relevant discussion and checks for that revision. If either ref moves
  during collection, refresh the affected evidence. Read source, tests and
  design documents at the reviewed revision.
- For a local target, honor the requested scope. Compare a committed branch
  with `git diff <base>...<head>`. For uncommitted work, inspect staged and
  unstaged changes and the contents of relevant untracked files.
- On re-review, compare the previously reviewed head with the new head.
  Recheck earlier findings at their current call sites, inspect newly affected
  paths and account for base changes or rebases before carrying evidence forward.

## Follow the affected behavior

Read the [project instructions](../../../AGENTS.md). Use
[development navigation](../../../docs/contributing/development.md) to locate
the producer, its live consumers, the design contract and regression tests.
For a documentation-only change, verify the changed claims, links or commands
against their owners.

Choose checks based on the diff, the execution paths it affects and the
risks on each path. Review those paths even when none of the worked cases
apply.

### Upstream compatibility and runtime patches

Resolve the supported upstream versions from the reviewed
[compatibility declarations](../../../vllm_gr/platforms/compat.py). Compare the
patched symbol and its callers at that upstream revision. For runtime evidence,
confirm the imported package and provider. Trace plugin initialization into the
affected main, EngineCore or worker process. When a patch moves or disappears,
check the [ownership inventory](../../../docs/design/patch_inventory.yaml) for
activation, contracts, tests and removal conditions. For changes to backend
selection, trace the
[selector cache across engine lifetimes](references/review-cases.md#upstream-patch-compatibility),
including failed initialization.

### Beam scheduling, worker execution and results

Follow one discriminating request through the changed boundary using the
[Beam batch contract](../../../docs/design/feature/beam_batch_execution.md).

- For selection changes, compare
  [cumulative scores and surviving paths](references/review-cases.md#beam-candidate-scores)
  before judging row order.
- For KV reorder, track
  [the second request's offsets](references/review-cases.md#multi-request-kv-offsets)
  from operator output through the KV write.
- For asynchronous lifecycle changes, use the
  [scheduling contract](../../../docs/design/feature/async_scheduling.md) to check
  [when the next owner can reuse resources](references/review-cases.md#scheduler-cleanup).

### Validation and performance claims

Choose a test whose inputs reach the changed path and whose assertions would
fail for the suspected regression. Check its fixtures,
[level and platform](../../../docs/contributing/ci/test_levels.md), runner and
actual outcome. Output parity, graph replay, Recall and latency each require
different observations. For a replay claim, check
[per-worker counter deltas](references/review-cases.md#cuda-and-ascend-replay)
for the claimed mode and measured steps. For a performance or Recall comparison,
use the
[benchmark acceptance guide](../../../docs/contributing/ci/benchmark_acceptance.md)
to check revisions, workload identity, runtime and measurement conditions.
Identify the commit CI tested, including a synthetic merge when applicable.

## Report findings

Lead with actionable regressions introduced by the diff, ordered by severity.
For each finding, give a priority (P0-P3), a concise title and the changed
`path:line` at the reviewed head. Describe the trigger, expected and actual
behavior, and impact. Cite the code trace, test or observation that ties the
regression to the change. Give a verification step with a specific assertion
and distinguish proposed checks from results you observed.

If no regression is supported, report `No findings.` List material validation
gaps separately, including what remains unverified and how to check it.
For a re-review, also give the current disposition of prior findings.
Deliver the review in chat by default. Post to the PR only when the user
requests publication.
