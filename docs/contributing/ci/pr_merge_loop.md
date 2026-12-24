# Pull request checks

Use this guide to prepare a pull request and read its checks in GitHub.

## Pull request CI

For a targeted rerun, see [single-job comment builds](comment_jobs.md).

Run the relevant [local tests](local_runner.md) or
[documentation checks](../pre_commit_setup.md#documentation-checks) before
marking the PR ready for review. Include the commands, outcomes and any
checks you could not run in the PR description.

GitHub shows the checks that apply to the target branch and changed files.
The [pre-commit workflow](../../../.github/workflows/pre-commit.yaml)
runs static checks on non-draft PRs without requiring a `ready` label.
It also checks documentation: Markdown, YAML, spelling, allowed characters,
filenames, line endings and whitespace. It checks all tracked files, including
documentation in mixed code changes. These checks do not require an accelerator. The
[wheel contents](../../../.github/workflows/wheel-contents.yml) and
[wheel build](../../../.github/workflows/build_wheel.yml) workflows have
their own triggers. Maintainers apply any required labels and arrange
hardware runs that need shared infrastructure.

[Buildkite](../../../.buildkite/pipeline.yml) checks the diff for PRs targeting
`main` before building CUDA or NPU CI images or uploading the `ready`,
`merge-test`, `nightly-test`, and [`weekly-test`](benchmark_acceptance.md#weekly-full-split-recall)
pipelines. A PR skips those steps if every
changed path is under `docs/`, ends in `.md`, or is the root `mkdocs.yml`.
Changes to `docs/design/runtime_patch_inventory.md` or
`docs/design/patch_inventory.yaml` use the usual Buildkite flow because the
CUDA `ready` pipeline checks both files for consistency.
Files under `docs/cli/patches/` also require CI because the images use them.
Both paths of a rename must qualify. GitHub still runs the applicable
documentation and static checks.

After a PR merges into `main`, Buildkite can also skip the CUDA and NPU
image builds and merge tests. For a push webhook, the selector checks the
first-parent diff locally. Only if it contains documentation changes alone
does the selector query GitHub's public repository activity to confirm that
the diff covers the entire PR merge. Mixed changes, direct pushes, missing
or ambiguous activity, and lookup failures keep the usual CI steps.
Scheduled builds, nightly runs on `main`, and manual rebuilds still run.

The CUDA and NPU `ready` pipelines each run a single L2 OneRec offline/online
parity case on their respective devices. Both start separate engines with
separate compile caches and compare ordered beam tokens and scores for one
prompt. The CUDA case uses constrained Beam Search with ModelRunner V2 and the
default capture batch sizes. The NPU case uses the native `AscendModelRunner`
with graph replay. Broader OneRec coverage runs in L3 Merge.

See the [CPU L1 comparison](l1_parity.md) for the optional paired test on main.

### CUDA image canary

Set `VLLM_GR_CUDA_CI_LAYERED=1` at the Buildkite build level to try
[the layered CUDA recipe](../../../docker/Dockerfile.ci.candidate).
The image builder, L4 jobs and CPU parity job use `vllm-gr-<commit>-layered`
for the trial. Leave the flag unset for the original `vllm-gr-<commit>` image.
Both builds can use the same image repository, including on retries. NPU
builds ignore the flag.

On a fresh builder, check that both recipes install the same runtime and
provide the same FlashInfer kernels. With a warm cache, edit a GR source file
and check that the `cuda-deps` install stays cached while the wheel rebuilds.
A change to a CUDA requirement must invalidate the install. Compare selected
test IDs, skips, outcomes and benchmark evidence before promotion.

#### Shared BuildKit cache

The layered build starts without a remote cache. To try sharing one, provision
a separate registry repository and set `VLLM_GR_CUDA_CACHE_REPOSITORY` to its
untagged path at build level, for example `registry.example.org/gr/cuda-cache`.
Keep `VLLM_GR_CUDA_CI_LAYERED=1` for producers and consumers.

1. Enforce the boundary at the registry before enabling the trial. Give PR
   agents pull access to the cache and push access to the test image repository.
   Grant cache writes only to the protected `main` image job through a trusted
   agent identity. Keep that identity out of PR jobs, including forks. Verify
   that a PR identity cannot push a cache tag even with a modified build script.
2. On a push to `main`, the uploader resolves the CUDA base and serializes
   publishers with the same dependency key. The key covers the target platform,
   base digest, recipe (including Python and the wheel hash), ignore file,
   requirements and project metadata. The worker checks the key again. PRs,
   rebuilds and comment jobs can only import. Every build pushes its own
   commit-tagged image.
3. Check the `CUDA cache` JSON line in the image job. Compare the digest used
   for import with the publisher's export digest. Check `import_status`
   separately from `stages` because local hits can mask a failed registry
   import. For a cached step, `phases` spans the earliest start through the
   final completion, including download and extraction. Compare timestamps on
   a shared timeline because cache export and image push can overlap.
   Missing byte counters or export metadata appear as `null`. Use registry
   transfer logs when BuildKit omits byte counts.

If lookup fails the job builds from the checkout. A late cache blob read
failure triggers one cold retry. Cache export is best effort. To stop sharing,
unset `VLLM_GR_CUDA_CACHE_REPOSITORY`. Unset the layered flag to restore the
original CUDA build and cache namespace.

### Additional Ready tests for runtime changes

On a non-draft PR targeting `main` with the `ready` label, the
[Buildkite selector](../../../.buildkite/common/scripts/upload_pipeline.py)
uses the same PR diff as the documentation check to add L3 jobs. All
existing Ready tests still run.

| Changed code | Additional Ready coverage |
| --- | --- |
| Scheduler, engine, configuration, runtime initialization or shared Beam, worker, attention, operator or constraint code | Both jobs below |
| The public Beam API in `vllm_gr/entrypoints/llm.py`, requests and sessions under `vllm_gr/entrypoints/beam_search/`, or sampling parameters in `vllm_gr/sampling_params.py` | Both jobs below |
| CUDA worker, backend, operator, platform or Beam prefix calibration and policy | [OneRec scheduler](../../../.buildkite/test-cuda-merge.yml) on L4 |
| Ascend worker, backend, operator, platform or NPU build tools | [NPU E2E](../../../.buildkite/test-npu-merge.yml) on A2 |

For example, a change to `vllm_gr/v1/core/sched/scheduler_patch.py` selects
both jobs. A change under `vllm_gr/v1/worker/cuda/` selects only the extra
CUDA job. The selector considers both sides of a rename and combines
platforms across files. If Git cannot resolve the PR diff, Ready includes
both jobs. A path match alone cannot start device tests on an unlabeled PR.

When Merge runs, it supplies both L3 jobs. With `ready` and `nightly-test`
but no `merge-test`, [native NPU Nightly](../../../tools/ci/run_native_npu_tests.sh)
already covers the NPU Merge tests. Ready still adds the CUDA scheduler job
for CUDA or shared changes because CUDA Nightly omits it.

### Ready coverage experiment

Set `VLLM_GR_READY_SHADOW=1` to add an advisory Buildkite annotation for
webhook PR builds with only the `ready` label. The selector lists proposed
skips and their reasons. It always uploads the original steps, including
CPU L1 on the CUDA image and any additional L3 jobs. An annotation failure
does not block the upload.

Both sides of a rename and every other changed path must match the same
explicit `SHADOW_PATHS` allowlist. Unresolved diffs and unlisted paths
produce no proposed skips. Drafts, rebuilds, retries, combined labels and
nightly builds are outside the experiment. Compare the proposed job keys
with actual failures on the same revision before considering a routing change.

### Buildkite nightly tests

The [CUDA nightly](../../../.buildkite/test-cuda-nightly.yml) and
[NPU nightly](../../../.buildkite/test-npu-nightly.yml) pipelines run L4
device tests by directory, with separate jobs for full-model E2E tests.
CUDA tests that inspect the in-process engine run in a separate kernel job.
The E2E jobs upload JSON results from their pytest temporary directories.
The dedicated [NPU offline benchmark](../../../tests/e2e/test_npu_offline_benchmark.py)
job checks for a visible device before starting pytest. A missing runtime
or unavailable device fails the job. Local host runs can still skip the test.

Both pipelines run on `main` builds with `NIGHTLY=1`, or non-draft PRs
targeting `main` with the `nightly-test` label. Nightly uploads depend on
their corresponding CUDA or NPU CI image build. A Buildkite schedule must
set `NIGHTLY=1` to select these pipelines.

### CPU usage charts

CUDA and NPU test steps using `mirror_hardwares` sample CPU accounting in
their command container once per second. The pipeline uploader wraps the
original command with `.buildkite/common/scripts/monitor_cpu.py`; existing
artifact patterns and scoped Hugging Face credentials are preserved. Shell
commands use `BUILDKITE_SHELL`, or Buildkite's default `/bin/bash -e -c` when
unset, empty, or whitespace-only. The wrapper does not add `pipefail`; a custom
shell configuration may explicitly enable it. Command lists retain their order and fail-fast behavior.

Plotting dependencies are declared in `requirements/ci-cpu-monitor.txt` and
installed into the standalone `/opt/vllm-gr-cpu-monitor` virtual environment in
both CI images, using `/usr/bin/python3` to match the distro `python3-venv`
package. Its interpreter runs the collector in isolated mode (`-I`),
ignoring Python path overrides for monitoring, without activating that environment
or changing the test command's `PATH`. Plotting's NumPy dependency
therefore does not replace NumPy in the CUDA/NPU inference environment.

Each job writes `cpu-metrics/<BUILDKITE_JOB_ID>/cpu.csv`, `cpu.png`, and
`summary.json`. The chart shows total, user, and system CPU cores used, plus
CPU throttling time per sample. One core means one CPU-second consumed per
wall-clock second (equivalent to 100% of one logical CPU). The summary includes
time-weighted average over all intervals, plus peak and sample P95 over complete
one-second sampling intervals, using the nearest-rank P95 definition. The final
partial interval is marked separately
in the CSV and chart. Jobs shorter than one sampling interval report null peak
and P95 values rather than treating the partial interval as a full sample.
These are container totals, including test workers and the small monitoring
overhead, rather than node totals.

Every 60 seconds, a separate publishing thread uploads a uniquely named PNG
and refreshes a collapsed, job-specific build annotation. Open the build's
Annotations tab to view the latest chart while tests run. The final chart, CSV, and summary
are available in the job's Artifacts after completion. Uploaded snapshot copies
are removed locally, and the final artifact patterns select only these three
files. Temporary snapshot copies are also removed after failed uploads;
remote snapshots remain available at the one-minute cadence. Upload or annotation
failures include captured diagnostics in the logs and do not change the test
result. Sampling continues independently while a snapshot is rendered or uploaded. If the publishing thread
does not stop within the shutdown wait, final rendering is skipped to avoid
concurrent writes; the most recent uploaded snapshot remains available.

Numeric summary tests run without matplotlib. PNG regression tests use the
isolated monitor interpreter when present, otherwise the test interpreter if
matplotlib is installed (and skip only the PNG case when neither is available).
For a dedicated local test environment, install `requirements/ci-cpu-monitor.txt`
and the pytest development dependencies before running `tests/buildkite`.

The collector supports visible cgroup v1 and v2 CPU accounting without elevated
container privileges. Mount selection prefers namespace roots over subgroup
bind mounts and does not depend on mountinfo ordering. On hybrid hierarchies,
v2 is preferred over visible v1 accounting only when its `cgroup.controllers`
lists `cpu`; otherwise v1 accounting and throttling are used.
Missing accounting disables monitoring with a log message;
it does not produce a synthetic zero-usage chart. The current L4 CPU request of
10 cores is a scheduling request, not a CPU limit or a utilization denominator.

Collection covers command execution, not pod scheduling, image pulls, checkout,
or the separate Docker Buildx image builder. Normal failures and forwarded
termination signals retain the command exit status and attempt final rendering.
A forcibly killed pod or lost node may leave only the most recently uploaded
snapshot. Cluster-side monitoring is needed for complete pod lifecycle coverage.

### CUDA L4 job credentials

The CUDA L4 preset keeps the `l4-k8s` agent queue and schedules pods onto
`vllm.ai/ci-pool: l4-isolated` with service account `l4-job`, no Kubernetes
API token, and restricted container privileges. The command container receives
`hf-readonly-token/token` as `VLLM_CI_HF_TOKEN`. The uploader exports that
value as `HF_TOKEN` when the job starts, after Buildkite merges build-level
environment variables, so a stale scheduled token cannot replace the secret.
Cluster admission must permit this alias before those jobs can start. The
token only authorizes repositories granted to that account. It does not
automatically unlock gated models. vLLM-GR has no H100 preset and its L4 jobs
do not mount a shared host Hugging Face cache. NPU presets are unchanged.

### Rerun validation

After pushing a fix, check the results for the new head commit. A rerun
tests the original run's commit. If a check needs a retry and GitHub does
not give you that option, ask a maintainer in the PR.

## Before merging

1. Review the latest diff and resolve outstanding review comments. If the PR
   head has moved since review, check the new changes.
2. Open the checks for the latest PR revision. For changes to OneRec
   thresholds, review the
   [baseline and measurements](benchmark_acceptance.md).
3. Verify that the PR meets the target branch's required checks and review requirements.

After merge, [Buildkite Merge](../../../.buildkite/ci-steps.yml) covers L3
on pushes to `main`. The CUDA and NPU nightly pipelines cover L4 using
the triggers described above. Use those runs to follow up on regressions.
See [test levels](test_levels.md#running-by-level) for device coverage and
how to reproduce a run.

## Failure diagnostics and agent retries

CUDA and Ascend retry explicit agent-loss signals at most once per rule.
The `-1` rule requires `signal_reason: none`, excluding `stack_error`
provisioning failures. Ascend does not retry exit status 128: its failure source has not been verified.
Ordinary test failures, OOM and timeouts have no added automatic retry rule.
The existing Recall confirmation policy remains in the benchmark itself.

Device jobs upload per-attempt start/finish JSON and links to the redacted Buildkite job logs under
`ci-diagnostics/<job-id>/`. A CPU summary runs after the dynamically uploaded
jobs, even on failure, and includes retried artifacts. It preserves the first
recorded failure and latest outcome; a passing retry is not evidence of a fix.
Raw command output is never written to diagnostic artifacts. Diagnostic file or
upload errors do not change command execution or its exit status. Missing
finish records require checking Buildkite for agent loss, timeout or cancellation.
Jobs lost before uploading their start record have no artifact and must be
investigated through Buildkite. Artifact/reporting errors are logged without
changing a test's exit status. The summary does not clear failed build status.

Diagnostic agent calls are bounded to 20 seconds. Missing earlier attempts
are shown using the recorded retry count, without inferring their cause.
Unreadable records are reported as incomplete evidence; other attempts remain
visible. A report-file failure does not suppress console output or annotation.
The CUDA `-1` rule is intentionally narrowed to `signal_reason: none`, as on
Ascend; CUDA's separate exit-128 retry rule remains unchanged.
