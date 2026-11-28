# Constraint module refactor plan

Status: PR 1 is implemented in #976 (`283aaf8`, open); PR 2 is implemented on
`refactor/constraint-extension` and targets #976. The sections below keep the
pre-PR 2 analysis so the remaining gaps stay traceable.
This page records the call flow of `vllm_gr/constraints/**`, the structural
problems that block a real trie layout, and a two-step refactor with exit
criteria. Every step is intended to be behavior-preserving.

Baseline: `af5e913` (`main` after #915 merged as `7ea2943`). Line references
are to `af5e913` unless marked "after #976". Findings that PR 1 resolves are
marked **Resolved by #976**; they stay on the page so PR 2's scope remains
traceable.

## Where constraint tables sit in the end-to-end flow

vLLM-GR serves OneRec-style generative recommendation. The model emits a
semantic ID (SID) as three ordered tokens, and Beam search keeps several
partial IDs per prompt. A constraint table is the optional catalog that decides
which SID token may legally follow a given prefix. It does not model, schedule
or cache; it only restricts the candidate set handed to Beam selection.

```mermaid
flowchart TD
    F["Frontend: GRLLM / HTTP / gRPC"] --> IP["Input processor: one trie_id per item"]
    IP --> AD["Scheduler admission: selector within the loaded count, KV allocated"]
    AD --> SC["Prefill and Decode stages"]
    SC --> W["Worker: patched ModelRunner"]
    W --> LM["LM head logits"]
    LM --> CT["Constraint backend: legal candidates, constrained Top-K"]
    CT --> BS["Beam state: reorder and retain winners"]
    BS -->|"next Decode step"| W
    BS --> OUT["EngineCore: ranked sequences and scores"]
    ART["Artifact: safetensors tables"] --> CT
    SIDE["Sidecar: catalog update"] -->|"reload_trie"| ART
```

Stage by stage:

| Stage | Constraint-table role | Owner |
| --- | --- | --- |
| Request build | Attach a selector per item; an omitted selector means Trie 0 | `entrypoints/beam_search/input_processor.py:228-237` |
| Admission | Reject a selector outside the loaded Trie count before KV is allocated | `v1/core/sched/beam_async_scheduler.py:276`; the count is learned at startup in `v1/engine/engine_core_patch.py:37-48` |
| Startup | Load, hash and validate the artifact once per worker, then build one backend per device | `constraints/artifact.py`, `constraints/loader.py` |
| Prefill, step 0 | Restrict legal tokens to the root list (`s_a`) | `constraints/{cpu,cuda,npu}_backend.py` |
| Decode, step 1 | Restrict legal tokens to `s_b` given `(trie, s_a)` | same |
| Decode, step 2+ | Restrict legal tokens to `s_c` given `(trie, s_a, s_b)` | same |
| Scoring | Score only legal candidates over the shared logits window, so rows remain comparable | `constraints/scoring.py` |
| Beam update | Reorder and retain winners; the table holds no state | `v1/beam/**` |
| Completion | Rank and publish after worker resources are released | EngineCore |
| Catalog reload | Swap to a new artifact without changing the Trie count or the vocabulary projection | `constraints/versioned_table.py` |

Two boundaries this plan depends on:

- **The table is stateless per step.** It answers "which tokens are legal for
  this prefix" and nothing else, so a layout change cannot affect scheduling,
  KV ownership or reordering.
- **Selection runs after the LM head, inside the worker.** The frontend and
  EngineCore carry only a selector; they never see token tables. That is why
  new layouts and new devices are added at the backend contract, not in the
  request protocol.

With `gr.constraint_mode=none` the path collapses to unconstrained Top-K and
this module is never loaded; `table` is the only mode that reaches it.

## Goals

1. One readable call flow from an artifact file to a `SelectionResult`.
2. One table model and one validator per layout, not two drifting copies.
3. A backend contract that the workers can use without `getattr`,
   `isinstance`, or private attribute access.
4. A trie layout that can be added as new files plus one registry entry,
   without editing the loader, the workers, or the request contract.
5. No regression in the current hot paths: zero-copy artifact load, fixed
   output buffers on CUDA, host routing without device readback on Ascend.

## Relationship to #915

PR #915 (RFC #851, merged as `7ea2943`) replaces the GR provider registry,
backend plans and runner binding with a `GRPlatform` that subclasses vLLM's
`Platform`, discovered through the `vllm_gr.platform_plugins` entry point. It
also adds `ConstraintBackendKind.PLATFORM` and
`GRPlatform.create_constraint_backend()`. The first draft of this page predates
that change; the reconciliation is:

| Topic | First draft of this plan | After #915 |
| --- | --- | --- |
| Device extension point | a process-wide factory registry keyed by device type | a `GRPlatform` subclass method; no core edit and no global registry |
| AUTO resolution | `ConstraintBackendKind(device_type)` | `get_current_gr_platform().canonical_constraint_backend` (`engine/arg_utils.py:36-48`) |
| `execution.py` | a second implementation reachable in production | no production callers after #915; deleted by #976 |
| Provider registry, plans, runner binding | part of the extension story | deleted |

The rest still applies: the loader ladder, per-backend readiness, three
routing protocols and depth-3 naming are constraints-internal problems that
are untouched by #915. The only constraints file #915 changes is `loader.py`,
adding the `PLATFORM` branch.

## Current call flow

### Build (offline, host)

```text
catalog JSON
  -> json_compiler        triples document (format_version, triples, sentinels, relations)
  -> ConstraintTableCompiler(tokenizer, vocab_size).compile()
                          ConstraintTableResource (6 arrays, 2 degrees, vocab_size, digest)
     or tokenizer_builder scans <s_a_*>/<s_b_*>/<s_c_*> added tokens directly
  -> artifact_compiler / artifact_builder
  -> save_constraint_table_artifact()
                          safetensors file + whole-file sha256
  -> service config       path, artifact digest, tokenizer digest, format,
                          max_top_k, backend kind
```

The compiler output (`ConstraintTableResource`) and the persisted/loaded table
(`ConstraintTable`) are different types with different validation functions.

### Startup (worker)

```text
GRConfig -> runtime_constraint_table() -> ConstraintTableSpec
  -> load_constraint_backend(config, device, vocab_size, dtype, max_rows, ...)
       - resolve backend kind (AUTO -> platform canonical backend), per-kind capacity checks
       - load_constraint_table_artifact(path, digests, format) -> ConstraintTable
           (read file once, hash, parse header, zero-copy views, full validation)
       - CPU : CPUConstraintBackend(table, info)
       - CUDA: _upload_cuda_backend -> CUDAConstraintBackend
               -> _run_cuda_readiness -> mark_ready
       - NPU : _reject_unsupported_last_vocab_prefix -> _upload_npu_backend
               -> _run_npu_readiness -> mark_ready
       - PLATFORM: get_current_gr_platform().create_constraint_backend(...)
               -> metadata and capacity check
  -> model_runner_patch patches LogitsProcessor windows / NPU stage projection
  -> versioned_constraint_table(runner, backend) -> VersionedConstraintTable
  -> worker.model_runner.constraint_backend
```

After #976 the readiness hooks are public (`mark_ready`,
`select_for_readiness`); before it they were `_mark_ready` and
`_select_for_readiness`.

### Per decode step

```text
StageRunner
  -> wrapper = worker.constraint_backend            (VersionedConstraintTable)
  -> backend = current_backend(wrapper)             (after #976; was attribute forwarding)
  -> ConstraintMetadata(prefix_token_ids [rows,3], temperatures,
                        current_step in {0,1,2}, top_k, trie_ids)
  -> CPU : select() -> host CSR gather -> torch.topk
                      -> score_selected_tokens -> ConstraintOutput
     CUDA: select() | select_out(fixed buffers) |
           select_out_unchecked(prevalidated workspace)
     NPU : select() | select_for_rows(logits, metadata, host roots)
                      -> group adjacent rows by root -> fused operator
  -> ConstraintOutput(token_ids [rows,top_k], logprobs, valid_mask)
```

### Reload

```text
RPC -> worker.reload_trie(path, version)
  -> VersionedConstraintTable.reload -> loader builds a new backend
  -> prepare_backend hook -> publish current, retire previous
  -> previous version closed lazily after trie_retention_seconds
```

## Findings

### F1. A second execution implementation with no production callers

**Resolved by #976.** `constraints/execution.py` implemented the same job as
the backends: table upload, input validation, operator dispatch and mask
construction. Before #915 it was reachable through `platforms/services.py`
(`VLLM_GR_CONSTRAINT_EXECUTION=torch`) and the platform providers. #915 removed
those callers, leaving a file kept alive only by its tests. #976 deletes it,
together with `tests/constraints/test_constraint_table_execution.py` and
`tests/platforms/test_constrained_topk_execution.py`; no module under
`vllm_gr/` or `tests/` imports it after #976.

### F2. Two table models with two validators

`ConstraintTableResource` (`compiler.py:73`) and `ConstraintTable`
(`table.py:58`) describe the same data.

- **Resolved by #976:** `validate_resource_tables` (`compiler.py:160`) and
  `validate_constraint_table` (`table.py:319`) re-implemented the same
  invariants. After #976 both call `validate_csr_tables` (`table.py:396` after
  #976). A `require_positive_prefix2` switch keeps the artifact loader strict
  while the sparse tokenizer builder, which may store a pair with an empty
  third-token bucket, keeps its non-decreasing-only contract.
- **Resolved by #976 (documentation only):** "digest" meant three things:
  array digest (`compute_resource_digest`, `compiler.py:122`), whole-file
  digest (`artifact.py:262`) and `metadata.artifact_digest` (`table.py:48`).
  #976 documents the file digest and the compiled-table digest separately.
- **Still open:** two types for one layout. PR 2 item 3 merges them behind one
  layout validator.

### F3. The loader owns every platform

`loader.py` is 716 lines (719 after #976) and knows: CUDA sort capacity, the
NPU `vocab_size - 1` restriction (`loader.py:150`), NPU stream
synchronization, NPU stage vocabulary, per-backend table rebasing, and a
readiness probe whose scoring domain differs per backend
(`normalize_over_candidates` at `loader.py:424-572`).

Consequence: adding a built-in backend means editing a branch ladder
(`loader.py:590-716`), two upload helpers, and the readiness probe. External
vendors avoid the ladder through the `PLATFORM` branch (`loader.py:630`), but a
trie backend inside core still cannot leave the loader unchanged. PR 2 item 4.

### F4. The backend contract is not uniform

`ConstraintBackend` (`backend.py:69`) declares `info`, `select`, `close`. The
implementations add:

| Member | CPU | CUDA | NPU | Used by |
| --- | --- | --- | --- | --- |
| `select` | yes | READY only | READY only | all runners |
| `select_out` | - | yes | - | CUDA StageRunner |
| `select_out_unchecked` | - | yes | - | CUDA StageRunner (`gpu_beam_stage_runner.py:975`) |
| `select_for_rows` | - | - | yes | NPU StageRunner via `getattr` (`npu_beam_stage_runner.py:669`) |
| `is_ready` | - | yes | - | `gpu_beam_stage_runner.py:632,1300` |
| `vocab_slice` | - | mutable | - | patched at `model_runner_patch.py:185-197` |
| `stage_vocab` | - | - | yes | `model_runner_patch.py:201` |
| `tables()` (was `_tables()`) | - | yes | yes | `gpu_beam_stage_runner.py:1302` |
| `select_for_readiness`, `mark_ready` (were private) | - | yes | yes | `loader.py` |

**Partly resolved by #976:** the last two rows are public, so no private state
is part of the API and `constraints/` has no `# noqa: SLF001` left.

**Still open:** the worker discovers capabilities by trial (`getattr` for
`select_for_rows` and `stage_vocab`, `isinstance` for CUDA). PR 2 items 1-2.

### F5. Three routing protocols

The same question ("which root owns this row?") is answered three ways: the
CUDA kernel reads device `trie_ids`; the NPU worker passes host roots to
`select_for_rows` and groups adjacent rows (`npu_backend.py:209`); the CPU
backend indexes roots on the host per row (`cpu_backend.py:71,86`).

A trie backend will need one more answer. The contract should carry routing
explicitly instead of each backend inventing an entry point.

### F6. Candidate validity is derived four ways

- CUDA: the fused kernel returns `valid_mask`.
- NPU: `constraint_candidate_counts` recomputed on device (`npu_backend.py:164`).
- CPU: host counts from the gathered slices (`cpu_backend.py:149`).
- Loader readiness: a separate Python reference (`_expected_ready_logprobs`,
  `loader.py:398`).

Four implementations of one semantic rule is where a trie layout will drift
first.

### F7. Three token ID spaces, one of them mutable

Global IDs (CPU, NPU public), a sliced LM-head window (CUDA `vocab_slice`), and
compact per-stage IDs (NPU `NPUStageVocab`, `npu_tables.py:47`). The CUDA
window is a public mutable attribute that the worker rewrites after
construction.

### F8. The versioned wrapper is a magic proxy

**Resolved by #976.** `VersionedConstraintTable.__getattr__`
(`versioned_table.py:40`) forwarded any attribute to the current backend, while
callers also used `.get()`, `.reload()` and `.info`. Some call sites passed the
wrapper and some passed `wrapper.get()` (`gpu_beam_stage_runner.py:1287`).
After #976 the wrapper has an explicit `current` property and a
`current_backend()` helper, version strings move to `.version`, and CUDA
callers keep the wrapper as the binding identity while resolving the live
backend for readiness, admission and sampling.

### F9. Root arithmetic is duplicated

**Resolved by #976.** `trie_id * V^2 + a * V + b` and `trie_id * V + a`
appeared in `table.py`, `npu_tables.py`, `cpu_backend.py`,
`artifact_compiler.py` and implicitly in `validity.py`. After #976 these sites
use `trie_row`, `trie_pair_key` and `row_pair_keys` (`table.py:43-60` in
`283aaf8`). The helpers are still CSR-3 specific; PR 2 item 3 moves them behind
`ConstraintLayout.root_key()`.

### F10. Depth 3 is baked into names

`first_token_ids`, `prefix1_*`, `prefix2_*`, `current_step in (0,1,2)`,
`prefix_token_ids [rows, 3]`. The trie layout needs depth as a layout property
and a generic cursor, not renamed copies of a 3-level CSR.

### F11. Layering leaks

**Partly resolved by #976.** `compiler.py:52` imported `MAX_TOP_K` from the
NPU operator module, and `loader.py:43` imported the CUDA sort-capacity check
at module scope, so a host process that only wanted the CPU backend still
imported Triton-facing code. After #976 `compiler.py` imports no operator
module and the CUDA check is imported inside `_upload_cuda_backend`.

**Still open:** `loader.py` still imports `resolve_rec_constrained_topk_npu`
from `ops/npu` at module scope (`loader.py:46` after #976).

### F12. Three candidate caps

**Resolved by #976.** `MAX_CONSTRAINT_CANDIDATE_WIDTH` (`config/models.py:30`)
is the single 256 ceiling. The NPU and CUDA operator modules alias it as
`MAX_TOP_K`, and the loader checks both device kinds against it
(`loader.py:607,617` after #976).

## Comparison: before and after

"Before" is `af5e913`; "after PR 2" is the target. Rows that #976 already
changed say so.

### Per-step call path before PR 2

```mermaid
sequenceDiagram
    autonumber
    participant SR as StageRunner
    participant V as Versioned table
    participant B as Backend
    participant O as Operator
    SR->>V: current_backend(wrapper)
    V->>B: current backend
    SR->>B: select / select_out / select_for_rows
    B->>B: validate_select_inputs on every call
    B->>O: six tables, step, trie ids
    O-->>B: tokens, logprobs, optional mask
    B->>B: reuse or recompute the valid mask
    B-->>SR: ConstraintOutput
```

### Per-step call path after PR 2

```mermaid
sequenceDiagram
    autonumber
    participant SR as StageRunner
    participant V as Versioned table
    participant B as Constraint backend
    participant O as Operator
    SR->>V: current
    SR->>B: select(request) or select_into(request, buffers)
    B->>O: layout table set and routing
    O-->>B: SelectionResult or caller-owned buffers
    B-->>SR: SelectionResult
```

### Where each responsibility lives

| Responsibility | Before | After #976 | After PR 2 |
| --- | --- | --- | --- |
| Artifact read and ABI validation | `artifact.py` -> `ConstraintTable` | unchanged | `catalog/artifact.py` -> `layout` handle |
| Table invariants | `validate_resource_tables` plus `validate_constraint_table` | both call `validate_csr_tables` | one `ConstraintLayout.validate()` |
| Content identity | array digest, file digest and metadata digest | the two meanings documented | file digest for a published artifact, layout digest for a compiled table |
| Root and pair-key arithmetic | eleven call sites across five files | `trie_row`, `trie_pair_key`, `row_pair_keys` | `ConstraintLayout.root_key()` |
| Candidate counts | kernel mask, NPU device pass, CPU host pass, readiness reference | unchanged | `ConstraintLayout.candidate_counts()`, optionally overridden by a kernel result |
| Device upload | `loader._upload_cuda_backend`, `_upload_npu_backend` | unchanged | the backend factory |
| Readiness | `loader._run_*_readiness` plus private backend hooks | hooks public | `ConstraintBackend.verify()` |
| Row routing | device `trie_ids`, host tuple, per-row host lookup | unchanged | `SelectionRequest.routing` |
| Capability discovery | `isinstance`, `getattr`, private `_tables()` | `tables()` public; `getattr` remains | `Capabilities` on `BackendInfo` |
| Version swap | `__getattr__` proxy | explicit `.current` and `current_backend()` | unchanged |
| Backend selection | `if/elif` ladder in `loader.py` | unchanged | `_FACTORIES` registry plus layout format |

### Backend surface

| Surface | CPU before | CUDA before | NPU before | Target after PR 2 |
| --- | --- | --- | --- | --- |
| `select` | yes | yes, READY only | yes, READY only | common entry |
| host routing | - | - | `select_for_rows` | `Routing.HostRoots` |
| fixed buffers | - | `select_out`, `select_out_unchecked` | - | `select_into` plus capability |
| readiness | - | `is_ready`, `mark_ready` | `mark_ready` | `state` and `verify()` |
| token window | - | mutable `vocab_slice` | `stage_vocab` | construction option, backend-internal |
| table access | `_table` | `tables()` used by the worker | `tables()` | not exposed |

### One decode step

| Step | Before | After |
| --- | --- | --- |
| Build the request | `ConstraintMetadata` with `trie_ids`, built per call site | `SelectionRequest(prefixes, step, top_k, routing)` |
| Choose an entry point | the worker branches by backend type | one `select` or `select_into` |
| Validate | every backend repeats `validate_select_inputs` | contract once; skipped on the prevalidated path |
| Route rows | kernel reads device ids, or the worker passes host ids | `routing` value consumed by the backend |
| Derive validity | kernel mask or a recomputation per backend | layout semantics, kernel result accepted |
| Return | `ConstraintOutput` | `SelectionResult`, with `valid_counts` when free |
| Chunk by capacity | NPU runner only | capability plus one generic chunk helper |

### Cost of the next change

| Change | Before | After |
| --- | --- | --- |
| Add a trie layout | two validators, six root-arithmetic sites, loader ladder, readiness, worker probes | new layout file plus one registry entry |
| Add a device backend | loader branch, upload helper, readiness branch, backend file, worker probes | backend file plus one factory entry |
| Add a routing mode | new backend method and a worker branch | one `Routing` variant and a capability |
| Change the candidate rule | four implementations | one layout implementation |

### Performance guardrails

| Path | Before | After target |
| --- | --- | --- |
| Artifact load | zero-copy views over the file bytes | unchanged |
| CUDA decode | fixed-address kernel launch | unchanged through `select_into` |
| Ascend decode | host routing without a device readback | unchanged through `HostRoots` |
| Per-call Python | dictionary lookups plus repeated validation | frozen table tuple, validation at admission |
| Startup | inline readiness probe in the loader | same work inside `verify()` |
| Scoring and masks | full-window normalization, explicit mask | unchanged |

### What stays the same

Artifact bytes and format values, operator ABIs, the scoring domain, the
padding sentinel, `valid_mask` semantics, the configuration keys, and the
retention behavior of reloaded versions.

## Target architecture

Three packages inside `vllm_gr/constraints/`, with the dependency direction
`catalog -> layout -> runtime`:

```text
constraints/
  catalog/     triples.py, tokenizer.py, compile.py, artifact.py
  layout/      protocol.py, csr3.py, (trie.py later)
  runtime/     contract.py, scoring.py, validity.py,
               cpu.py, cuda.py, npu.py, routing.py,
               loader.py, versions.py
```

`__init__.py` keeps the current public names as re-exports for one release so
external imports and tests do not break in the same change.

### Runtime contract

One request type, one result type, capabilities as data:

```python
@dataclass(frozen=True, slots=True)
class SelectionRequest:
    prefixes: torch.Tensor       # int32 [rows, depth]; depth comes from BackendInfo
    temperatures: torch.Tensor   # float32 [1] or [rows]
    step: int                    # 0 .. depth-1
    top_k: int
    routing: Routing = SINGLE    # Single() | HostRoots(tuple[int, ...]) | DeviceRoots(Tensor)


@dataclass(frozen=True, slots=True)
class SelectionResult:
    token_ids: torch.Tensor      # int32 [rows, top_k]
    logprobs: torch.Tensor       # float32 [rows, top_k]
    valid_mask: torch.Tensor     # bool [rows, top_k]
    valid_counts: torch.Tensor | None = None   # when the kernel already produced it


@dataclass(frozen=True, slots=True)
class Capabilities:
    fixed_output: bool           # select_into with caller-owned buffers
    host_routing: bool           # HostRoots accepted without device readback
    sliced_logits: bool          # a token window narrower than vocab_size
    kernel_valid_mask: bool      # valid_mask comes from the operator


class ConstraintBackend(Protocol):
    info: BackendInfo            # layout meta, device kind, capacities, memory, capabilities
    state: BackendState          # INITIALIZING | READY | CLOSED
    def select(self, logits, request) -> SelectionResult: ...
    def select_into(self, logits, request, out: OutputBuffers) -> None: ...
    def verify(self) -> None: ...            # backend-owned readiness probe
    def close(self) -> None: ...
```

Rules:

- `select` validates its inputs. `select_into` assumes validated shapes and a
  READY state; it is the hot path and must not add host syncs.
- `BackendState` replaces `is_ready` and the two private state enums.
- Capabilities replace `isinstance`, `getattr`, and `tables()` probes in the
  workers. The worker asserts a capability once at binding time, not per call.
- `Routing` replaces `trie_ids` plus `select_for_rows`. NPU keeps its grouped
  dispatch inside the backend; the worker no longer chooses an entry point.

### Layout protocol

```python
class ConstraintLayout(Protocol):
    meta: LayoutMeta             # format, depth, trie_count, vocab_size, degrees, digest

    def validate(self) -> None: ...
    def candidate_counts(self, prefixes, step, roots) -> np.ndarray: ...
    def root_key(self, trie_id) -> int: ...
    def table_set(self, trie_id: int) -> Mapping[str, np.ndarray]: ...
```

`csr3.py` implements this for the current six-table layout and owns the trie
arithmetic that is now spread across the module. `trie.py` implements it for a
node/edge layout. Backends consume `LayoutMeta` and `table_set`, never field
names of a specific layout.

`ConstraintTable` remains the loader-side immutable handle, but its
validation moves into `layout/csr3.py`; `ConstraintTableResource` becomes the
compiler-side output of the same layout and shares the validator.

### Loader as a registry

```python
BackendFactory = Callable[[ConstraintLayout, LoadOptions], ConstraintBackend]
_FACTORIES: dict[ConstraintBackendKind, BackendFactory] = {
    ConstraintBackendKind.CPU: build_cpu_backend,
    ConstraintBackendKind.CUDA: build_cuda_backend,
    ConstraintBackendKind.NPU: build_npu_backend,
}

def load_constraint_backend(spec, *, device, vocab_size, dtype, max_rows, **options):
    layout = load_layout(spec)                  # artifact -> validated layout
    backend = _FACTORIES[kind](layout, options)
    backend.verify()                            # readiness lives with the backend
    backend.mark_ready()
    return backend
```

`verify()` takes over `_run_cuda_readiness`, `_run_npu_readiness`,
`_readiness_cases`, `_validate_ready_output` and the scoring-domain flag. Each
backend keeps its own reference semantics; the loader no longer encodes them.

### Versioning

`VersionedConstraintTable` stays the single owner handle but:

- keeps an explicit `current` property instead of `__getattr__` delegation;
- callers always use `.current` (or `.get()`), and the worker binding stores
  the wrapper only;
- retention, digest equality, and trie-count stability remain unchanged.

## Trie extension point

Adding a trie layout must require only:

1. `layout/trie.py` implementing `ConstraintLayout` (node/edge tables, depth
   as `LayoutMeta.depth`, root arithmetic inside `root_key`).
2. `runtime/<device>.py` additions only where the operator ABI differs.
3. One `_FACTORIES` entry if the operator needs a new backend kind.
4. One new accepted value in the artifact `format` metadata.
5. New tests; no edits to `contract.py`, workers, or `versions.py`.

Acceptance for the extension point is a test that builds a trie layout from
the same triples document as a `csr3` layout and asserts identical candidate
sets for every prefix at every depth. That test can be written before the trie
backend exists.

## Device-family extension point (MUSA, MLU)

The sections above cover layouts. This one checks the same design against a new
*device family*, using Moore Threads MUSA and Cambricon MLU as worked examples:
what must a vendor write, and does core have to change.

### What is already device-neutral

| Layer | Status |
| --- | --- |
| `Csr3Layout` and layout tables | device-neutral NumPy; no change |
| Artifact format and digests | no change |
| `SelectionRequest` / `SelectionResult` | tensors only; no device names |
| Scoring | generic torch ops |
| Candidate counts | layout arithmetic, or a kernel result |
| Platform discovery | pluggable through the `vllm_gr.platform_plugins` entry point, whose zero-argument probe returns a `GRPlatform` subclass path (`platforms/__init__.py`) |

### What blocks a new device today

| Block | Where | Status after #915 and #976 |
| --- | --- | --- |
| Closed dispatch enum | `ConstraintBackendKind` (`config/models.py:202-207`) | **Resolved by #915.** `PLATFORM` exists, and `_resolve_constraint_backend` (`engine/arg_utils.py:36-48`) passes `canonical_constraint_backend` instead of a raw device type |
| Provider API requires the legacy adapter | the provider registry before #915 | **Resolved by #915.** The provider registry is deleted |
| Loader ladder | `loader.py:575-716`, branches at `:606`, `:616`, `:630`, `:654`, `:664` | **Not a vendor problem.** Vendors go through the `PLATFORM` branch at `:630`; the CPU/CUDA/NPU branches stay core-internal |
| Device-named classes | `cuda_backend.py` and `ops/cuda/rec_constrained_topk.py` test `device.type != "cuda"` | **Partly resolved.** The factory checks the device once and the backend keeps its own input check; the operator-level guard remains for direct kernel callers |
| Per-vendor stream helpers | `loader._synchronize_current_cuda_stream`, `_synchronize_current_npu_stream` | **Resolved by PR 2.** Both helpers are replaced by `readiness.synchronize`, which calls `torch.accelerator.synchronize` |

PR 2 fixes the class naming and the stream helpers. The dispatch question is
settled by #915, so no global registry is needed: the extension point is a
`GRPlatform` subclass method.

### Extension point: `GRPlatform.create_constraint_backend`

PR #915 adds `ConstraintBackendKind.PLATFORM` and this hook
(`platforms/interface.py:147-149`):

```python
class GRPlatform(Platform):
    api_version = 3
    native_platform_type: type[Platform] | None = None
    backend_id = "unspecified"
    canonical_constraint_backend = "platform"
    # ... plus capability attributes such as supports_sid_stage_vocab

    def create_constraint_backend(self, table, *, device, dtype, max_rows, max_top_k):
        """Build a worker-owned canonical constraint operator from a validated table."""
        raise NotImplementedError(f"{self.backend_id} has no canonical constraint backend")
```

and this loader branch (`loader.py:630-653`), which is the vendor path:

```python
if backend_kind is ConstraintBackendKind.PLATFORM:
    platform = get_current_gr_platform()
    platform_backend = platform.create_constraint_backend(
        table, device=device, dtype=dtype, max_rows=max_rows, max_top_k=max_top_k
    )
    try:
        info = platform_backend.info
        if (
            info.backend is not ConstraintBackendKind.PLATFORM
            or info.table_metadata != table.metadata
            or info.max_rows < max_rows
            or info.max_top_k < max_top_k
        ):
            raise ValueError(
                f"GR platform {platform.backend_id!r} returned incompatible constraint metadata"
            )
    except BaseException:
        platform_backend.close()
        raise
    return platform_backend
```

Three properties matter for extension:

- **No core edit.** A vendor subclasses `GRPlatform`, sets
  `native_platform_type` to its vLLM platform class, and implements one method.
- **No enum edit.** `canonical_constraint_backend` defaults to `"platform"`, so
  `AUTO` resolves to the vendor hook.
- **The contract is checked.** The loader rejects a backend whose
  `table_metadata` differs from the validated table or whose capacities fall
  below the requested `max_rows` and `max_top_k`, and closes it.

Caveat this plan must carry: the hook returns a *ready* backend, so readiness
has to finish inside `create_constraint_backend`. That is why `verify()` belongs
to the backend and should be called by the platform hook before it returns, not
by the loader.

Discovery uses one entry point in group `vllm_gr.platform_plugins` whose
zero-argument probe returns the class path; one external match wins, two
matches are an error, and built-in probes apply only when no external probe
matches.

### What a chip vendor writes

1. **An operator binding.** One signature, already used by the Ascend path, so
   a vendor targets a stable callable rather than a class:

   ```python
   ConstraintOp = Callable[
       [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, int],
       tuple[torch.Tensor, torch.Tensor],
   ]
   # logits, sequence_group, first, offsets1, values1, pair_keys,
   # offsets2, values2, temperatures, step, top_k, max_deg1, max_deg2
   # -> token_ids [rows, top_k], logprobs [rows, top_k]
   ```

2. **A backend class**, about 120 to 150 lines: hold the layout table set and
   the operator, declare `Capabilities`, validate once, and return
   `SelectionResult`. No routing logic if the operator handles roots.

3. **A platform subclass and one entry point.** `MusaGRPlatform(GRPlatform,
   MusaPlatform)` with `native_platform_type = MusaPlatform`, plus a
   zero-argument probe returning its class path through
   `vllm_gr.platform_plugins`. Core is untouched.

4. **Capability declarations** that match reality rather than the platform
   name. These decide which generic fallbacks run:

   | Capability | Declare true when | Fallback when false |
   | --- | --- | --- |
   | `fixed_output` | the operator can write caller-owned buffers, so graph capture is possible | `select` allocates and returns new tensors |
   | `host_routing` | roots can be applied without reading device memory | roots go through `DeviceRoots` |
   | `sliced_logits` | the LM-head projection supports a token window | full-vocabulary logits |
   | `kernel_valid_mask` | the operator returns a structural mask | mask from layout counts |

5. **A readiness case** inside `verify()`: one real path per step and per root,
   compared against the layout reference. This is the existing readiness code,
   moved out of the loader.

### MUSA worked example (Triton route)

Use this when the vendor's torch build has a working Triton backend.

```python
# vllm_gr/constraints/runtime/musa.py  (or a vendor wheel)
class MusaConstraintBackend:
    capabilities = Capabilities(
        fixed_output=True,       # only if the launch path is graph-safe
        host_routing=False,      # roots travel in metadata
        sliced_logits=True,
        kernel_valid_mask=True,
    )

    def __init__(self, layout, op): ...
    def select(self, logits, request): ...
    def select_into(self, logits, request, out): ...   # optional
    def verify(self): ...                               # readiness, as today
    def close(self): ...

def build_musa_backend(table, *, device, dtype, max_rows, max_top_k):
    from vllm_gr.ops.musa.rec_constrained_topk import rec_constrained_topk_musa

    layout = Csr3Layout.from_table(table)      # after PR 2 item 3
    return MusaConstraintBackend(
        layout, rec_constrained_topk_musa,
        device=device, max_rows=max_rows, max_top_k=max_top_k,
    )
```

Publish it from a platform subclass:

```python
# vendor wheel: vllm_gr_musa/platform.py
class MusaGRPlatform(GRPlatform, MusaPlatform):
    native_platform_type = MusaPlatform
    backend_id = "musa"
    canonical_constraint_backend = "platform"   # inherited default

    def get_gr_worker_cls(self) -> str: ...

    def create_constraint_backend(self, table, *, device, dtype, max_rows, max_top_k):
        backend = build_musa_backend(
            table, device=device, dtype=dtype,
            max_rows=max_rows, max_top_k=max_top_k,
        )
        backend.verify()                        # hook must return a ready backend
        return backend
```

and one entry point:

```toml
[project.entry-points."vllm_gr.platform_plugins"]
musa = "vllm_gr_musa.platform:musa_platform_probe"   # returns a class path or None
```

The kernel itself is a port of the CUDA Triton kernel. The only hard-coded
device assumption to remove is the `device.type != "cuda"` guards in the
operator layer, which the new backend replaces with its own check.

### MLU worked example (vendor custom-op route)

Use this when the vendor compiler has no usable Triton backend, as with the
current Ascend path.

```python
# vllm_gr/constraints/runtime/mlu.py  (or a vendor wheel)
def resolve_mlu_op() -> ConstraintOp:
    ops = _vendor_ops()          # vendor custom-op library
    if ops is None:
        raise RuntimeError("MLU constrained top-k operator is unavailable")
    return ops.rec_constrained_topk

def build_mlu_backend(table, *, device, dtype, max_rows, max_top_k):
    layout = Csr3Layout.from_table(table)
    return MluConstraintBackend(
        layout, resolve_mlu_op(),
        device=device, max_rows=max_rows, max_top_k=max_top_k,
    )
```

Declare `kernel_valid_mask=False` when the vendor operator returns only tokens
and logprobs; the layout then derives the mask, which is already the NPU
behavior for counts today.

### What stays outside this module

A chip needs more than constrained selection to run persistent Beam search:
attention backend, stage runner, graph capture, model runner patch. Those are
not part of this refactor. A vendor can ship constrained selection first, in
eager mode, against the CPU oracle path, and add the rest incrementally.

### Tests that prove the extension point without hardware

`tests/constraints/test_backend_extension.py`:

1. define a fixture `GRPlatform` subclass whose `create_constraint_backend`
   returns a backend over the CPU reference (`CPUConstraintBackend`; #976
   deleted the torch execution path), with every capability set to `False`;
2. install it as the current GR platform, reusing the entry-point harness in
   `tests/platforms/test_platform_plugins.py` (for example
   `test_external_canonical_table_load_and_reload`);
3. run steps 0, 1 and 2, single- and multi-trie, through
   `load_constraint_backend` with `backend=platform`;
4. assert parity with the CPU reference on tokens, mask and logprobs, then
   repeat with each capability flipped to `True` where the reference supports
   it.

If this test needs a change in core to add a device, the extension point is
not finished. It runs on CPU, so it is an L1 test with no accelerator.

### Cost of adding a chip

| Work item | Before #915 | After #915, #976 and PR 2 |
| --- | --- | --- |
| Vendor operator | Triton port or custom op | same |
| Backend class | new class plus loader branch plus enum member | new class only |
| Platform wiring | new provider, plan, registry entry | one `GRPlatform` subclass plus one entry point |
| Readiness | new loader branch | `verify()` called by `create_constraint_backend` |
| Stream sync | new helper per vendor | `torch.accelerator` |
| Core edits | loader, enum, execution adapters, provider API | none |

## Two pull requests

The work splits into a cleanup PR with no new public surface, and an extension
PR that adds the interfaces the Trie layout and new device families need.
Both land after #915, because deleting the legacy execution path depends on
the provider registry removal. PR 2 rebases onto PR 1, and both keep
`tests/constraints/test_call_flow.py` green.

### PR 1: fix what is already there (#976)

Scope: delete dead code and collapse duplicated logic. No new protocol, no
renamed request or result types, no capability flags, no layout abstraction.

Implemented in #976 (`283aaf8`, 41 files, +568/-1446). Status per item, checked
statically against `283aaf8`:

| # | Change | Status in #976 |
| --- | --- | --- |
| 1 | Add `tests/constraints/test_call_flow.py` | Done: artifact -> loader -> select for steps 0/1/2, both formats, illegal prefixes, multi-trie, wrapper no-forwarding |
| 2 | Delete `constraints/execution.py` and its adapter tests | Done: `execution.py`, `test_constraint_table_execution.py` and `test_constrained_topk_execution.py` deleted; no importer remains in `vllm_gr/` or `tests/` |
| 3 | One validation core behind `validate_resource_tables` and `validate_constraint_table` | Done: both call `validate_csr_tables`; `require_positive_prefix2` keeps the sparse tokenizer builder's contract |
| 4 | One root-arithmetic helper | Done: `trie_row`, `trie_pair_key`, `row_pair_keys`, used in `table.py`, `npu_tables.py`, `cpu_backend.py`, `artifact_compiler.py`, `validity.py` |
| 5 | Make `mark_ready` and `select_for_readiness` public | Done: no `# noqa: SLF001` left in `constraints/` |
| 6 | Make `tables()` public | Done: `gpu_beam_stage_runner.py:1302` calls `current.tables()` |
| 7 | Remove `VersionedConstraintTable.__getattr__` | Done: explicit `current` property and `current_backend()` helper |
| 8 | One constant for the 256 ceiling | Done: `MAX_CONSTRAINT_CANDIDATE_WIDTH`; operator modules alias it |
| 9 | Move operator imports out of `compiler.py` and the CUDA import out of `loader.py` module scope | Done for both; the NPU operator import in `loader.py` stays at module scope (F11) |
| 10 | Document the two digest meanings | Done |

Deliberately not in PR 1: `ConstraintMetadata` changes, capability flags,
routing variants, `SelectionRequest`/`SelectionResult`, the layout protocol,
any operator edit, and the worker `getattr` probe (it accepts duck-typed test
doubles, so replacing it needs the routing contract from PR 2).

Exit criteria, with status at `283aaf8`:

- [x] No module under `vllm_gr/` imports `constraints.execution`.
- [x] No `# noqa: SLF001` remains in `constraints/`.
- [x] `tests/constraints/test_call_flow.py` exists.
- [ ] `pytest --collect-only --strict-test-levels tests` passes. **Fails at
  `283aaf8`:** seven new or renamed test functions have no level (13 collected
  cases): the four functions in `test_call_flow.py`,
  `test_tokenizer_builder.py::test_sparse_pair_with_empty_third_token_bucket_builds`,
  and the renamed `test_level_policy.py::test_runtime_option_is_classified` and
  `::test_default_device_collection_does_not_execute_tests`. Fix: add
  `@pytest.mark.l1` to each, and check the other new tests in
  `tests/kernels/test_gpu_beam_stage_runner.py` the same way.
- [ ] `test_call_flow.py` and the affected modules green; not yet run on
  `283aaf8`.
- [ ] `pre-commit run --all-files` green; not yet run on `283aaf8`.

### PR 2: enable extension

Scope: the interfaces the Trie layout and new device families need, with CSR
behavior preserved.

| # | Change | Exit |
| --- | --- | --- |
| 1 | `SelectionRequest`, `SelectionResult`, `Capabilities`, `BackendState` | CPU/CUDA/NPU parity tests green |
| 2 | Routing contract replaces `select_for_rows` and the worker `getattr` probe | no `getattr(.*constraint` in `vllm_gr/v1` |
| 3 | `ConstraintLayout` plus `Csr3Layout` with `candidate_counts`, `root_key`, `table_set`; merge `ConstraintTableResource` and `ConstraintTable` behind it | layout tests and `test_call_flow.py` green |
| 4 | Loader factory table for built-in kinds, `PLATFORM` delegation, `verify()` on each backend; move the NPU operator import out of `loader.py` module scope; replace the per-vendor stream helpers with `torch.accelerator.synchronize` | `loader.py` about 150 lines; no `vllm_gr.ops` import at `loader.py` module scope |
| 5 | `test_backend_extension.py` fixture platform | adds a device without editing core |
| 6 | `TrieLayout` skeleton plus the csr3/trie candidate-set parity test | parity green on CPU |
| 7 | Drop the `device.type != "cuda"` guards in favor of a backend-owned device check | a Triton backend on another device can reuse the CUDA class |

Every new test carries an explicit level marker, and
`pytest --collect-only --strict-test-levels tests` is part of the exit
criteria.

Not in PR 2: a real Trie operator, a Trie `format` value in the default
configuration, and any change to the scoring domain or `valid_mask` semantics.

### Why this order

- PR 1 shrinks PR 2: deleting `execution.py` and collapsing the validators
  removed about 900 lines net (#976: +568/-1446) that PR 2 would otherwise
  re-express.
- PR 1 is reviewable by diff inspection: renames, deletions, shared helpers.
- PR 2 is reviewable against the contract it introduces, with PR 1's call-flow
  test as the regression net.

## Performance guardrails

- Artifact load stays zero-copy: `_from_immutable_backing` remains the only
  path that installs views over the file bytes.
- CUDA keeps a fixed-address entry for the captured path; the workspace
  contract (`select_into`) is a capability, not an optional method.
- NPU keeps host routing without a device readback and keeps grouping
  adjacent equal roots inside the backend.
- No per-call table dictionary lookups: build a frozen tuple of device tables
  once per backend.
- No per-call validation in `select_into`; admission and layout validation
  happen once at load.
- Measure with `benchmarks/beam_search/measure_latency.py` before and after
  PR 2 on the same inputs and revision pair; report host and device time
  separately.

## Non-goals

- A generic graph framework. The trie layout is a second implementation of a
  small protocol, not a plugin system.
- Moving device code into the loader or layout modules.
- Changing the scoring domain, the padding sentinel, or the `valid_mask`
  semantics; those are product decisions recorded elsewhere.
- Rewriting the operators in `vllm_gr/ops/**`.

## Open questions

1. ~~Should the torch CI override stay a supported runtime path?~~ Settled:
   #915 removed the override path and #976 deleted `execution.py`. Parity
   tests use `CPUConstraintBackend` as the reference.
2. Does the trie operator accept a full path per row, or a per-row node ID
   resolved by the worker? This decides whether `SelectionRequest` needs a
   `nodes` field in addition to `prefixes`.
3. Is `artifact format` the right extension key, or should layout kind and
   format version separate (as `format` and `layout`)?
4. Should capability flags live on `GRPlatform` (platform-declared) or on
   `BackendInfo` (backend-declared)? #915 puts constraint selection on the
   platform, while capabilities describe the built backend.
