# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Numerical correctness tests for the Beam-Cascade attention backend on NPU.

The GPU test (``test_cascade_beam_attn_gpu.py``) is the only test that
checks *correctness* -- backend output against a reference -- but it is
CUDA-only: it skips unless ``torch.cuda.is_available()`` and its reference is
built on ``flash_attn_varlen_func``, which is unavailable on NPU. As a result
the NPU cascade path (``beam_attn_npu.cascade_attention`` ->
``merge_tnd_attention_outputs``) had no correctness coverage.

This module fills that gap. It runs the real backend
(``beam_attn_npu.cascade_attention``) on NPU and compares its output
against a device-agnostic pure-torch reference that reproduces the GPU test's
beam gather and bottom-right causal convention (both share the decomposition
in ``cascade_beam_attn_utils.iter_beam_segments``). It is parametrised over
the scenarios the GPU test covers, minus the exclusions noted below.

Differences from the GPU test, all forced by the hardware:

  * Reference uses plain fp32 softmax instead of flash-attention.
  * ``fa_version`` and ``soft_cap`` axes are dropped: the NPU path has no
    FlashAttention version and never forwards ``logits_soft_cap`` to the operator.
  * ``head_size = 256`` is excluded: unsupported by the CANN TND kernel.
  * ``(8, 8, 8)`` (no shared prefix) is omitted from ``NPU_CASES``: it
    produces an empty block table, which the CANN kernel rejects
    (``EMPTY_BLOCK_TABLE``).
  * The metadata builder is given ``npu_causal_atten_mask`` explicitly; the
    GPU test omits it (harmless on CUDA, required on NPU for the causal
    STD/suffix calls).

A case is a failure only if the backend runs and disagrees with the reference
(``NUMERIC_MISMATCH``) or errors unexpectedly. Configurations the CANN kernel
cannot launch are reported as skips, not failures.

Run:  pytest test_cascade_beam_attn_npu.py -v
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

import torch

try:
    import pytest
except ImportError:  # keeps the module importable without pytest installed
    pytest = None  # type: ignore[assignment,unused-ignore]

# pytest parametrization and torch inference-mode decorators are untyped in
# the strict mypy environment. Keep this exception local to the NPU-only
# test module.
# mypy: disable-error-code="misc"

# Declare the tier before the module-level skip below, so the directory
# default never relabels this NPU suite as gpu_test.
if pytest is not None:
    pytestmark = pytest.mark.npu_test

# ---------------------------------------------------------------------------
# NPU availability. Both `import torch_npu` and `torch.device("npu")` raise
# (ImportError / RuntimeError respectively) on a machine without the Ascend
# stack, which would otherwise abort pytest *collection* for this whole file
# -- not a graceful per-test skip -- and break CI on GPU/CPU-only runners.
# ---------------------------------------------------------------------------
try:
    import torch_npu  # noqa: F401

    DEVICE = torch.device("npu")
    _NPU_STACK_AVAILABLE = True
except (ImportError, RuntimeError) as _npu_import_error:
    DEVICE = None  # type: ignore[assignment,unused-ignore]
    _NPU_STACK_AVAILABLE = False
    if pytest is not None:
        pytest.skip(
            f"Ascend NPU stack is not available: {_npu_import_error}",
            allow_module_level=True,
        )


try:
    from tests.kernels.attention.cascade_beam_attn_utils import (
        NPU_CASES,
        NUM_HEADS,
        BeamAttnInputs,
        iter_beam_segments,
        prepare_inputs,
        run_cascade_beam_attention,
    )
    from vllm_gr.v1.attention.backends.ascend.context import AscendBeamAttentionContext
except ImportError:
    if pytest is not None:
        pytest.skip(
            "beam_attn backend is not supported.",
            allow_module_level=True,
        )
    raise


BF16 = torch.bfloat16
FP16 = torch.float16

# Per-dtype tolerances for the backend-vs-reference comparison.
# bf16 is deliberately loose: the reference accumulates in fp32 while the
# CANN kernel does not, so a correct kernel still differs by ~1e-2.
TOLERANCES: dict[torch.dtype, tuple[float, float]] = {
    BF16: (2e-3, 1e-5),  # (atol, rtol)
    FP16: (1e-3, 1e-5),
}


BEAM_SCENARIOS = NPU_CASES

DTYPES = [BF16, FP16]
BATCH_SIZES = [1, 4]
BEAM_WIDTHS = [16, 32]

# 256 is unsupported on NPU (UNSUPPORTED_TND_HEAD_DIM).
HEAD_SIZE_BLOCKS: dict[int, list[int]] = {
    128: [32, 128],
}


def classify_error(error: Exception) -> str:
    msg = str(error)
    if "not find tilingKey" in msg:
        return "MISSING_TILING_KEY"
    if "inputDataType should be bf16" in msg:
        return "TND_REQUIRES_BF16"
    if "block size" in msg.lower() and "multiple of 128" in msg.lower():
        return "BLOCK_SIZE_MULTIPLE_OF_128"
    if "blockSize must be 128" in msg:
        return "BLOCK_SIZE_MUST_BE_128"
    if "queryD(" in msg and "must be same equal 192/128/64" in msg:
        return "UNSUPPORTED_TND_HEAD_DIM"
    if "block_table shape size is zero" in msg:
        return "EMPTY_BLOCK_TABLE"
    if "error code is 161002" in msg:
        return "TILING_ERROR_161002"
    if "error code is 561002" in msg:
        return "VALIDATION_ERROR_561002"
    return "OTHER_ERROR"


# Classifications that mean "the kernel could not launch this config" --
# a known CANN limitation, NOT a correctness result.
KERNEL_UNSUPPORTED = {
    "MISSING_TILING_KEY",
    "TND_REQUIRES_BF16",
    "BLOCK_SIZE_MULTIPLE_OF_128",
    "BLOCK_SIZE_MUST_BE_128",
    "UNSUPPORTED_TND_HEAD_DIM",
    "EMPTY_BLOCK_TABLE",
}


def short_error(error: Exception) -> str:
    lines = [ln.strip() for ln in str(error).splitlines() if ln.strip()]
    for ln in lines:
        if "not find tilingKey" in ln or "Inner Error" in ln or "queryD(" in ln:
            return ln
    return lines[0] if lines else repr(error)


def dtype_name(dtype: torch.dtype) -> str:
    return {BF16: "bf16", FP16: "fp16"}.get(dtype, str(dtype))


def _bottomright_causal_sdpa(
    q: torch.Tensor,  # (Lq, H, Dq)
    k: torch.Tensor,  # (Lk, H, Dq)  already head-expanded
    v: torch.Tensor,  # (Lk, H, Dv)  already head-expanded
    scale: float,
) -> torch.Tensor:
    q = q.float().transpose(0, 1)  # (H, Lq, Dq)
    k = k.float().transpose(0, 1)  # (H, Lk, Dq)
    v = v.float().transpose(0, 1)  # (H, Lk, Dv)

    scores = torch.matmul(q, k.transpose(-1, -2)) * scale  # (H, Lq, Lk)
    lq, lk = scores.shape[-2], scores.shape[-1]

    qi = torch.arange(lq, device=scores.device).view(lq, 1)
    ki = torch.arange(lk, device=scores.device).view(1, lk)
    allowed = ki <= (lk - lq) + qi  # bottom-right alignment
    scores = scores.masked_fill(~allowed, float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v)  # (H, Lq, Dv)
    return out.transpose(0, 1)  # (Lq, H, Dv)


def run_reference_attention_torch(inputs: BeamAttnInputs) -> torch.Tensor:
    out = torch.zeros_like(inputs.query)
    group = inputs.query.shape[1] // inputs.num_kv_heads

    for q_ptr, b_uncached, beam_k, beam_v in iter_beam_segments(inputs):
        beam_k = beam_k.repeat_interleave(group, dim=1)  # -> (Lk, H, Dq)
        beam_v = beam_v.repeat_interleave(group, dim=1)

        q_seg = inputs.query[q_ptr : q_ptr + b_uncached]  # (Lq, H, Dq)
        out_seg = _bottomright_causal_sdpa(q_seg, beam_k, beam_v, inputs.scale)
        out[q_ptr : q_ptr + b_uncached] = out_seg.to(out.dtype)

    return out


def run_cascade_beam_attention_npu(inputs: BeamAttnInputs) -> torch.Tensor:
    npu_causal_atten_mask = (
        torch.triu(torch.ones(2048, 2048), diagonal=1).to(torch.int8).to(inputs.query.device)
    )
    output = run_cascade_beam_attention(
        inputs,
        device=inputs.query.device,
        logits_soft_cap=None,
        npu_causal_atten_mask=npu_causal_atten_mask,
    )
    torch.npu.synchronize()
    return output


@dataclass
class CaseSpec:
    name: str
    batch_size: int
    beam_width: int
    scenario: tuple[int, int, int]
    num_query_heads: int
    num_kv_heads: int
    head_size: int
    block_size: int
    dtype: torch.dtype


def _error_stats(backend: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    a = backend.float()
    b = ref.float()
    abs_err = (a - b).abs()
    max_abs = float(abs_err.max().item())
    mean_abs = float(abs_err.mean().item())
    denom = b.abs().clamp_min(1e-6)
    max_rel = float((abs_err / denom).max().item())
    return max_abs, max_rel, mean_abs


def run_case(case: CaseSpec) -> dict[str, object]:
    q_len, kv_len, suffix = case.scenario
    atol, rtol = TOLERANCES[case.dtype]

    row: dict[str, object] = {
        "name": case.name,
        "verdict": "",
        "dtype": dtype_name(case.dtype),
        "head_size": case.head_size,
        "block_size": case.block_size,
        "q_heads": case.num_query_heads,
        "kv_heads": case.num_kv_heads,
        "batch_size": case.batch_size,
        "beam_width": case.beam_width,
        "q_len": q_len,
        "kv_len": kv_len,
        "suffix": suffix,
        "max_abs_err": "",
        "max_rel_err": "",
        "mean_abs_err": "",
        "atol": atol,
        "rtol": rtol,
        "error": "",
    }

    inputs = prepare_inputs(
        batch_size=case.batch_size,
        beam_width=case.beam_width,
        num_heads=case.num_query_heads,
        num_kv_heads=case.num_kv_heads,
        head_size=case.head_size,
        q_seq_len=q_len,
        kv_seq_len=kv_len,
        block_size=case.block_size,
        dtype=case.dtype,
        suffix_kv_len=suffix,
        device=DEVICE,
        context_cls=AscendBeamAttentionContext,
    )

    # Reference first (pure torch, cannot fail the kernel).
    ref = run_reference_attention_torch(inputs)

    # Backend under test — CANN may reject certain configs (missing tiling key,
    # wrong dtype, unsupported head dim …).  Catch those so the test reports a
    # skip instead of an unexpected failure.
    try:
        backend_out = run_cascade_beam_attention_npu(inputs)
    except Exception as e:
        row["verdict"] = classify_error(e)
        row["error"] = short_error(e)
        return row

    max_abs, max_rel, mean_abs = _error_stats(backend_out, ref)
    row["max_abs_err"] = f"{max_abs:.4e}"
    row["max_rel_err"] = f"{max_rel:.4e}"
    row["mean_abs_err"] = f"{mean_abs:.4e}"

    ok = torch.allclose(backend_out.float(), ref.float(), atol=atol, rtol=rtol)
    row["verdict"] = "CORRECT" if ok else "NUMERIC_MISMATCH"
    return row


def build_cases() -> list[CaseSpec]:
    cases: list[CaseSpec] = []
    for dtype in DTYPES:
        for head_size, blocks in HEAD_SIZE_BLOCKS.items():
            for block_size in blocks:
                for qh, kvh in NUM_HEADS:
                    for batch_size in BATCH_SIZES:
                        for beam_width in BEAM_WIDTHS:
                            for scenario in BEAM_SCENARIOS:
                                q, kv, suf = scenario
                                name = (
                                    f"D{head_size}_B{block_size}_"
                                    f"QH{qh}_KVH{kvh}_"
                                    f"bs{batch_size}_bw{beam_width}_"
                                    f"Q{q}_KV{kv}_S{suf}_{dtype_name(dtype)}"
                                )
                                cases.append(
                                    CaseSpec(
                                        name=name,
                                        batch_size=batch_size,
                                        beam_width=beam_width,
                                        scenario=scenario,
                                        num_query_heads=qh,
                                        num_kv_heads=kvh,
                                        head_size=head_size,
                                        block_size=block_size,
                                        dtype=dtype,
                                    )
                                )
    return cases


if pytest is not None:

    @pytest.mark.parametrize("case", build_cases(), ids=lambda c: c.name)  # type: ignore[misc]
    def test_beam_cascade_npu(case: CaseSpec) -> None:
        if not (hasattr(torch, "npu") and torch.npu.is_available()):
            pytest.skip("Ascend NPU is not available")

        torch.manual_seed(0)
        row = run_case(case)
        verdict = row["verdict"]

        if verdict in KERNEL_UNSUPPORTED:
            pytest.skip(f"{verdict}: {row['error']}")

        assert verdict == "CORRECT", (
            f"{case.name}: {verdict} "
            f"(max_abs={row['max_abs_err']}, atol={row['atol']}) {row['error']}"
        )


# ---------------------------------------------------------------------------
# Native (paged) KV-cache layout parity. The GPU module covers the same
# contracts (test_native_kv_layout_cascade / test_native_kv_layout_prefill /
# test_native_kv_layout_incremental_pool and
# test_incremental_forward_append_reorder_matches_dense); Ascend executes the
# paged path through beam_attn_npu.reshape_and_cache and cascade_attention.
# ---------------------------------------------------------------------------


def _npu_native_caches(
    num_blocks: int, dtype: torch.dtype, block_size: int = 128
) -> list[torch.Tensor]:
    """Per-layer Ascend paged K/V caches with K and V interleaved per block.

    vLLM 0.30 allocates K and V interleaved inside each block, so the
    operator-facing ``[2, blocks, tokens, heads, dim]`` views are strided.
    All three layers share one backing allocation, so the middle layer's
    views start at a nonzero storage offset; a writer that drops the layer
    offset cannot pass both the destination and neighbour-layer checks.
    """
    shape = (3, num_blocks, 2, block_size, 2, 128)
    storage = torch.zeros(shape, dtype=dtype, device=DEVICE)
    caches = [storage[layer].permute(1, 0, 2, 3, 4) for layer in range(3)]
    for cache in caches:
        key_view, value_view = cache.unbind(0)
        assert not key_view.is_contiguous()
        assert not value_view.is_contiguous()
    assert caches[1].unbind(0)[0].storage_offset() != 0
    return caches


def _npu_causal_mask() -> torch.Tensor:
    return torch.triu(torch.ones(2048, 2048), diagonal=1).to(torch.int8).to(DEVICE)


# The production Ascend block is 128 tokens. Keep the 16-token variant as an
# additional case; only its explicit dtype/block-size capability gaps skip.
LAYOUT_CASES = [(BF16, 128), (FP16, 16)]

# Explicit dtype/block-size capability verdicts. An empty block table (or any
# other kernel error) is a regression in the metadata under test, not a
# capability gap, so it must fail in every variant.
CAPABILITY_UNSUPPORTED = {
    "TND_REQUIRES_BF16",
    "BLOCK_SIZE_MULTIPLE_OF_128",
    "BLOCK_SIZE_MUST_BE_128",
}


def _skip_kernel_unsupported(test: Any) -> Any:
    """Skip only optional dtype/block-size gaps; every other error fails."""

    @functools.wraps(test)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return test(*args, **kwargs)
        except Exception as exc:
            values = dict(zip(("dtype", "block_size"), args))
            values.update(kwargs)
            optional = (values.get("dtype"), values.get("block_size")) != (BF16, 128)
            verdict = classify_error(exc)
            if optional and verdict in CAPABILITY_UNSUPPORTED:
                assert pytest is not None
                pytest.skip(f"{verdict}: {short_error(exc)}")
            raise

    return wrapper


def _make_impl(ops: Any, scale: float) -> Any:
    """Build the production attention implementation without engine wiring."""
    from vllm_gr.v1.attention.backends.ascend.beam_attn import AscendBeamAttentionImpl

    impl = object.__new__(AscendBeamAttentionImpl)
    impl._ops = ops
    impl.kv_sharing_target_layer_name = None
    impl.kv_cache_dtype = "auto"
    impl.sliding_window = (-1, -1)
    impl.scale = scale
    impl.logits_soft_cap = 0.0
    impl.sinks = None
    impl.alibi_slopes = None
    return impl


if pytest is not None:

    @pytest.mark.l2
    @pytest.mark.parametrize("dtype,block_size", LAYOUT_CASES)  # type: ignore[misc]
    @torch.inference_mode()
    @_skip_kernel_unsupported
    def test_native_kv_layout_cascade_npu(dtype: torch.dtype, block_size: int) -> None:
        """Native paged writes, layer offsets and padded slots feed cascade attention."""
        from vllm_gr.v1.attention.backends import beam_attn_npu as ops

        if not (hasattr(torch, "npu") and torch.npu.is_available()):
            pytest.skip("Ascend NPU is not available")

        torch.manual_seed(0)

        inputs = prepare_inputs(
            batch_size=2,
            beam_width=4,
            num_heads=4,
            num_kv_heads=2,
            head_size=128,
            q_seq_len=1,
            kv_seq_len=block_size + 1,
            block_size=block_size,
            dtype=dtype,
            suffix_kv_len=3,
            device=DEVICE,
            context_cls=AscendBeamAttentionContext,
        )
        reference = run_reference_attention_torch(inputs)
        caches = _npu_native_caches(inputs.key_cache.shape[0] + 1, dtype, block_size)
        cache = caches[1]
        key_view, value_view = cache.unbind(0)
        assert not key_view.is_contiguous()
        assert not value_view.is_contiguous()
        assert key_view.storage_offset() != 0
        assert value_view.storage_offset() != 0
        assert key_view.untyped_storage().data_ptr() == cache.untyped_storage().data_ptr()
        assert value_view.untyped_storage().data_ptr() == cache.untyped_storage().data_ptr()
        assert key_view.stride() == value_view.stride()
        key = inputs.key_cache.flatten(0, 1)
        value = inputs.value_cache.flatten(0, 1)
        # npu_scatter_pa_kv_cache consumes equal-length source and slot lists,
        # so one padding row pairs with the single -1 slot. Rejection of
        # trailing rows beyond the slot list is covered by the CUDA test.
        padding = torch.full_like(key[:1], 100)
        slots = torch.cat(
            (
                torch.arange(key.shape[0], device=DEVICE, dtype=torch.int32),
                torch.tensor([-1], device=DEVICE, dtype=torch.int32),
            )
        )
        ops.reshape_and_cache(
            torch.cat((key, padding)),
            torch.cat((value, padding)),
            key_view,
            value_view,
            slots,
            "auto",
            None,
            None,
        )
        torch.npu.synchronize()
        expected_key = torch.zeros_like(key_view)
        expected_key[: inputs.key_cache.shape[0]] = inputs.key_cache
        expected_value = torch.zeros_like(value_view)
        expected_value[: inputs.value_cache.shape[0]] = inputs.value_cache
        torch.testing.assert_close(key_view, expected_key, atol=0, rtol=0)
        torch.testing.assert_close(value_view, expected_value, atol=0, rtol=0)
        assert not caches[0].count_nonzero()
        assert not caches[2].count_nonzero()
        inputs.key_cache, inputs.value_cache = key_view, value_view
        output = run_cascade_beam_attention_npu(inputs)
        atol, rtol = TOLERANCES[dtype]
        torch.testing.assert_close(output.float(), reference.float(), atol=atol, rtol=rtol)

    @pytest.mark.l2
    @pytest.mark.parametrize("dtype,block_size", LAYOUT_CASES)  # type: ignore[misc]
    @torch.inference_mode()
    @_skip_kernel_unsupported
    def test_incremental_forward_append_reorder_matches_dense_npu(
        dtype: torch.dtype, block_size: int
    ) -> None:
        """The production forward appends suffix KV and repeated-parent reorder holds."""
        from types import SimpleNamespace

        from tests.kernels.attention.cascade_beam_attn_utils import (
            build_beam_attn_metadata,
        )
        from vllm_gr.v1.attention.backends import beam_attn_npu as ops

        if not (hasattr(torch, "npu") and torch.npu.is_available()):
            pytest.skip("Ascend NPU is not available")

        torch.manual_seed(0)

        width, heads, kv_heads, dim, steps = 4, 8, 2, 128, 3
        kv_len = block_size + 2
        prefix_len = kv_len - steps
        inputs = prepare_inputs(
            1,
            width,
            heads,
            kv_heads,
            dim,
            1,
            kv_len,
            block_size,
            dtype,
            suffix_kv_len=steps,
            device=DEVICE,
            context_cls=AscendBeamAttentionContext,
        )
        session = inputs.session
        session._state.decode_step = 0
        session.context.decode_step_buf.zero_()
        session.context.decode_step_1based_buf.fill_(1)
        pool = session.pools[0]
        pool.unshared_key.fill_(float("nan"))
        pool.unshared_value.fill_(float("nan"))
        metadata = build_beam_attn_metadata(inputs, DEVICE, _npu_causal_mask())
        impl = _make_impl(ops, inputs.scale)
        layer = SimpleNamespace(layer_name="model.layers.0.self_attn")
        query = torch.randn_like(inputs.query)
        key = torch.randn(width, kv_heads, dim, device=DEVICE, dtype=dtype)
        value = torch.randn_like(key)
        output = torch.empty_like(query)

        prefix_k = inputs.key_cache[inputs.block_tables[0].long()].flatten(0, 1)[:prefix_len]
        prefix_v = inputs.value_cache[inputs.block_tables[0].long()].flatten(0, 1)[:prefix_len]
        prefix_key_cache = inputs.key_cache.clone()
        prefix_value_cache = inputs.value_cache.clone()
        history_k = key.new_empty(width, 0, kv_heads, dim)
        history_v = value.new_empty(width, 0, kv_heads, dim)
        parents = torch.tensor([1, 1, 3, 0], device=DEVICE, dtype=torch.long)
        for step in range(steps):
            assert session.decode_step == step
            query.copy_(torch.randn_like(query))
            key.copy_(torch.randn_like(key))
            value.copy_(torch.randn_like(value))
            s = step + 1
            session.context.decode_step_buf.fill_(step)
            session.context.decode_step_1based_buf.fill_(s)
            metadata.suffix_cu_seqlens_kv_cpu = list(range(s, (width + 1) * s, s))
            metadata.suffix_seqlens_kv_cpu = [s] * width
            metadata.suffix_max_seq_len = s
            history_k = torch.cat((history_k, key[:, None].clone()), dim=1)
            history_v = torch.cat((history_v, value[:, None].clone()), dim=1)
            impl.forward(
                layer=layer,
                query=query,
                key=key,
                value=value,
                kv_cache=(inputs.key_cache, inputs.value_cache),
                attn_metadata=metadata,
                output=output,
            )
            torch.npu.synchronize()
            torch.testing.assert_close(inputs.key_cache, prefix_key_cache, atol=0, rtol=0)
            torch.testing.assert_close(inputs.value_cache, prefix_value_cache, atol=0, rtol=0)
            dense_k = torch.cat((prefix_k[None].expand(width, -1, -1, -1), history_k), dim=1)
            dense_v = torch.cat((prefix_v[None].expand(width, -1, -1, -1), history_v), dim=1)
            dense_k = dense_k.float().repeat_interleave(heads // kv_heads, dim=2)
            dense_v = dense_v.float().repeat_interleave(heads // kv_heads, dim=2)
            weights = torch.einsum("whd,wlhd->whl", query.float(), dense_k) * inputs.scale
            expected = torch.einsum("whl,wlhd->whd", weights.softmax(-1), dense_v)
            tolerance = 4e-3 if dtype == torch.bfloat16 else 5e-4
            torch.testing.assert_close(output.float(), expected, atol=tolerance, rtol=tolerance)
            if step + 1 < steps:
                session.step_complete(parents)
                history_k = history_k[parents].clone()
                history_v = history_v[parents].clone()

        session.end_session()

    @pytest.mark.l2
    @pytest.mark.parametrize("dtype,block_size", LAYOUT_CASES)  # type: ignore[misc]
    @torch.inference_mode()
    @_skip_kernel_unsupported
    def test_native_kv_layout_prefill_npu(dtype: torch.dtype, block_size: int) -> None:
        """Cached-prefix prefill crosses a block boundary through the paged FIA path."""
        from vllm_gr.v1.attention.backends import beam_attn_npu as ops
        from vllm_gr.v1.attention.backends.ascend.metadata import (
            AscendBeamAttentionMetadata,
        )

        if not (hasattr(torch, "npu") and torch.npu.is_available()):
            pytest.skip("Ascend NPU is not available")

        torch.manual_seed(0)

        prefix_len = block_size + 2
        caches = _npu_native_caches(3, dtype, block_size)
        cache = caches[1]
        key_view, value_view = cache.unbind(0)
        key = torch.randn(prefix_len, 2, 128, device=DEVICE, dtype=dtype) * 0.1
        value = torch.randn_like(key)
        query = torch.randn(3, 4, 128, device=DEVICE, dtype=dtype) * 0.1
        # Logical sequence uses physical block 2 followed by block 0.
        key_view[2, : block_size - 1] = key[: block_size - 1]
        value_view[2, : block_size - 1] = value[: block_size - 1]
        slots = torch.tensor(
            [2 * block_size + block_size - 1, 0, 1], dtype=torch.int32, device=DEVICE
        )
        ops.reshape_and_cache(
            key[block_size - 1 :],
            value[block_size - 1 :],
            key_view,
            value_view,
            slots,
            "auto",
            None,
            None,
        )
        torch.npu.synchronize()
        expected_key = torch.zeros_like(key_view)
        expected_key[2, :block_size] = key[:block_size]
        expected_key[0, :2] = key[block_size:]
        expected_value = torch.zeros_like(value_view)
        expected_value[2, :block_size] = value[:block_size]
        expected_value[0, :2] = value[block_size:]
        # The full-view comparison also pins unused physical block 1 and the
        # unwritten tail of block 0 to zero.
        torch.testing.assert_close(key_view, expected_key, atol=0, rtol=0)
        torch.testing.assert_close(value_view, expected_value, atol=0, rtol=0)
        assert not caches[0].count_nonzero()
        assert not caches[2].count_nonzero()

        metadata = AscendBeamAttentionMetadata(
            num_actual_tokens=3,
            max_query_len=3,
            query_start_loc=torch.tensor([0, 3], dtype=torch.int32, device=DEVICE),
            max_seq_len=prefix_len,
            seq_lens=torch.tensor([prefix_len], dtype=torch.int32, device=DEVICE),
            block_table=torch.tensor([[2, 0]], dtype=torch.int32, device=DEVICE),
            slot_mapping=slots,
            causal=True,
            is_prefill_graph_exec=True,
            num_reqs=1,
            num_heads=4,
            num_kv_heads=2,
            block_size=block_size,
            query_start_loc_cpu=[0, 3],
            seq_lens_cpu=[prefix_len],
            npu_causal_atten_mask=_npu_causal_mask(),
        )
        output = torch.empty_like(query)
        ops.prefill_attention(
            output=output,
            query=query,
            key_cache=key_view,
            value_cache=value_view,
            attn_metadata=metadata,
            sliding_window_size=None,
            scale=128**-0.5,
            logits_soft_cap=0.0,
        )
        torch.npu.synchronize()
        reference = _bottomright_causal_sdpa(
            query,
            key.repeat_interleave(2, dim=1),
            value.repeat_interleave(2, dim=1),
            128**-0.5,
        )
        # The CANN FIA kernel does not accumulate in fp32. bf16 needs a looser
        # bound than TOLERANCES[BF16] = (2e-3, 1e-5) because ``value`` is not
        # scaled by 0.1, which makes the output magnitude about 10x larger.
        atol, rtol = (1e-2, 1e-3) if dtype == BF16 else TOLERANCES[dtype]
        torch.testing.assert_close(output.float(), reference.float(), atol=atol, rtol=rtol)

    @pytest.mark.l2
    @pytest.mark.parametrize("dtype,block_size", LAYOUT_CASES)  # type: ignore[misc]
    @torch.inference_mode()
    @_skip_kernel_unsupported
    def test_native_kv_layout_incremental_pool_npu(dtype: torch.dtype, block_size: int) -> None:
        """A strided native prefix combines with the independent, nonzero suffix slot."""
        from types import SimpleNamespace

        from vllm_gr.v1.attention.backends import beam_attn_npu as ops
        from vllm_gr.v1.attention.backends.ascend.metadata import (
            AscendBeamAttentionMetadata,
        )
        from vllm_gr.v1.beam.session import BeamSearchSession

        if not (hasattr(torch, "npu") and torch.npu.is_available()):
            pytest.skip("Ascend NPU is not available")

        torch.manual_seed(0)

        width, steps = 4, 3
        prefix_len = block_size + 2
        caches = _npu_native_caches(3, dtype, block_size)
        cache = caches[1]
        key_view, value_view = cache.unbind(0)
        prefix_k = torch.randn(prefix_len, 2, 128, device=DEVICE, dtype=dtype) * 0.1
        prefix_v = torch.randn_like(prefix_k) * 0.1
        for physical, start, end in ((2, 0, block_size), (0, block_size, prefix_len)):
            key_view[physical, : end - start] = prefix_k[start:end]
            value_view[physical, : end - start] = prefix_v[start:end]
        prefix_snapshot = cache.clone()

        context = AscendBeamAttentionContext(
            max_batch=2,
            max_beams=width,
            num_kv_heads=2,
            max_decode_steps=steps,
            head_dim=128,
            num_layers=3,
            device=DEVICE,
            dtype=dtype,
        )
        context.registry.allocate("other", beam_width=0, prefix_len=0)
        slot = context.registry.allocate("active", beam_width=0, prefix_len=0)
        assert slot == 1
        session = BeamSearchSession("active", slot, context)
        session.begin_session(width, prefix_len)

        # Keep the other request slot and the neighbouring layers nonzero, so
        # an accidental clear of live KV cannot pass an all-zero check.
        context.pools[1].unshared_key[0].fill_(0.25)
        context.pools[1].unshared_value[0].fill_(-0.5)
        other_key = context.pools[1].unshared_key[0].clone()
        other_value = context.pools[1].unshared_value[0].clone()
        layer_snapshots = []
        for layer_idx in (0, 2):
            context.pools[layer_idx].unshared_key.fill_(0.125 * (layer_idx + 1))
            context.pools[layer_idx].unshared_value.fill_(-0.25 * (layer_idx + 1))
            layer_snapshots.append(
                (
                    context.pools[layer_idx].unshared_key.clone(),
                    context.pools[layer_idx].unshared_value.clone(),
                )
            )

        suffix_k = torch.randn(width, steps, 2, 128, device=DEVICE, dtype=dtype) * 0.1
        suffix_v = torch.randn_like(suffix_k) * 0.1
        query = torch.randn(width, 4, 128, device=DEVICE, dtype=dtype) * 0.1
        block_table = torch.tensor([[2, 0]], dtype=torch.int32, device=DEVICE)
        metadata = AscendBeamAttentionMetadata(
            num_actual_tokens=width,
            max_query_len=width,
            query_start_loc=torch.tensor([0, width], dtype=torch.int32, device=DEVICE),
            max_seq_len=prefix_len + steps,
            seq_lens=torch.tensor([prefix_len], dtype=torch.int32, device=DEVICE),
            block_table=block_table,
            slot_mapping=torch.full((width,), -1, dtype=torch.int32, device=DEVICE),
            causal=True,
            is_beam_decode=True,
            beam_session=session,
            num_heads=4,
            num_kv_heads=2,
            prefix_indices=torch.arange(width, device=DEVICE),
            num_prefix_indices=width,
            prefix_cu_seqlens_q_cpu=[width],
            prefix_seqlens_kv_cpu=[prefix_len],
            prefix_max_q_len=width,
            prefix_max_seq_len=prefix_len,
            prefix_block_table=block_table,
            suffix_cu_seqlens_q_cpu=list(range(1, width + 1)),
            suffix_max_q_len=1,
            block_size=block_size,
            npu_causal_atten_mask=_npu_causal_mask(),
        )
        output = torch.empty_like(query)
        impl = _make_impl(ops, 128**-0.5)
        layer = SimpleNamespace(layer_name="model.layers.1.self_attn")
        for step in range(steps):
            s = step + 1
            session._state.decode_step = step
            context.decode_step_buf.fill_(step)
            context.decode_step_1based_buf.fill_(s)
            metadata.suffix_cu_seqlens_kv_cpu = list(range(s, (width + 1) * s, s))
            metadata.suffix_seqlens_kv_cpu = [s] * width
            metadata.suffix_max_seq_len = s
            impl.forward(
                layer=layer,
                query=query,
                key=suffix_k[:, step],
                value=suffix_v[:, step],
                kv_cache=(key_view, value_view),
                attn_metadata=metadata,
                output=output,
            )
            torch.npu.synchronize()
            # Independent dense FP32 attention over prefix plus each beam's suffix.
            dense_k = torch.cat((prefix_k.expand(width, -1, -1, -1), suffix_k[:, : step + 1]), 1)
            dense_v = torch.cat((prefix_v.expand(width, -1, -1, -1), suffix_v[:, : step + 1]), 1)
            dense_k = dense_k.float().repeat_interleave(2, dim=2)
            dense_v = dense_v.float().repeat_interleave(2, dim=2)
            scores = torch.einsum("whd,wlhd->whl", query.float(), dense_k) * (128**-0.5)
            reference = torch.einsum("whl,wlhd->whd", scores.softmax(-1), dense_v)
            atol, rtol = TOLERANCES[dtype]
            torch.testing.assert_close(output.float(), reference.float(), atol=atol, rtol=rtol)
            torch.testing.assert_close(
                context.pools[1].unshared_key[slot, :, :, step],
                suffix_k[:, step],
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                context.pools[1].unshared_value[slot, :, :, step],
                suffix_v[:, step],
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(cache, prefix_snapshot, atol=0, rtol=0)
            torch.testing.assert_close(context.pools[1].unshared_key[0], other_key, atol=0, rtol=0)
            torch.testing.assert_close(
                context.pools[1].unshared_value[0], other_value, atol=0, rtol=0
            )
            for layer_idx, (layer_key, layer_value) in zip((0, 2), layer_snapshots, strict=True):
                torch.testing.assert_close(
                    context.pools[layer_idx].unshared_key, layer_key, atol=0, rtol=0
                )
                torch.testing.assert_close(
                    context.pools[layer_idx].unshared_value, layer_value, atol=0, rtol=0
                )
        assert not caches[0].count_nonzero()
        assert not caches[2].count_nonzero()
        session.end_session()
