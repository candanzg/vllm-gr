# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Expert MLP numerical and vendor binding checks, independent of GR Beam."""

from __future__ import annotations

import importlib
import math
import sys
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F


@pytest.fixture(scope="module")  # type: ignore[misc]
def moe_module() -> Iterator[Any]:
    """Exercise the real vLLM OOT registration without leaving a test registration."""
    from vllm.model_executor import custom_op

    name = "vllm_gr.platforms.npu.ops.moe"
    if name in sys.modules:
        yield sys.modules[name]
        return

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(custom_op, "op_registry_oot", custom_op.op_registry_oot.copy())
        module = importlib.import_module(name)
        try:
            yield module
        finally:
            sys.modules.pop(name, None)
            package = sys.modules["vllm_gr.platforms.npu.ops"]
            if getattr(package, "moe", None) is module:
                delattr(package, "moe")


def _cpu_inputs(
    num_tokens: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two selected experts with distinct token routes; two experts stay empty."""
    generator = torch.Generator().manual_seed(832)
    x = (torch.randn(num_tokens, 128, generator=generator) * 0.4).to(dtype)
    w13 = (torch.randn(4, 128, 128, generator=generator) * 0.08).to(dtype)
    w2 = (torch.randn(4, 128, 64, generator=generator) * 0.1).to(dtype)
    logits = torch.tensor(
        [
            [0.5, -1.0, 1.5, -0.75] if row % 2 == 0 else [1.75, -1.25, 0.25, -0.5]
            for row in range(num_tokens)
        ],
        dtype=dtype,
    )
    return x, w13, w2, logits


def _expert_reference(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    logits: torch.Tensor,
    *,
    renormalize: bool,
    scaling: float,
) -> torch.Tensor:
    """Enumerate each token/expert pair, independent of dispatch or GMM."""
    result = torch.zeros_like(x, dtype=torch.float32)
    for row in range(x.shape[0]):
        scores = logits[row].float().tolist()
        ranked = sorted(range(len(scores)), key=lambda expert: -scores[expert])[:2]
        masses = [math.exp(score - max(scores)) for score in scores]
        denominator = sum(masses[expert] for expert in ranked) if renormalize else sum(masses)
        for expert in ranked:
            gate, up = F.linear(x[row].float(), w13[expert].float()).chunk(2)
            expert_output = F.linear(F.silu(gate) * up, w2[expert].float())
            result[row] += expert_output * (masses[expert] / denominator) * scaling
    return result


def _layer(
    module: Any,
    w13: torch.Tensor,
    w2: torch.Tensor,
    renormalize: bool,
    scaling: float,
) -> SimpleNamespace:
    """The native layer after loading: grouped GEMM uses input-major weights."""
    return SimpleNamespace(
        w13_weight=w13.transpose(1, 2).contiguous(),
        w2_weight=w2.transpose(1, 2).contiguous(),
        top_k=2,
        global_num_experts=4,
        activation=module.MoEActivation.SILU,
        renormalize=renormalize,
        scoring_func="softmax",
        routed_scaling_factor=scaling,
        apply_router_weight_on_input=False,
        use_grouped_topk=False,
        e_score_correction_bias=None,
        custom_routing_function=None,
    )


def _method(module: Any) -> Any:
    method = object.__new__(module.AscendUnquantizedFusedMoEMethod)
    torch.nn.Module.__init__(method)
    method.moe = SimpleNamespace(has_bias=False)
    return method


class _CPUVendor:
    """Simulate only the four vendor calls and the documented gather-index ABI."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.counts: torch.Tensor | None = None

    def npu_moe_init_routing_v2(
        self,
        x: torch.Tensor,
        expert_idx: torch.Tensor,
        *,
        scale: torch.Tensor | None = None,
        active_num: int,
        expert_num: int,
        expert_tokens_num_type: int,
        expert_tokens_num_flag: bool,
        active_expert_range: list[int],
        quant_mode: int,
        row_idx_type: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        self.calls.append("routing")
        assert expert_idx.dtype == torch.int32
        assert expert_idx.shape == (x.shape[0], 2)
        assert expert_num == 4 and active_num == x.shape[0] * 2
        assert scale is None and quant_mode == -1 and row_idx_type == 0
        assert expert_tokens_num_type == 1 and expert_tokens_num_flag
        assert active_expert_range == [0, 4]
        flat = expert_idx.flatten().long()
        order = flat.argsort(stable=True)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel())
        expanded = x.index_select(0, order // 2)
        counts = torch.bincount(flat, minlength=expert_num)
        assert counts.tolist() == [x.shape[0], 0, x.shape[0], 0]
        self.counts = counts
        # Default row_idx_type=0: original flat route -> sorted row.
        return expanded, inverse.to(torch.int32), counts.to(torch.int32), None

    def npu_grouped_matmul(
        self,
        *,
        x: list[torch.Tensor],
        weight: list[torch.Tensor],
        bias: Any,
        split_item: int,
        group_list_type: int,
        group_type: int,
        group_list: torch.Tensor,
    ) -> list[torch.Tensor]:
        self.calls.append("gmm")
        assert len(x) == len(weight) == 1 and bias is None
        assert split_item == 2 and group_list_type == 1 and group_type == 0
        assert group_list.dtype == torch.int64
        assert self.counts is not None
        torch.testing.assert_close(group_list, self.counts)
        values, weights = x[0], weight[0]
        assert values.shape[1] == weights.shape[1] and weights.shape[0] == 4
        outputs = []
        start = 0
        for expert, count in enumerate(group_list.tolist()):
            stop = start + count
            if count:
                outputs.append(values[start:stop] @ weights[expert])
            start = stop
        assert start == values.shape[0]
        return [torch.cat(outputs, dim=0)]

    def npu_swiglu(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        self.calls.append("swiglu")
        assert dim == -1
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up

    def npu_moe_token_unpermute(
        self,
        *,
        permuted_tokens: torch.Tensor,
        sorted_indices: torch.Tensor,
        probs: torch.Tensor,
    ) -> torch.Tensor:
        self.calls.append("unpermute")
        assert sorted_indices.dtype == torch.int32
        assert probs.dtype == permuted_tokens.dtype
        rows = permuted_tokens.index_select(0, sorted_indices.long())
        return (rows.view(*probs.shape, -1) * probs.unsqueeze(-1)).sum(dim=1)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
def test_selected_last_expert_preserves_requested_rows(
    moe_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vllm.forward_context as context

    from vllm_gr.platforms.npu.soc import ASCEND_950_SOC

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or torch.npu.get_soc_version() != ASCEND_950_SOC:
        pytest.skip("requires an Ascend 950 NPU")
    x, w13, w2, logits = _cpu_inputs(4096, torch.bfloat16)
    layer = _layer(moe_module, w13.npu(), w2.npu(), True, 1.25)
    x, logits = x.npu(), logits.npu()
    method = _method(moe_module)
    row = torch.tensor([0], device=x.device)
    entry = SimpleNamespace(final_experts=layer, capacity=x.shape[0], final_row=row)
    metadata = SimpleNamespace(graph_prefill=entry)
    forward = SimpleNamespace(attn_metadata={"attention": metadata})
    monkeypatch.setattr(context, "get_forward_context", lambda: forward)
    monkeypatch.setattr(context, "is_forward_context_available", lambda: True)
    with torch.inference_mode():
        assert moe_module._final_row(object(), x) is None
        assert moe_module._final_row(layer, x[:4095]) is None
        metadata.graph_prefill = None
        expected = method.apply_monolithic(layer, x, logits)
        metadata.graph_prefill = entry
        for end in (4095, 2046, 0):
            row.fill_(end)
            actual = method.apply_monolithic(layer, x, logits)
            assert torch.equal(actual[end], expected[end])
            assert torch.count_nonzero(actual) == torch.count_nonzero(expected[end])


def _assert_expert_accuracy(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # FP32 reference versus the FP16/BF16 grouped GEMM and fused expert path.
    # BF16 needs a larger rounding budget than FP16.
    if actual.dtype == torch.bfloat16:
        atol, rtol = 2e-3, 2e-2
    else:
        atol, rtol = 5e-4, 4e-3
    torch.testing.assert_close(actual.float().cpu(), expected, atol=atol, rtol=rtol)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_weight_postload_delegates_to_native_before_transposing(
    moe_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm.model_executor import custom_op

    _, w13, w2, _ = _cpu_inputs(1, torch.bfloat16)
    method = _method(moe_module)
    layer = _layer(moe_module, w13, w2, True, 1.0)
    layer.w13_weight = torch.nn.Parameter(w13.clone(), requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(w2.clone(), requires_grad=False)
    base = moe_module.AscendUnquantizedFusedMoEMethod.__bases__[0]
    assert custom_op.op_registry_oot[base.__name__] is moe_module.AscendUnquantizedFusedMoEMethod
    calls = []

    def native_postload(self: Any, loaded_layer: Any) -> None:
        calls.append(loaded_layer)
        torch.testing.assert_close(loaded_layer.w13_weight, w13)
        torch.testing.assert_close(loaded_layer.w2_weight, w2)

    monkeypatch.setattr(base, "process_weights_after_loading", native_postload)
    method.process_weights_after_loading(layer)
    assert calls == [layer]
    assert layer.w13_weight.is_contiguous() and layer.w2_weight.is_contiguous()
    torch.testing.assert_close(layer.w13_weight, w13.transpose(1, 2))
    torch.testing.assert_close(layer.w2_weight, w2.transpose(1, 2))


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("num_tokens", [1, 7])  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
@pytest.mark.parametrize("renormalize", [False, True])  # type: ignore[misc]
def test_expert_method_dispatch_contract_with_cpu_vendor(
    moe_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    dtype: torch.dtype,
    renormalize: bool,
) -> None:
    vendor = _CPUVendor()
    monkeypatch.setitem(sys.modules, "torch_npu", vendor)
    x, w13, w2, logits = _cpu_inputs(num_tokens, dtype)
    scaling = 1.25
    layer = _layer(moe_module, w13, w2, renormalize, scaling)
    method = _method(moe_module)
    actual = method.apply_monolithic(layer, x, logits)
    assert actual.shape == x.shape and actual.dtype == x.dtype
    assert vendor.calls == ["routing", "gmm", "swiglu", "gmm", "unpermute"]
    expected = _expert_reference(x, w13, w2, logits, renormalize=renormalize, scaling=scaling)
    _assert_expert_accuracy(actual, expected)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("num_tokens", [1, 7])  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
@pytest.mark.parametrize("renormalize", [False, True])  # type: ignore[misc]
def test_real_npu_expert_method_matches_independent_cpu_reference(
    moe_module: Any, num_tokens: int, dtype: torch.dtype, renormalize: bool
) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    device = torch.device("npu:0")
    x, w13, w2, logits = _cpu_inputs(num_tokens, dtype)
    scaling = 1.25
    layer = _layer(moe_module, w13.to(device), w2.to(device), renormalize, scaling)
    method = _method(moe_module)
    with torch.inference_mode():
        actual = method.apply_monolithic(layer, x.to(device), logits.to(device))
    assert actual.device.type == "npu" and actual.shape == x.shape and actual.dtype == dtype
    expected = _expert_reference(x, w13, w2, logits, renormalize=renormalize, scaling=scaling)
    _assert_expert_accuracy(actual, expected)
