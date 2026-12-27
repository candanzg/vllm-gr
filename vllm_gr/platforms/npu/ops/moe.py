# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Single-rank eager Qwen3 MoE expert execution on Ascend."""

from __future__ import annotations

import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)


def _final_row(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Select only the requested row in the last MoE of a single-sequence TND graph."""
    if x.shape[0] < 4096 or x.device.type != "npu" or x.dtype != torch.bfloat16:
        return None
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return None
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict) or not metadata:
        return None
    entry = getattr(next(iter(metadata.values())), "graph_prefill", None)
    if entry is None or getattr(entry, "final_experts", None) is not layer:
        return None
    if entry.capacity != x.shape[0]:
        return None
    return entry.final_row


@UnquantizedFusedMoEMethod.register_oot
class AscendUnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
    """Keep the native expert weights and use the Ascend local expert ABI."""

    @property
    def is_monolithic(self) -> bool:
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if (
            layer.activation is not MoEActivation.SILU
            or layer.scoring_func != "softmax"
            or layer.use_grouped_topk
            or layer.e_score_correction_bias is not None
            or layer.custom_routing_function is not None
            or layer.apply_router_weight_on_input
            or self.moe.has_bias
        ):
            raise NotImplementedError(
                "Ascend unquantized MoE supports bias-free Qwen3-style "
                "softmax routing and SiLU gated experts"
            )
        super().process_weights_after_loading(layer)
        # The vLLM checkpoint loader writes [E, 2I, H] and [E, H, I].
        # Ascend grouped matmul consumes [E, H, 2I] and [E, I, H].
        layer.w13_weight.data = layer.w13_weight.data.transpose(1, 2).contiguous()
        layer.w2_weight.data = layer.w2_weight.data.transpose(1, 2).contiguous()

    def apply_monolithic(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        import torch_npu

        hidden = x.reshape(-1, x.shape[-1])
        logits = router_logits.reshape(-1, router_logits.shape[-1])
        row = _final_row(layer, hidden)
        if row is not None:
            hidden = hidden.index_select(0, row)
            logits = logits.index_select(0, row)
        scores = logits.float().softmax(dim=-1)
        topk_weights, topk_ids = scores.topk(layer.top_k, dim=-1)
        if layer.renormalize:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        topk_weights = topk_weights * layer.routed_scaling_factor
        topk_ids = topk_ids.to(torch.int32)

        num_experts = layer.global_num_experts
        routed, expanded_row_idx, expert_tokens, _ = torch_npu.npu_moe_init_routing_v2(
            hidden,
            topk_ids,
            scale=None,
            active_num=hidden.shape[0] * layer.top_k,
            expert_num=num_experts,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[0, num_experts],
            quant_mode=-1,
        )
        # Count-mode group list includes experts with zero routed tokens.
        counts = expert_tokens.to(torch.int64)
        gate_up = torch_npu.npu_grouped_matmul(
            x=[routed],
            weight=[layer.w13_weight],
            bias=None,
            split_item=2,
            group_list_type=1,
            group_type=0,
            group_list=counts,
        )[0]
        activated = torch_npu.npu_swiglu(gate_up)
        down = torch_npu.npu_grouped_matmul(
            x=[activated],
            weight=[layer.w2_weight],
            bias=None,
            split_item=2,
            group_list_type=1,
            group_type=0,
            group_list=counts,
        )[0]
        combined = torch_npu.npu_moe_token_unpermute(
            permuted_tokens=down,
            sorted_indices=expanded_row_idx.abs(),
            probs=topk_weights.to(down.dtype),
        )
        if row is not None:
            # The native decoder adds a full-size residual. Non-logit rows are
            # unobserved after this point, but the graph still needs its shape.
            output = x.new_zeros((x.numel() // x.shape[-1], x.shape[-1]))
            return output.index_copy_(0, row, combined).reshape(x.shape)
        return combined.reshape(x.shape)
