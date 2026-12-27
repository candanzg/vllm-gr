# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import hashlib
import logging
from pathlib import Path

import torch
import torch._inductor.pattern_matcher as pm
from torch._inductor.pattern_matcher import PatternMatcherPass
from vllm.compilation.passes.inductor_pass import enable_fake_mode
from vllm.compilation.passes.vllm_inductor_pass import VllmInductorPass
from vllm.config import get_layers_from_vllm_config
from vllm.model_executor.layers.attention import Attention
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_gr.models import model_features
from vllm_gr.platforms.npu.ops.qkv_projection import fuse_projection, projection_key
from vllm_gr.platforms.npu.soc import ASCEND_950_SOC


def _neox_rope(
    positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor, cache: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch_npu

    # The same FX fragment serves prefill and decode. Pick at ACL capture
    # time, when the row count is concrete, without guarding a symbolic size.
    rows = positions.numel()
    if rows < 4096 or query.shape[0] != rows or key.shape[0] != rows:
        return torch_npu.npu_mrope(positions, query, key, cache, 128, mrope_section=[0, 0, 0])

    # Gather one cache row per token and broadcast across heads. Cache
    # columns contain half-width cosine followed by half-width sine.
    cos, sin = cache.index_select(0, positions).chunk(2, dim=-1)
    cos = torch.cat((cos, cos), dim=-1).view(1, rows, 1, 128)
    sin = torch.cat((sin, sin), dim=-1).view(1, rows, 1, 128)
    q = torch_npu.npu_rotary_mul(query.view(1, rows, 32, 128), cos, sin)
    k = torch_npu.npu_rotary_mul(key.view(1, rows, 4, 128), cos, sin)
    return q.view_as(query), k.view_as(key)


def _neox_rope_fake(
    positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor, cache: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(query), torch.empty_like(key)


direct_register_custom_op(
    op_name="gr_ascend_neox_rope",
    op_func=_neox_rope,
    fake_impl=_neox_rope_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def _fused_qkv(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_size: int,
    kv_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Import the Ascend Triton backend only when the actual NPU op executes;
    # host/FakeTensor reflection does not initialize an accelerator.
    from .ops.qkv_kernel import fused_qkv_rmsnorm_rope

    return fused_qkv_rmsnorm_rope(
        qkv, q_weight, k_weight, cos_sin_cache, positions, q_size, kv_size, eps
    )


def _fused_qkv_fake(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_size: int,
    kv_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = qkv.shape[0]
    return (
        qkv.new_empty((tokens, q_size)),
        qkv.new_empty((tokens, kv_size)),
        qkv.new_empty((tokens, kv_size)),
    )


direct_register_custom_op(
    op_name="gr_ascend_qkv_rmsnorm_rope",
    op_func=_fused_qkv,
    fake_impl=_fused_qkv_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


# This follows the observed npugraph_ex post-grad FX chain, not a guessed
# public-model pattern: split -> reshape -> npu_rms_norm -> two reshapes
# -> npu_mrope (NeoX default) -> q/k getitems, plus the original V split.

logger = logging.getLogger(__name__)


def _trace_qkv_pattern(*args, **kwargs):
    gm = pm.fwd_only(*args, **kwargs, run_functional_passes=False)
    gm.graph.eliminate_dead_code()
    # npugraph_ex performs its view_to_reshape normalization before the
    # custom post-grad pass. Match exactly that emitted ATen representation.
    for node in gm.graph.nodes:
        if node.target == torch.ops.aten.view.default:
            node.target = torch.ops.aten.reshape.default
    gm.recompile()
    return gm


def register_qkv_pattern(patterns, q_size, kv_size, eps, dtype, device, *, explicit_heads=False):
    # Qwen3 MoE can emit the head counts as constants even with symbolic
    # token counts. Match that graph without changing the original -1 form.
    q_heads = q_size // 128 if explicit_heads else -1
    k_heads = kv_size // 128 if explicit_heads else -1

    def pattern(qkv, q_weight, k_weight, cos_sin_cache, positions):
        try:
            q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
        except ValueError as error:
            # PyTorch treats RuntimeError as a retrace mismatch.
            raise RuntimeError from error
        tokens = qkv.shape[0]

        def norm(x, weight):
            if eps == 1e-6:
                # The observed npu_rms_norm graph elides its default epsilon.
                return torch.ops.npu.npu_rms_norm.default(x, weight)[0]
            return torch.ops.npu.npu_rms_norm.default(x, weight, eps)[0]

        q_norm = norm(q.view(tokens, q_heads, 128), q_weight).reshape(tokens, q_size)
        k_norm = norm(k.view(tokens, k_heads, 128), k_weight).reshape(tokens, kv_size)
        q_rot, k_rot = torch.ops.npu.npu_mrope.default(
            positions,
            q_norm.reshape(tokens, -1),
            k_norm.reshape(tokens, -1),
            cos_sin_cache,
            128,
            mrope_section=[0, 0, 0],
        )
        # Actual post-grad graph goes straight from mrope getitems to
        # Attention's downstream reshape; there is no extra clone/view here.
        return q_rot, k_rot, v

    def replacement(qkv, q_weight, k_weight, cos_sin_cache, positions):
        return torch.ops.vllm.gr_ascend_qkv_rmsnorm_rope.default(
            qkv, q_weight, k_weight, cos_sin_cache, positions, q_size, kv_size, eps
        )

    def layout_check(match):
        # Inductor's pattern language can abstract scalar/list/string arguments.
        # Validate the actual operator semantics before fusing, not only shape.
        rope = next(n for n in match.nodes if n.target == torch.ops.npu.npu_mrope.default)
        if (
            rope.args[4] != 128
            or tuple(rope.kwargs.get("mrope_section", ())) != (0, 0, 0)
            or rope.kwargs.get("rotary_mode", "half") != "half"
            or rope.kwargs.get("cache_mode", "default") != "default"
        ):
            return False
        norms = [n for n in match.nodes if n.target == torch.ops.npu.npu_rms_norm.default]
        if any(
            (n.args[2] if len(n.args) > 2 else n.kwargs.get("epsilon", 1e-6)) != eps for n in norms
        ):
            return False
        split = next(n for n in match.nodes if n.target == torch.ops.aten.split_with_sizes.default)
        if tuple(split.args[1]) != (q_size, kv_size, kv_size) or (
            split.args[2] if len(split.args) > 2 else split.kwargs.get("dim", 0)
        ) not in (-1, 1):
            return False
        qkv, qw, kw, cache, positions = (
            match.kwargs[name].meta["val"]
            for name in ("qkv", "q_weight", "k_weight", "cos_sin_cache", "positions")
        )
        # The SIMD kernel needs a packed contiguous QKV and full 128-wide
        # cache. Unsupported patterns continue to the existing fast native
        # npu_rms_norm/npu_mrope implementation without any runtime dispatch.
        return (
            qkv.ndim == 2
            and qkv.shape[1] == q_size + 2 * kv_size
            and qkv.is_contiguous()
            and qkv.dtype == dtype
            and qw.shape == kw.shape == (128,)
            and qw.dtype == kw.dtype == cache.dtype == dtype
            and qw.is_contiguous()
            and kw.is_contiguous()
            and cache.ndim == 2
            and cache.shape[1] == 128
            and cache.is_contiguous()
            and positions.ndim == 1
            and positions.dtype == torch.int64
            and positions.is_contiguous()
        )

    inputs = [
        torch.empty((5, q_size + 2 * kv_size), device=device, dtype=dtype),
        torch.empty((128,), device=device, dtype=dtype),
        torch.empty((128,), device=device, dtype=dtype),
        torch.empty((1024, 128), device=device, dtype=dtype),
        torch.empty((5,), device=device, dtype=torch.int64),
    ]
    pm.register_replacement(
        pattern, replacement, inputs, _trace_qkv_pattern, patterns, extra_check=layout_check
    )


def apply_qkv_patterns(patterns, graph):
    count = patterns.apply(graph)
    if count:
        # The replacement consumes the norm's detached weights, which can be
        # defined later than the original split node in the FX graph.
        pm.stable_topological_sort(graph)
    return count


def _lower_unfused_rope(graph: torch.fx.Graph) -> None:
    """Specialize only full-head NeoX nodes left over after QKV fusion."""
    for node in graph.nodes:
        if (
            node.target != torch.ops.npu.npu_mrope.default
            or len(node.args) != 5
            or node.args[4] != 128
            or tuple(node.kwargs.get("mrope_section", ())) != (0, 0, 0)
            or node.kwargs.get("rotary_mode", "half") != "half"
            or node.kwargs.get("cache_mode", "default") != "default"
            or node.kwargs.keys() - {"mrope_section", "rotary_mode", "cache_mode"}
        ):
            continue
        inputs = node.args[:4]
        if not all(isinstance(x, torch.fx.Node) and "val" in x.meta for x in inputs):
            continue
        positions, query, key, cache = (x.meta["val"] for x in inputs)
        if (
            positions.ndim == 1
            and positions.dtype == torch.int64
            and query.ndim == key.ndim == cache.ndim == 2
            and query.shape[1] == 4096
            and key.shape[1] == 512
            and cache.shape[1] == 128
            and query.dtype == key.dtype == cache.dtype == torch.bfloat16
            and query.is_contiguous()
            and key.is_contiguous()
        ):
            node.target = torch.ops.vllm.gr_ascend_neox_rope.default
            node.args = inputs
            node.kwargs = {}


class QkNormRopeFusionPass(VllmInductorPass):
    """Fuse the supported Qwen3 full-head NeoX attention input preparation."""

    use_neox_rope = False
    projection_hash = ""

    @enable_fake_mode
    def __init__(self, config):
        super().__init__(config)
        self.patterns = PatternMatcherPass(pass_name="gr_ascend_qk_norm_rope")
        self.geometries: tuple[tuple[int, int], ...] = ()
        self.eps = None
        model = config.model_config
        dtype = model.dtype
        if (
            dtype not in (torch.bfloat16, torch.float16)
            or not model_features(model.hf_text_config.model_type).fused_qkv
        ):
            return
        self.geometries = tuple(
            sorted(
                {
                    (layer.num_heads * 128, layer.num_kv_heads * 128)
                    for layer in get_layers_from_vllm_config(config, Attention).values()
                    if layer.head_size == 128
                }
            )
        )
        self.eps = float(config.model_config.hf_text_config.rms_norm_eps)
        self.use_neox_rope = (
            dtype == torch.bfloat16
            and (4096, 512) in self.geometries
            and torch.npu.get_soc_version() == ASCEND_950_SOC
        )
        if (
            self.use_neox_rope
            and model.hf_text_config.model_type == "qwen3_moe"
            and self.eps == 1e-6
        ):
            self.projection_hash = projection_key()
        for q_size, kv_size in self.geometries:
            register_qkv_pattern(
                self.patterns, q_size, kv_size, self.eps, dtype, config.device_config.device
            )
            if self.use_neox_rope and (q_size, kv_size) == (4096, 512):
                register_qkv_pattern(
                    self.patterns,
                    q_size,
                    kv_size,
                    self.eps,
                    dtype,
                    config.device_config.device,
                    explicit_heads=True,
                )

    def __call__(self, graph):
        self.matched_count = apply_qkv_patterns(self.patterns, graph)
        if self.matched_count and self.projection_hash:
            logger.info("Fused %d Ascend 950DT QKV projections", fuse_projection(graph))
        if self.use_neox_rope:
            _lower_unfused_rope(graph)
        if self.matched_count:
            # A matched compiled graph must use the actual Ascend kernel.
            # Import its CANN Triton extensions before codegen/cache save.
            try:
                from .ops.qkv_kernel import fused_qkv_rmsnorm_rope  # noqa: F401
            except ImportError as error:
                raise RuntimeError(
                    "Ascend QKV fusion requires Triton-Ascend with CANN extensions"
                ) from error
            logger.info("Fused %d Ascend QKV+QK RMSNorm+RoPE patterns", self.matched_count)

    def uuid(self):
        kernel_sha = hashlib.sha256(
            (Path(__file__).parent / "ops/qkv_kernel.py").read_bytes()
        ).hexdigest()
        return self.hash_source(
            self,
            register_qkv_pattern,
            _trace_qkv_pattern,
            apply_qkv_patterns,
            _fused_qkv,
            _fused_qkv_fake,
            _lower_unfused_rope,
            _neox_rope,
            _neox_rope_fake,
            repr(self.use_neox_rope),
            repr(self.projection_hash),
            repr(self.geometries),
            repr(self.eps),
            kernel_sha,
        )
