# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Optional 950DT Qwen3 projection with QK RMSNorm and NeoX rotary.

Build in this directory using CANN 9.3.0.P036 and the ops-tensor revision
031f3a635ff42dfc3da1801152f8356395cbf3b1 referenced by ops-transformer.
Use a private checkout. Only a sibling DSO explicitly built here enables
the pass. No compilation or installation takes place during inference.

    bisheng -shared -fPIC -O2 -std=c++17 --npu-arch=dav-3510 qkv_projection_950.asc \
      -I"$ASCEND_HOME_PATH/include" -I"$OPS_TENSOR/include" \
      -L"$ASCEND_HOME_PATH/lib64" -lascendcl -o _qkv_projection_950.so
"""

import ctypes
import hashlib
from functools import lru_cache
from pathlib import Path

import torch
from vllm.utils.torch_utils import direct_register_custom_op

_LIBRARY = Path(__file__).with_name("_qkv_projection_950.so")


@lru_cache(maxsize=1)
def projection_key() -> str:
    """Bind the compiled graph to the implementation and opted-in device."""
    if not _LIBRARY.is_file() or _LIBRARY.is_symlink():
        return ""
    import torch_npu

    if (
        torch.npu.get_device_name(torch.npu.current_device()) != "Ascend950DT_9574"
        or torch_npu.__version__.split("+")[0] != "2.14.0"
    ):
        return ""
    return hashlib.sha256(Path(__file__).read_bytes() + _LIBRARY.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def _launcher():
    lib = ctypes.CDLL(str(_LIBRARY))
    launch = lib.gr_qkv_project_950_v1
    launch.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int]
    launch.restype = ctypes.c_int
    return launch


def _matches(x, weight, qw, kw, cache, positions, q_size, kv_size, eps) -> bool:
    import torch_npu

    rows = x.shape[0]
    return (
        rows in (4096, 8192, 10240)
        and (q_size, kv_size, eps) == (4096, 512, 1e-6)
        and x.shape == (rows, 2048)
        and weight.shape == (5120, 2048)
        and qw.shape == kw.shape == (128,)
        and cache.ndim == 2
        and cache.shape[1] == 128
        and positions.shape == (rows,)
        and positions.dtype == torch.long
        and positions.device == x.device
        and positions.is_contiguous()
        and x.device.index == torch.npu.current_device()
        and all(
            t.dtype == torch.bfloat16
            and t.device == x.device
            and t.is_contiguous()
            and str(torch_npu.get_npu_format(t)) == "ND"
            for t in (x, weight, qw, kw, cache)
        )
        and bool(projection_key())
    )


def _project_qkv(
    x: torch.Tensor,
    weight: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cache: torch.Tensor,
    positions: torch.Tensor,
    q_size: int,
    kv_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not _matches(x, weight, qw, kw, cache, positions, q_size, kv_size, eps):
        # The same symbolic graph serves decode and unsupported prefill buckets.
        from .qkv_kernel import fused_qkv_rmsnorm_rope

        return fused_qkv_rmsnorm_rope(
            torch.matmul(x, weight.t()), qw, kw, cache, positions, q_size, kv_size, eps
        )

    rows = x.shape[0]
    coeff = cache.index_select(0, positions)
    q, k, v = (x.new_empty((rows, width)) for width in (q_size, kv_size, kv_size))
    stream = torch.npu.current_stream(x.device).npu_stream
    args = (x, weight, q, k, v, qw, kw, coeff)
    if _launcher()(stream, *(t.data_ptr() for t in args), rows) != 0:
        raise RuntimeError("Ascend 950DT QKV projection rejected its input")
    return q, k, v


def _project_qkv_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cache: torch.Tensor,
    positions: torch.Tensor,
    q_size: int,
    kv_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        x.new_empty((x.shape[0], q_size)),
        x.new_empty((x.shape[0], kv_size)),
        x.new_empty((x.shape[0], kv_size)),
    )


direct_register_custom_op(
    op_name="gr_ascend_project_qkv_950",
    op_func=_project_qkv,
    fake_impl=_project_qkv_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def fuse_projection(graph: torch.fx.Graph) -> int:
    """Fold only a single-use linear projection into an already matched QKV op."""
    count = 0
    for node in list(graph.nodes):
        if (
            node.target != torch.ops.vllm.gr_ascend_qkv_rmsnorm_rope.default
            or node.kwargs
            or len(node.args) != 8
            or node.args[-3:] != (4096, 512, 1e-6)
        ):
            continue
        mm = node.args[0]
        if (
            not isinstance(mm, torch.fx.Node)
            or mm.target != torch.ops.aten.matmul.default
            or len(mm.users) != 1
            or len(mm.args) != 2
            or mm.kwargs
        ):
            continue
        x, transpose = mm.args
        if (
            not isinstance(transpose, torch.fx.Node)
            or transpose.target != torch.ops.aten.t.default
            or len(transpose.args) != 1
            or transpose.kwargs
        ):
            continue
        weight = transpose.args[0]
        if not all(isinstance(t, torch.fx.Node) and "val" in t.meta for t in (x, weight)):
            continue
        a, b = x.meta["val"], weight.meta["val"]
        if not (
            a.ndim == 2
            and a.shape[1] == 2048
            and b.shape == (5120, 2048)
            and a.dtype == b.dtype == torch.bfloat16
            and a.is_contiguous()
            and b.is_contiguous()
        ):
            continue
        node.target = torch.ops.vllm.gr_ascend_project_qkv_950.default
        node.args = (x, weight, *node.args[1:])
        graph.erase_node(mm)
        if not transpose.users:
            graph.erase_node(transpose)
        count += 1
    if count:
        graph.lint()
    return count
