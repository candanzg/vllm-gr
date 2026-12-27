# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import pytest
import torch


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "reason", ["valid", "fanout", "epsilon", "stride", "geometry", "dtype"]
)
def test_match_only_supported_projection(reason: str) -> None:
    from vllm_gr.platforms.npu import qkv_fusion  # noqa: F401
    from vllm_gr.platforms.npu.ops.qkv_projection import fuse_projection

    graph = torch.fx.Graph()
    x, w, qw, kw, cache, pos = (graph.placeholder(s) for s in ("x", "w", "qw", "kw", "c", "p"))
    dtype = torch.half if reason == "dtype" else torch.bfloat16
    width = 4096 if reason == "geometry" else 2048
    x.meta["val"] = torch.empty(4096, width, device="meta", dtype=dtype)
    weight = torch.empty(5120, width, device="meta", dtype=dtype)
    if reason == "stride":
        weight = weight.t().contiguous().t()
    w.meta["val"] = weight
    trans = graph.call_function(torch.ops.aten.t.default, (w,))
    mm = graph.call_function(torch.ops.aten.matmul.default, (x, trans))
    eps = 1e-4 if reason == "epsilon" else 1e-6
    op = torch.ops.vllm.gr_ascend_qkv_rmsnorm_rope.default
    node = graph.call_function(op, (mm, qw, kw, cache, pos, 4096, 512, eps))
    graph.output((node, mm) if reason == "fanout" else node)
    assert fuse_projection(graph) == int(reason == "valid")
    graph.lint()
    if reason == "valid":
        assert node.target == torch.ops.vllm.gr_ascend_project_qkv_950.default
        assert node.args == (x, w, qw, kw, cache, pos, 4096, 512, eps)
        assert not any(n.target == torch.ops.aten.matmul.default for n in graph.nodes)
    else:
        assert node.target == op and node.args[0] == mm


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_projection_fake_shapes() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    from vllm_gr.platforms.npu.ops import qkv_projection  # noqa: F401

    with FakeTensorMode():
        x = torch.empty((8192, 2048), dtype=torch.bfloat16)
        w = x.new_empty((5120, 2048))
        qw = x.new_empty(128)
        cache = x.new_empty((16384, 128))
        pos = torch.empty((8192,), dtype=torch.long)
        out = torch.ops.vllm.gr_ascend_project_qkv_950(x, w, qw, qw, cache, pos, 4096, 512, 1e-6)
        assert [tuple(t.shape) for t in out] == [(8192, 4096), (8192, 512), (8192, 512)]
        assert all(t.dtype == x.dtype and t.device == x.device for t in out)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("rows", [128, 4096, 8192, 10240])  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_projection_matches_graph_replay(rows: int) -> None:
    from vllm_gr.platforms.npu.ops.qkv_kernel import fused_qkv_rmsnorm_rope
    from vllm_gr.platforms.npu.ops.qkv_projection import _matches, projection_key

    if rows >= 4096 and not projection_key():
        pytest.skip("Optional Ascend 950DT projection is unavailable")
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        x = torch.randn((rows, 2048), device="npu", dtype=torch.bfloat16)
        w = x.new_empty((5120, 2048)).normal_(0, 0.02)
        qw, kw = x.new_empty(128).normal_(), x.new_empty(128).normal_()
        phase = torch.randn(16384, 64, device="npu")
        cache = torch.cat((phase.cos(), phase.sin()), -1).to(x.dtype)
        pos = torch.arange(rows, device="npu")
        args = (qw, kw, cache, pos, 4096, 512, 1e-6)
        assert _matches(x, w, *args) == (rows >= 4096)
        op = torch.ops.vllm.gr_ascend_project_qkv_950.default
        op(x, w, *args)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            got = op(x, w, *args)
        for scale in (0.01, 1.0, 32.0):
            x.normal_(0, scale)
            pos.random_(0, len(cache))
            pos[-5:] = 0
            graph.replay()
            ref = fused_qkv_rmsnorm_rope(x @ w.t(), *args)
            stream.synchronize()
            for actual, expected in zip(got, ref):
                assert torch.equal(actual, expected)
