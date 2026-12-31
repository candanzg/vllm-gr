# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check CUDA KV transfers against the native vLLM cache allocator."""

from unittest.mock import patch

import pytest
import torch

from vllm_gr.v1.worker.cuda.host_pages import CudaHostPages

pytestmark = [
    pytest.mark.gpu_test,
    pytest.mark.l2,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]


def _pool(dtype: torch.dtype, size: int, blocks: int) -> dict[str, torch.Tensor]:
    from vllm.config import CacheConfig, VllmConfig
    from vllm.v1.attention.backends.utils import record_kv_cache_layout
    from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.worker.utils import allocate_kv_cache

    layout = KVCacheLayout.LBNHC
    spec = AttentionSpec(block_size=size, num_kv_heads=2, head_size=128, dtype=dtype)
    config = VllmConfig(cache_config=CacheConfig(block_size=size))
    record_kv_cache_layout(config.cache_config, layout.name)
    layers = {name: FullAttentionManager.layer_config(spec) for name in ("l2", "l10", "l11")}
    group = KVCacheGroup.from_layers(layers)
    plan = get_kv_cache_config_from_groups(config, [group], num_blocks=blocks)
    assert plan.num_blocks == blocks
    pool: dict[str, torch.Tensor] = allocate_kv_cache(plan, torch.device("cuda"), layout)
    return {name: pool[name] for name in layers}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
@pytest.mark.parametrize("size", [16, 64, 128])  # type: ignore[misc]
def test_native_page_round_trip(dtype: torch.dtype, size: int) -> None:
    src = _pool(dtype, size, 9)
    dst = _pool(dtype, size, 10)
    writer = CudaHostPages(src, num_blocks=9, block_size=size, capacity=5)
    reader = CudaHostPages(dst, num_blocks=10, block_size=size, capacity=4)
    assert writer.tensor.is_pinned() and reader.tensor.is_pinned()
    assert reader.page_bytes == writer.page_bytes == 3 * size * 2 * 256 * 2
    gen = torch.Generator().manual_seed(7)
    bits = torch.randint(-32768, 32768, (3, 9, size, 2, 256), dtype=torch.int16, generator=gen)
    producer = torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    for source, target in [([1, 2, 3], [9, 3, 7]), ([8, 3, 5], [2, 3, 4]), ([4], [6])]:
        writer.tensor.fill_(33)
        with torch.cuda.stream(producer):
            for i, layer in enumerate(src.values()):
                layer.transpose(1, 2).copy_(bits[i].view(dtype), non_blocking=True)
            writer.save(source)
        nbytes = len(source) * writer.page_bytes
        assert torch.equal(writer.tensor[:nbytes], bits[:, source].view(torch.uint8).flatten())
        assert writer.tensor[nbytes:].eq(33).all()

        reader.tensor[:nbytes].copy_(writer.tensor[:nbytes])
        for layer in dst.values():
            layer.fill_(-3)
        reader.restore(target)
        for i, layer in enumerate(dst.values()):
            expected = torch.full((10, size, 2, 256), -3, dtype=dtype).view(torch.int16)
            expected[target] = bits[i, source]
            assert torch.equal(layer.transpose(1, 2).cpu().view(torch.int16), expected)


def test_reject_unsafe_pages_and_layouts() -> None:
    pool = _pool(torch.bfloat16, 16, 6)
    slot = CudaHostPages(pool, num_blocks=6, block_size=16, capacity=3)
    for ids in ([], [0], [-1], [6], [1, 1], [True], [1, 2, 3, 4]):
        with pytest.raises(ValueError, match="distinct"):
            slot.restore(ids)
    with pytest.raises(ValueError, match="Overlapping"):
        CudaHostPages({**pool, "alias": pool["l2"]}, num_blocks=6, block_size=16, capacity=3)
    with pytest.raises(ValueError, match="LBNHC"):
        CudaHostPages(pool, num_blocks=6, block_size=32, capacity=3)
    with pytest.raises(ValueError, match="LBNHC"):
        CudaHostPages({"a": pool["l2"].contiguous()}, num_blocks=6, block_size=16, capacity=3)


def test_partial_failure_disables_slot() -> None:
    from vllm.v1.simple_kv_offload import cuda_mem_ops

    slot = CudaHostPages(_pool(torch.float16, 16, 6), num_blocks=6, block_size=16, capacity=3)
    original = cuda_mem_ops.copy_blocks

    def fail_after_submit(src: list[int], dst: list[int], params: object) -> None:
        original(src, dst, params)
        raise RuntimeError("interrupted")

    with patch.object(cuda_mem_ops, "copy_blocks", fail_after_submit):
        with pytest.raises(RuntimeError, match="interrupted"):
            slot.save([1, 2])
    with pytest.raises(RuntimeError, match="reuse"):
        slot.restore([3, 4])
