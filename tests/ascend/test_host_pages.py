# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check the host wire layout independently of process-local KV page IDs."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from vllm_ascend_native.attention.host_pages import HostPages
from vllm_ascend_native.attention.kv_cache import PagedKVCache


def _cache(device: str, dtype: torch.dtype) -> PagedKVCache:
    cache = PagedKVCache.__new__(PagedKVCache)
    cache.num_blocks = 8  # Zero is null and page 8 is private graph scratch.
    cache.device = torch.device(device)
    cache.block_size = 128
    cache.caches = {
        name: torch.zeros((2, 9, 128, 1, 128), dtype=dtype, device=device)
        for name in ("layer.2", "layer.10")
    }
    return cache


def _cpu_slot(cache: PagedKVCache, capacity: int) -> HostPages:
    # Exercise the production copy path on CPU without requiring pinned memory.
    slot = HostPages.__new__(HostPages)
    slot.capacity = capacity
    slot._num_blocks = cache.num_blocks
    slot._planes = tuple(p for t in cache.caches.values() for p in t.unbind(0))
    first = slot._planes[0]
    slot.page_bytes = first[0].nbytes * len(slot._planes)
    slot.tensor = torch.empty(capacity * slot.page_bytes, dtype=torch.uint8)
    slot._scratch = first.new_empty((capacity, *first.shape[1:]))
    slot._failed = False
    return slot


def _round_trip(device: str, dtype: torch.dtype, source: list[int], target: list[int]) -> None:
    a = _cache(device, dtype)
    b = _cache(device, dtype)
    factory = _cpu_slot if device == "cpu" else HostPages
    writer = factory(a, 5)
    reader = factory(b, 4)
    gen = torch.Generator().manual_seed(7)
    reference = []
    for layer in a.caches.values():
        bits = torch.randint(-32768, 32768, layer.shape, dtype=torch.int16, generator=gen)
        layer.copy_(bits.view(dtype))
        reference.append(bits[:, source])
    expected = torch.stack(reference).view(torch.uint8).flatten()
    size = len(source) * writer.page_bytes
    writer.tensor.fill_(33)
    writer.save(source)
    assert torch.equal(writer.tensor[:size], expected)
    assert writer.tensor[size:].eq(33).all()

    # Only the valid payload is transmitted. The reader has never called save.
    reader.tensor[:size].copy_(writer.tensor[:size])
    reader.restore(target)
    for layer, pages in zip(b.caches.values(), reference, strict=True):
        restored = torch.zeros(layer.shape, dtype=torch.int16)
        restored[:, target] = pages
        assert torch.equal(layer.cpu().view(torch.int16), restored)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("source,target", [([1, 2, 3], [6, 1, 4]), ([3, 7, 5], [2, 3, 4])])  # type: ignore[misc]
def test_wire_layout_and_guards(source: list[int], target: list[int]) -> None:
    with patch.object(torch, "npu", create=True) as npu:
        _round_trip("cpu", torch.bfloat16, source, target)
        assert npu.current_stream.return_value.synchronize.call_count == 2


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_reject_invalid_plans_before_copy() -> None:
    cache = _cache("cpu", torch.float16)
    slot = _cpu_slot(cache, 3)
    for ids in ([], [0], [1, 8], [-1], [2, 2], [True], [1, 2, 3, 4]):
        with pytest.raises(ValueError, match="distinct"):
            slot.restore(ids)
    with pytest.raises(ValueError, match="capacity"):
        HostPages(cache, cache.num_blocks)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_sync_failure_quarantines_slot() -> None:
    slot = _cpu_slot(_cache("cpu", torch.float16), 3)
    with patch.object(torch, "npu", create=True) as npu:
        stream = npu.current_stream.return_value
        stream.synchronize.side_effect = [RuntimeError("sync failed"), None]
        with pytest.raises(RuntimeError, match="sync failed"):
            slot.save([1, 2])
        assert stream.synchronize.call_count == 2
        with pytest.raises(RuntimeError, match="reuse"):
            slot.restore([1, 2])


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
def test_npu_independent_slots(dtype: torch.dtype) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    _round_trip("npu:0", dtype, [1, 2, 3], [3, 7, 1])
    _round_trip("npu:0", dtype, [4, 7, 2], [2, 3, 4])
