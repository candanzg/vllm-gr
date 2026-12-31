# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Synchronous staging of complete native CUDA prompt blocks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch


class CudaHostPages:
    """One single-owner pinned slot for a single LBNHC KV group.

    Pass the group's native layer views in model order and its scheduler
    geometry. Keep the allocation and page leases alive and unchanged until
    the call returns. The current stream must depend on all prior page users.
    This adapter runs outside graph capture. The caller owns prefix selection,
    identity checks and publication, including validation of the payload size.

    Only tensor[:n * page_bytes] is valid for n blocks. Its byte order is
    [layer, logical block, token, head, K followed by V]. Neither physical
    block numbers nor unused capacity are part of the payload.
    """

    def __init__(
        self,
        caches: Mapping[str, torch.Tensor],
        *,
        num_blocks: int,
        block_size: int,
        capacity: int,
    ) -> None:
        if (
            type(num_blocks) is not int
            or type(block_size) is not int
            or block_size <= 0
            or block_size % 16
            or type(capacity) is not int
            or not 0 < capacity < num_blocks
            or not caches
        ):
            raise ValueError("Invalid cache geometry or host slot capacity")

        # vLLM exposes [block, head, token, K+V]. A dense token-major
        # physical block can be copied without reshaping or gathering KV.
        layers = dict(caches)
        first = next(iter(layers.values()))
        if (
            first.device.type != "cuda"
            or first.dtype not in (torch.float16, torch.bfloat16)
            or first.ndim != 4
            or first.size(0) != num_blocks
            or first.size(1) < 1
            or first.size(2) != block_size
            or first.size(3) < 2
            or first.size(3) % 2
            or any(
                layer.device != first.device
                or layer.dtype != first.dtype
                or layer.shape != first.shape
                or not layer.transpose(1, 2).is_contiguous()
                for layer in layers.values()
            )
        ):
            raise ValueError("Expected homogeneous CUDA LBNHC pages with unsplit blocks")
        # Separate layers can be views of a single native allocation.
        starts = sorted(layer.data_ptr() for layer in layers.values())
        if any(b - a < first.nbytes for a, b in zip(starts, starts[1:])):
            raise ValueError("Overlapping KV layer storage")

        self._layers = layers
        self._num_blocks = num_blocks
        self._device = first.device
        self.capacity = capacity
        self.page_bytes = first.stride(0) * first.element_size() * len(layers)
        with torch.accelerator.device_index(self._device.index):
            self._stream = torch.cuda.Stream(device=self._device)
            self.tensor = torch.empty(
                capacity * self.page_bytes, dtype=torch.uint8, device="cpu", pin_memory=True
            )
        self._failed = False

    def save(self, ids: Sequence[int]) -> None:
        """Export leased device pages in prompt order."""
        self._move(list(ids), save=True)

    def restore(self, ids: Sequence[int]) -> None:
        """Import a validated host payload into leased destination pages."""
        self._move(list(ids), save=False)

    def _move(self, ids: list[int], *, save: bool) -> None:
        if self._failed:
            raise RuntimeError("Cannot reuse a failed CUDA KV slot")
        count = len(ids)
        if (
            not 0 < count <= self.capacity
            or any(type(i) is not int or not 0 < i < self._num_blocks for i in ids)
            or len(set(ids)) != count
        ):
            raise ValueError("Expected distinct non-null KV block IDs within capacity")

        from vllm.v1.simple_kv_offload import cuda_mem_ops

        # Use the actual count as the layer stride to keep short payloads dense.
        planes = self.tensor[: count * self.page_bytes].view(len(self._layers), count, -1)
        host = dict(zip(self._layers, planes.unbind(0), strict=True))
        packed = list(range(count))
        src, dst = (self._layers, host) if save else (host, self._layers)
        with torch.accelerator.device_index(self._device.index):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("KV staging must run outside CUDA graph capture")
            params = cuda_mem_ops.build_params(
                src,
                dst,
                self._stream,
                src_access_order=cuda_mem_ops.CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
            )
            try:
                self._stream.wait_stream(torch.cuda.current_stream())
                source, target = (ids, packed) if save else (packed, ids)
                cuda_mem_ops.copy_blocks(source, target, params)
                self._stream.synchronize()
            except BaseException:
                # A partially submitted batch must drain before releasing leases.
                self._failed = True
                self._stream.synchronize()
                raise
