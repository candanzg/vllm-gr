# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Shared helpers for fixed-address Beam Attention pool contract tests."""

from __future__ import annotations

import torch

from vllm_gr.v1.beam.attention_pool import BeamAttentionPool


def make_pool(
    *,
    max_batch: int = 1,
    max_beams: int = 4,
    num_kv_heads: int = 2,
    max_decode_steps: int = 3,
    head_dim: int = 8,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float16,
) -> BeamAttentionPool:
    return BeamAttentionPool(
        max_batch=max_batch,
        max_beams=max_beams,
        num_kv_heads=num_kv_heads,
        max_decode_steps=max_decode_steps,
        head_dim=head_dim,
        device=device,
        dtype=dtype,
    )


def assert_accelerator_reset_contract(device: torch.device) -> None:
    pool = make_pool(device=device)
    pool.unshared_key.fill_(1)
    pool.unshared_value.fill_(1)
    key_ptr = pool.unshared_key.data_ptr()
    value_ptr = pool.unshared_value.data_ptr()

    pool.reset_slot(0)

    assert torch.count_nonzero(pool.unshared_key[0]).item() == 0
    assert torch.count_nonzero(pool.unshared_value[0]).item() == 0
    assert pool.unshared_key.data_ptr() == key_ptr
    assert pool.unshared_value.data_ptr() == value_ptr
