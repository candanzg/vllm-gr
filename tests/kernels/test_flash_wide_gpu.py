# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Wide Flash selection must preserve the exact MCAP order, including ties."""

from unittest.mock import Mock

import pytest
import torch

from vllm_gr.ops.cuda import unconstrained_topk_mcap as mcap


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_flash_wide_capacity() -> None:
    assert mcap.flash_logits_rows(256, 8) == 256
    assert mcap.flash_wide_logits_rows(176384, (1, 2, 4), range(1, 129)) == 0
    assert mcap.flash_wide_logits_rows(176384, (1, 2, 4), range(1, 257)) == 1024
    assert mcap.flash_wide_logits_rows(176384, (8,), (256,)) == 2048
    assert mcap.flash_wide_logits_rows(176384, (1, 2, 4, 8), range(1, 769)) == 2048
    assert mcap.flash_wide_logits_rows(262144, (1, 2, 4, 8), range(1, 257)) == 1536
    assert mcap.flash_wide_logits_rows(524288, (1, 2, 4, 8), range(1, 257)) == 0
    assert mcap.flash_wide_logits_rows(0, (1,), (1024,)) == 0
    assert mcap.flash_wide_logits_rows(176384, (), range(1, 257)) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")  # type: ignore[misc]
@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.gpu_test  # type: ignore[misc]
@pytest.mark.parametrize("rows,k", [(1024, 128), (2048, 256)])  # type: ignore[misc]
def test_flash_wide_correctness(rows: int, k: int) -> None:
    if mcap._flash_topk_kernel(torch.accelerator.current_device_index()) is None:
        pytest.skip("FilteredTopK not available")
    vocab = 17792
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(123)
    x = torch.randn((rows, vocab), dtype=torch.bfloat16, device=device, generator=gen)
    x[0].fill_(1.5)
    x[1, :512] = 10
    x[2].zero_()
    x[2, ::2] = -0.0
    x[3, ::11] = float("nan")
    x[4, ::7] = float("inf")
    x[5].fill_(-float("inf"))
    x[5, -3:] = 2
    original = x.clone()
    temp = torch.ones(rows, dtype=torch.float32, device=device)
    temp[::2] = 0
    scratch = mcap.allocate_mcap_topk_scratch(
        rows, vocab, k, device, select="flash_wide", flash_logits=torch.empty_like(x)
    )
    outputs = (
        torch.empty((rows, k), device=device, dtype=torch.int32),
        torch.empty((rows, k), device=device, dtype=torch.float32),
        torch.empty((rows, k), device=device, dtype=torch.bool),
        torch.empty((rows,), device=device, dtype=torch.int32),
    )
    result = mcap._flash_topk_out(x, temp, k, scratch, *outputs, True)
    assert result is not None
    ids, scores, valid, counts = outputs
    ref = torch.where(torch.isfinite(x), x, -torch.inf).float()
    index = torch.argsort(ref, dim=1, descending=True, stable=True)[:, :k]
    values = ref.gather(1, index)
    mask = torch.isfinite(values)
    assert torch.equal(valid, mask)
    assert torch.equal(counts, mask.sum(1))
    assert torch.equal(ids[mask], index[mask].int())
    expected = values - torch.logsumexp(ref, dim=1, keepdim=True)
    torch.testing.assert_close(scores[mask], expected[mask], rtol=0, atol=4e-6)
    assert torch.isneginf(scores[~mask]).all()
    assert torch.equal(x.view(torch.int16), original.view(torch.int16))
    assert mcap._flash_topk_out(x, temp, k, scratch, *outputs, False) is None

    # The transposed head uses the shared buffer as its GEMM destination.
    shared = scratch.flash_logits
    assert shared is not None
    shared.copy_(original)
    reused = tuple(torch.empty_like(t) for t in outputs)
    mcap.unconstrained_topk_mcap_out(shared, temp, k, scratch, *reused, unit_temperature=True)
    for got, want in zip(reused, outputs, strict=True):
        assert torch.equal(got, want)
    assert not torch.isnan(shared).any()
    assert not torch.signbit(shared[2]).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")  # type: ignore[misc]
@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.gpu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])  # type: ignore[misc]
@pytest.mark.parametrize("per_row", [False, True])  # type: ignore[misc]
def test_scaled_wide_matches_i64(dtype: torch.dtype, per_row: bool) -> None:
    if mcap._flash_topk_kernel(torch.accelerator.current_device_index()) is None:
        pytest.skip("FilteredTopK not available")
    rows, vocab, k = 1024, 8192, 128
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(521)
    x = torch.randn((rows, vocab), dtype=dtype, device=device, generator=gen)
    x[0].fill_(-10)
    x[0, : k - 1] = 3
    # Requantizing after division by 0.6 would make these BF16 logits tie.
    x[0, k - 1] = 1.234375
    x[0, k] = 1.2421875
    x[1].zero_()
    x[1, ::2] = -0.0
    x[2, ::9] = float("nan")
    x[3, ::11] = float("inf")
    x[4, :k] = torch.finfo(dtype).max
    x[5].fill_(-float("inf"))
    temp = torch.full((rows if per_row else 1,), 0.6, device=device)
    if per_row:
        temp[1::4], temp[2::4], temp[3::4] = 0, 1, 0.7
    ref = mcap.allocate_mcap_topk_scratch(rows, vocab, k, device, select="i64")
    wide = mcap.allocate_mcap_topk_scratch(
        rows, vocab, k, device, select="flash_wide", flash_logits=x
    )
    want = (
        torch.empty((rows, k), device=device, dtype=torch.int32),
        torch.empty((rows, k), device=device, dtype=torch.float32),
        torch.empty((rows, k), device=device, dtype=torch.bool),
        torch.empty((rows,), device=device, dtype=torch.int32),
    )
    got = tuple(torch.empty_like(v) for v in want)
    mcap.unconstrained_topk_mcap_out(x, temp, k, ref, *want)
    assert mcap._flash_topk_out(x, temp, k, wide, *got, True) is not None
    assert got[0][0, -1].item() == k
    assert x[0, k].item() == 1.2421875
    assert torch.equal(got[2], want[2])
    assert torch.equal(got[3], want[3])
    assert torch.equal(got[0][want[2]], want[0][want[2]])
    torch.testing.assert_close(got[1], want[1], atol=4e-6, rtol=0)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_flash_fallback_warnings_do_not_name_a_single_selector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger = Mock()
    monkeypatch.setattr(mcap, "logger", logger)
    mcap._warn_unusable_flash_logits.cache_clear()
    try:
        mcap._warn_unusable_flash_logits((1024, 8192), torch.bfloat16)
    finally:
        mcap._warn_unusable_flash_logits.cache_clear()
    assert "gr.topk_select=flash:" not in logger.warning.call_args.args[0]

    monkeypatch.setattr(mcap, "_shared_memory_per_sm", lambda index: 100 * 1024)
    monkeypatch.setattr(mcap.torch.cuda, "get_device_name", lambda index=None: "Test GPU")
    mcap._flash_topk_kernel.cache_clear()
    try:
        assert mcap._flash_topk_kernel(0) is None
    finally:
        mcap._flash_topk_kernel.cache_clear()
    assert "gr.topk_select=flash:" not in logger.warning.call_args.args[0]
