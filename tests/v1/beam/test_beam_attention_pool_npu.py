# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""NPU accelerator reset contract for fixed-address Beam Attention storage."""

from __future__ import annotations

import pytest
import torch

from tests.helpers.beam_attention_pool import assert_accelerator_reset_contract
from tests.helpers.npu import require_npu

pytestmark = pytest.mark.npu_test


def test_npu_pool_reset_preserves_addresses() -> None:
    require_npu()
    assert_accelerator_reset_contract(torch.device("npu"))
