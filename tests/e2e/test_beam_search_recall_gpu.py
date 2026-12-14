# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Gate native CUDA Beam Recall against fixed OneRec samples."""

from pathlib import Path

import pytest

from tests.e2e.beam_recall_gate import run_recall

pytestmark = [pytest.mark.gpu_test, pytest.mark.l4, pytest.mark.slow, pytest.mark.timeout(0)]


def test_beam_search_recall_gpu(tmp_path: Path) -> None:
    run_recall(tmp_path, device="cuda")
