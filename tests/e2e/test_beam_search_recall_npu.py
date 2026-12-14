# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Gate fixed-sample OneRec Recall on Ascend ModelRunner V2."""

from pathlib import Path

import pytest

from tests.e2e.beam_recall_gate import run_recall

pytestmark = [
    pytest.mark.npu_test,
    pytest.mark.l4,
    pytest.mark.model_test,
    pytest.mark.slow,
    pytest.mark.timeout(0),
]


def test_beam_search_recall_npu(tmp_path: Path) -> None:
    run_recall(tmp_path, device="npu")
