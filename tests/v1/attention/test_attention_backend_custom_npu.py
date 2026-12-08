# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"

"""Ascend platform routing contract for the Beam attention backend."""

from __future__ import annotations

from unittest import mock

import pytest

pytestmark = pytest.mark.npu_test


@pytest.mark.l2
def test_ascend_platform_routes_gr_engines_to_beam_class() -> None:
    """Ascend GR engines resolve their backend-specific Beam class.

    ``AscendGRPlatform`` inherits ``GRPlatform.get_attn_backend_cls`` and
    resolves GR engines to ``AscendBeamAttentionBackend``, mirroring the
    CUDA case, while deferring to the Ascend platform for every other
    engine.
    """
    vllm_ascend = pytest.importorskip("vllm_ascend", reason="Ascend runtime is not installed")
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_gr.config import GRAttentionBackend, GRConfig
    from vllm_gr.platforms.ascend.platform import AscendGRPlatform

    beam_config = VllmConfig()
    GRConfig(attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(beam_config)
    # An ordinary engine that uses the native CUSTOM slot.
    native_custom = VllmConfig()
    native_custom.attention_config.backend = AttentionBackendEnum.CUSTOM

    with mock.patch.object(
        vllm_ascend.platform.NPUPlatform,
        "get_attn_backend_cls",
        return_value="vendor.answer",
    ):
        # No engine is being built.
        assert (
            AscendGRPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, object())
            == "vendor.answer"
        )
        with set_current_vllm_config(native_custom):
            assert (
                AscendGRPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, object())
                == "vendor.answer"
            )
        with set_current_vllm_config(beam_config):
            assert AscendGRPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, object()) == (
                "vllm_gr.v1.attention.backends.ascend_v2.AscendBeamAttentionBackend"
            )
            assert AscendGRPlatform.get_attn_backend_cls(None, object()) == "vendor.answer"
