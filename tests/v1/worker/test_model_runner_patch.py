# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR subclasses reuse native execution without installing native Runner methods."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.platforms import current_platform

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA native classes required")  # type: ignore[misc]
def test_profiled_head_reduces_only_automatic_kv_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_gr.v1.worker.cuda import adaptive_head
    from vllm_gr.v1.worker.cuda.worker import CudaGRWorker

    reserve = Mock(return_value=50)
    monkeypatch.setattr(Worker, "determine_available_memory", lambda _: 1000)
    monkeypatch.setattr(adaptive_head, "reserve_profiled_head", reserve)
    worker = object.__new__(CudaGRWorker)
    worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=1000, num_gpu_blocks_override=None)
    worker.model_runner = SimpleNamespace(model_memory_usage=100)
    worker.available_kv_cache_memory_bytes = 1000
    worker.total_consumed = 200
    assert worker.determine_available_memory() == 1000
    worker.cache_config.kv_cache_memory_bytes = None
    worker.cache_config.num_gpu_blocks_override = 8
    assert worker.determine_available_memory() == 1000
    reserve.assert_not_called()
    worker.cache_config.num_gpu_blocks_override = None
    assert worker.determine_available_memory() == 950
    reserve.assert_called_once_with(worker.model_runner, 1000)
    assert worker.model_runner.model_memory_usage == 150
    assert worker.available_kv_cache_memory_bytes == 950
    assert worker.total_consumed == 250


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA native classes required")  # type: ignore[misc]
def test_cuda_worker_reuses_native_device_init_and_prefill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_gr.v1.worker.cuda.v2 import model_runner
    from vllm_gr.v1.worker.cuda.worker import CudaGRWorker
    from vllm_gr.v1.worker.hot_update import reload_trie

    assert issubclass(model_runner.CudaGRModelRunnerV2, GPUModelRunner)
    assert model_runner.CudaGRModelRunnerV2.prepare_inputs is GPUModelRunner.prepare_inputs
    assert model_runner.CudaGRModelRunnerV2.add_requests is GPUModelRunner.add_requests
    assert CudaGRWorker.init_device is Worker.init_device
    assert CudaGRWorker.reload_trie is reload_trie

    worker = object.__new__(CudaGRWorker)
    worker.vllm_config = SimpleNamespace(is_mm_encoder_only=False)
    worker.device = object()
    factory = Mock()
    monkeypatch.setattr(model_runner, "CudaGRModelRunnerV2", factory)
    assert worker._make_model_runner() is factory.return_value
    factory.assert_called_once_with(worker.vllm_config, worker.device)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA native classes required")  # type: ignore[misc]
def test_cuda_worker_rejects_explicit_v1_selection() -> None:
    from vllm_gr.v1.worker.cuda.worker import CudaGRWorker

    worker = object.__new__(CudaGRWorker)
    worker.vllm_config = SimpleNamespace(is_mm_encoder_only=False, use_v2_model_runner=False)
    with pytest.raises(ValueError, match="requires ModelRunner V2"):
        worker._make_model_runner()


def test_execute_failure_is_rethrown_at_native_sample_boundary() -> None:
    from vllm_gr.v1.worker.gr_execution import execute_gr_stage
    from vllm_gr.v1.worker.runner import sample_gr_tokens

    error = RuntimeError("failed before stage owner allocation")
    runner = SimpleNamespace(
        _gr_ready=True,
        _gr_pending_stage_sample=False,
        execute_gr_stage=Mock(side_effect=error),
        sample_gr_stage=Mock(),
    )
    scheduled = SimpleNamespace(
        num_scheduled_tokens={},
        finished_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set()),
    )
    with pytest.raises(RuntimeError) as caught:
        execute_gr_stage(runner, scheduled, Mock())
    assert caught.value is error
    native = Mock()
    sample = sample_gr_tokens(native)
    with pytest.raises(RuntimeError) as caught:
        sample(runner, None)
    assert caught.value is error
    native.assert_not_called()
    runner.sample_gr_stage.assert_not_called()
    assert runner._gr_pending_stage_sample is False
    sample(runner, None)
    native.assert_called_once_with(runner, None)


def test_successful_async_stage_samples_once_and_rejects_overlap() -> None:
    from vllm_gr.v1.worker.gr_execution import execute_gr_stage
    from vllm_gr.v1.worker.runner import sample_gr_tokens

    runner = SimpleNamespace(
        _gr_ready=True,
        _gr_pending_stage_sample=False,
        execute_gr_stage=Mock(return_value=None),
        sample_gr_stage=Mock(return_value="beam"),
    )
    scheduled = SimpleNamespace(
        num_scheduled_tokens={},
        finished_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set()),
    )
    assert execute_gr_stage(runner, scheduled, Mock()) is None
    with pytest.raises(RuntimeError, match="consume the previous"):
        execute_gr_stage(runner, scheduled, Mock())
    native = Mock(return_value="native")
    sample = sample_gr_tokens(native)
    assert sample(runner, None) == "beam"
    assert sample(runner, None) == "native"
    runner.sample_gr_stage.assert_called_once_with(None)
