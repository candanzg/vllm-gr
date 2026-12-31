# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CPU contracts for restoring full prefix pages before native Beam Prefill."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import ANY, Mock, call

import numpy as np
import pytest

from vllm_gr.platforms.npu.gr.beam import mooncake
from vllm_gr.user_kv import USER_KV_EXTRA_ARG

pytestmark = pytest.mark.cpu_test


def _inputs(length: int = 10240, *, local: int = 0, role: str = "reader") -> tuple[Any, Any, Any]:
    prompt = list(range(length))
    req = SimpleNamespace(
        req_id="test",
        num_computed_tokens=local,
        prefill_token_ids=prompt,
        prompt_token_ids=prompt,
        block_ids=(list(range(80, 0, -1)),),
        replay_start=0,
    )
    frame = SimpleNamespace(
        scheduled_new_reqs=[req],
        num_scheduled_tokens={req.req_id: length - local},
        total_num_scheduled_tokens=length - local,
        new_block_ids_to_zero=[80, 79],
        kv_cache_block_copies=[],
    )
    plane = np.empty((2, 1, 128, 1, 128), dtype=np.float16)
    cache = SimpleNamespace(
        caches={"a": plane, "b": plane},
        num_blocks=81,
        block_size=128,
        apply_scheduler_updates=Mock(),
    )
    runner = SimpleNamespace(kv_cache=cache, model_config=SimpleNamespace(model="q", revision="v1"))
    prefix = mooncake.MooncakePrefix(role, "test", 1234)
    prefix.cache = cache
    prefix.store = Mock()
    prefix.slot = Mock(capacity=80, page_bytes=16)
    return prefix, runner, frame


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize("length,pages,query", [(10240, 79, 128), (257, 2, 1), (255, 1, 127)])  # type: ignore[misc]
def test_restore_only_shortens_worker_frame(length: int, pages: int, query: int) -> None:
    prefix, runner, frame = _inputs(length)
    original = frame.scheduled_new_reqs[0]
    ids = tuple(original.block_ids[0][:pages])
    ops = Mock()
    ops.attach_mock(prefix.store.read, "read")
    ops.attach_mock(runner.kv_cache.apply_scheduler_updates, "zero")
    ops.attach_mock(prefix.slot.restore, "restore")
    prefix.store.read.return_value = True
    worker = prefix.prepare(runner, frame)
    assert ops.mock_calls == [call.read(ANY, pages * 16), call.zero(frame), call.restore(ids)]
    assert worker is not frame
    new = worker.scheduled_new_reqs[0]
    assert new is not original and new.num_computed_tokens == pages * 128
    assert new.prefill_token_ids == original.prefill_token_ids
    assert new.block_ids == original.block_ids
    assert worker.num_scheduled_tokens == {"test": query}
    assert worker.total_num_scheduled_tokens == query
    assert worker.new_block_ids_to_zero is None and not worker.kv_cache_block_copies
    assert frame.scheduled_new_reqs == [original] and original.num_computed_tokens == 0
    assert frame.num_scheduled_tokens == {"test": length}
    assert frame.total_num_scheduled_tokens == length and frame.new_block_ids_to_zero == [80, 79]


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "ids",
    [
        [],
        [1, 1, 2],
        [0, 1, 2],
        [1, 81, 2],
        [1],
        [1, 2],
        [1, 2, 1],
        [1, 2, 0],
        [1, 2, 81],
        [1, 2, True],
    ],
)
def test_bad_page_table_bypasses_store(ids: list[int]) -> None:
    prefix, runner, frame = _inputs(257)
    frame.scheduled_new_reqs[0].block_ids = (ids,)
    assert prefix.prepare(runner, frame) is frame
    prefix.store.read.assert_not_called()
    prefix.slot.restore.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("length,local", [(128, 0), (10240, 10112), (10240, 128)])  # type: ignore[misc]
def test_no_complete_prefix_or_already_cached(length: int, local: int) -> None:
    prefix, runner, frame = _inputs(length, local=local)
    assert prefix.prepare(runner, frame) is frame
    prefix.store.read.assert_not_called()
    runner.kv_cache.apply_scheduler_updates.assert_not_called()
    prefix.slot.restore.assert_not_called()


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize("result", [False, OSError("offline"), RuntimeError("get failed")])  # type: ignore[misc]
def test_lookup_failure_keeps_cold_plan(result: bool | Exception) -> None:
    prefix, runner, frame = _inputs()
    prefix.store.read.side_effect = [result]
    assert prefix.prepare(runner, frame) is frame
    assert frame.num_scheduled_tokens == {"test": 10240}
    runner.kv_cache.apply_scheduler_updates.assert_not_called()
    prefix.slot.restore.assert_not_called()


@pytest.mark.l2  # type: ignore[misc]
def test_fence_failure_is_not_an_ordinary_miss() -> None:
    prefix, runner, frame = _inputs()
    prefix.store.read.return_value = True
    prefix.slot.restore.side_effect = RuntimeError("fence")
    with pytest.raises(RuntimeError, match="fence"):
        prefix.prepare(runner, frame)


@pytest.mark.l2  # type: ignore[misc]
def test_writer_stages_then_publishes_once_on_success() -> None:
    writer, runner, frame = _inputs(257, role="writer")
    assert writer.prepare(runner, frame) is frame
    writer.slot.save.assert_not_called()
    writer.stage()
    writer.slot.save.assert_called_once_with((80, 79))
    writer.store.write.assert_not_called()
    writer.publish()
    writer.publish()
    writer.store.write.assert_called_once_with(ANY, 32)

    # A new admission must never publish bytes staged by the previous request.
    writer.prepare(runner, frame)
    writer.publish()
    writer.store.write.assert_called_once()

    # A reader can use a different page table and recompute a different tail.
    reader, other, cold = _inputs(257)
    req = cold.scheduled_new_reqs[0]
    req.block_ids = ([1, 5, 2],)
    req.prefill_token_ids[-1] += 1000
    reader.store.read.return_value = True
    reader.prepare(other, cold)
    reader.store.read.assert_called_once_with(writer.store.write.call_args.args[0], 32)
    reader.slot.restore.assert_called_once_with((1, 5))


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("reason", ["salt", "skip", "user", "batch", "cold_user"])  # type: ignore[misc]
def test_ineligible_requests_never_touch_store(reason: str) -> None:
    prefix, _, _ = _inputs()
    request = SimpleNamespace(
        cache_salt="private" if reason == "salt" else None,
        sampling_params=SimpleNamespace(
            skip_reading_prefix_cache=reason == "skip",
            extra_args={USER_KV_EXTRA_ARG: {}} if reason == "cold_user" else {},
        ),
    )
    items = [SimpleNamespace(request=request)] * (2 if reason == "batch" else 1)
    metadata = SimpleNamespace(
        session_init=SimpleNamespace(items=items),
        user_kv_plan=object() if reason == "user" else None,
    )
    prefix.pending = object()
    assert not prefix.eligible(metadata)
    assert prefix.pending is None
    prefix.store.read.assert_not_called()
    prefix.publish()
    prefix.store.write.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
def test_unmanaged_extra_args_still_allow_ordinary_prefix() -> None:
    prefix, _, _ = _inputs()
    params = SimpleNamespace(extra_args={"unrelated": True})
    item = SimpleNamespace(request=SimpleNamespace(sampling_params=params))
    init = SimpleNamespace(items=[item])
    assert prefix.eligible(SimpleNamespace(session_init=init, user_kv_plan=None))


@pytest.mark.l1  # type: ignore[misc]
def test_prefix_key_includes_identity_and_layout() -> None:
    prefix, runner, _ = _inputs()
    model = runner.model_config
    cache = runner.kv_cache

    def key(namespace: str = prefix.namespace, tokens: tuple[int, ...] = (1, 2)) -> str:
        return str(mooncake._prefix_key(namespace, model, cache, tokens))

    keys = [key(), key("other"), key(tokens=(2, 1))]
    model.model = "other"
    keys.append(key())
    model.revision = "v2"
    keys.append(key())
    cache.caches = dict(reversed(cache.caches.items()))
    keys.append(key())
    for dtype, heads in ((np.float32, 1), (np.float32, 2)):
        cache.caches = {name: np.empty((2, 1, 128, heads, 128), dtype) for name in cache.caches}
        keys.append(key())
    assert len(set(keys)) == len(keys)
