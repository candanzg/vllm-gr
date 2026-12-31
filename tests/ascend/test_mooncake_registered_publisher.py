# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise the registered publisher with fragmented input and a fake Store."""

import ctypes
import io
import os
import socket
import struct
import sys
import tempfile
from pathlib import Path
from typing import TypedDict
from unittest.mock import Mock, call

import pytest

from examples.mooncake_registered_publisher import RegisteredReceiver, publisher

pytestmark = pytest.mark.cpu_test
_CAPACITY = 32
_KEY = "gr-" + "a" * 64
_DIGEST = bytes(range(32))


class _FrameOptions(TypedDict, total=False):
    payload: bytes
    key: str
    cut: int


@pytest.fixture  # type: ignore[misc]
def owner(monkeypatch: pytest.MonkeyPatch) -> Mock:
    # Linux peer credentials are unavailable on some CPU test hosts.
    monkeypatch.setattr(os, "getuid", lambda: 42, raising=False)
    monkeypatch.setattr(socket, "SO_PEERCRED", 17, raising=False)
    store = Mock()
    store.register_buffer.return_value = store.unregister_buffer.return_value = 0
    store.put_from.return_value = store.put.return_value = 0
    return store


def _connection(
    payload: bytes = b"payload", *, key: str = _KEY, uid: int = 42, cut: int = 0
) -> Mock:
    header = struct.pack("!67s32sQ", key.encode("ascii"), _DIGEST, len(payload))
    wire = header + payload
    stream = io.BytesIO(wire[: len(wire) - cut])
    conn = Mock()
    conn.getsockopt.return_value = struct.pack("3i", 1, uid, 42)
    conn.recv_into.side_effect = lambda buf: stream.readinto(buf[:5])
    return conn


@pytest.mark.l2  # type: ignore[misc]
def test_reuse_one_registration_for_fragmented_requests(owner: Mock) -> None:
    copied: list[bytes] = []

    def put_from(name: str, ptr: int, size: int) -> int:
        copied.append(ctypes.string_at(ptr, size))
        return 0

    owner.put_from.side_effect = put_from
    payloads = [b"x" * _CAPACITY, b"y", b"last"]
    with RegisteredReceiver(owner, _CAPACITY) as receiver:
        ptr, capacity = owner.register_buffer.call_args.args
        assert capacity == _CAPACITY
        for payload in payloads:
            key = f"gr-{len(payload):064x}"
            conn = _connection(payload, key=key)
            receiver.receive(conn)
            assert owner.method_calls[-2:] == [
                call.put_from(key + "-" + _DIGEST.hex(), ptr, len(payload)),
                call.put(key, _DIGEST),
            ]
            conn.sendall.assert_called_once_with(b"1")
            assert receiver._data[:] == bytes(_CAPACITY)
        owner.unregister_buffer.assert_not_called()
    assert copied == payloads
    owner.register_buffer.assert_called_once_with(ptr, _CAPACITY)
    owner.unregister_buffer.assert_called_once_with(ptr)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize("stage", ["payload", "manifest"])  # type: ignore[misc]
def test_failed_put_clears_slot_and_withholds_ack(owner: Mock, stage: str) -> None:
    failure = owner.put_from if stage == "payload" else owner.put
    failure.return_value = -1
    conn = _connection()
    with RegisteredReceiver(owner, _CAPACITY) as receiver:
        with pytest.raises(RuntimeError, match=f"{stage} PUT failed"):
            receiver.receive(conn)
        assert receiver._data[:] == bytes(_CAPACITY)
        failure.assert_called_once()
        if stage == "payload":
            owner.put.assert_not_called()
        conn.sendall.assert_not_called()
        failure.return_value = 0
        retry = _connection()
        receiver.receive(retry)
        retry.sendall.assert_called_once_with(b"1")


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "options,error",
    [
        ({"cut": 8}, "Truncated"),
        ({"cut": 1}, "Truncated"),
        ({"key": "gr-" + "g" * 64}, "Invalid"),
        ({"payload": b""}, "Invalid"),
        ({"payload": b"x" * (_CAPACITY + 1)}, "Invalid"),
    ],
    ids=["short-header", "short-body", "bad-key", "empty", "oversized"],
)
def test_rejected_frame_never_publishes(owner: Mock, options: _FrameOptions, error: str) -> None:
    conn = _connection(**options)
    with RegisteredReceiver(owner, _CAPACITY) as receiver:
        with pytest.raises(ValueError, match=error):
            receiver.receive(conn)
        assert receiver._data[:] == bytes(_CAPACITY)
    owner.put_from.assert_not_called()
    owner.put.assert_not_called()
    conn.sendall.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
def test_foreign_peer_rejected_before_read_and_unregisters_on_exit(owner: Mock) -> None:
    conn = _connection(uid=99)
    with pytest.raises(PermissionError, match="UID"):
        with RegisteredReceiver(owner, _CAPACITY) as receiver:
            receiver.receive(conn)
    conn.recv_into.assert_not_called()
    conn.sendall.assert_not_called()
    owner.unregister_buffer.assert_called_once_with(owner.register_buffer.call_args.args[0])


@pytest.mark.l1  # type: ignore[misc]
def test_receive_requires_active_registration(owner: Mock) -> None:
    receiver = RegisteredReceiver(owner, _CAPACITY)
    conn = _connection()
    with pytest.raises(RuntimeError, match="inactive"):
        receiver.receive(conn)
    with receiver:
        with pytest.raises(RuntimeError, match="already active"):
            with receiver:
                pytest.fail("Nested registration succeeded")
    with pytest.raises(RuntimeError, match="inactive"):
        receiver.receive(conn)
    conn.recv_into.assert_not_called()
    owner.register_buffer.assert_called_once()
    owner.unregister_buffer.assert_called_once()


@pytest.mark.l1  # type: ignore[misc]
def test_registration_failure_leaves_receiver_inactive(owner: Mock) -> None:
    owner.register_buffer.return_value = -1
    receiver = RegisteredReceiver(owner, _CAPACITY)
    with pytest.raises(RuntimeError, match="register staging slot"):
        with receiver:
            pytest.fail("Failed registration activated the receiver")
    with pytest.raises(RuntimeError, match="inactive"):
        receiver.receive(_connection())
    owner.unregister_buffer.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("capacity", [True, 0, -1, (1 << 30) + 1])  # type: ignore[misc]
def test_capacity_checked_before_registration(owner: Mock, capacity: int) -> None:
    with pytest.raises(ValueError, match="capacity"):
        RegisteredReceiver(owner, capacity)
    owner.register_buffer.assert_not_called()


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.skipif(  # type: ignore[misc]
    sys.platform != "linux", reason="Linux peer credentials required"
)
def test_real_socket_publisher_drains_before_unregister() -> None:
    store = Mock()
    store.register_buffer.return_value = store.unregister_buffer.return_value = 0
    store.put.return_value = 0
    copied: list[bytes] = []

    def put_from(name: str, ptr: int, size: int) -> int:
        copied.append(ctypes.string_at(ptr, size))
        return 0

    store.put_from.side_effect = put_from
    # Keep the Unix socket path below the kernel limit on long CI checkouts.
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        path = Path(tmp) / "publish.sock"
        with publisher(store, path, _CAPACITY):
            for payload in [b"first", b"second"]:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                    sock.settimeout(5)
                    sock.connect(str(path))
                    sock.sendall(struct.pack("!67s32sQ", _KEY.encode(), _DIGEST, len(payload)))
                    sock.sendall(payload)
                    assert sock.recv(1) == b"1"
            store.unregister_buffer.assert_not_called()
        assert not path.exists()
    assert copied == [b"first", b"second"]
    store.register_buffer.assert_called_once()
    store.unregister_buffer.assert_called_once_with(store.register_buffer.call_args.args[0])
