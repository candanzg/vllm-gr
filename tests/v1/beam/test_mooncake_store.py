# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host-only Mooncake checks with a fake Store and an optional Linux socket."""

import ctypes
import hashlib
import io
import os
import socket
import struct
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, Mock, call

import pytest

from examples.mooncake_publish import _slot, publisher, receive
from vllm_gr.v1.beam.mooncake_store import LocalStore, SocketPublisher

pytestmark = pytest.mark.cpu_test
_KEY = "gr-" + "a" * 64
_DATA = bytes(range(32))
_CHECKSUM = hashlib.sha256(hashlib.sha256(_DATA).digest()).digest()
_OBJECT = _KEY + "-" + _CHECKSUM.hex()


@pytest.fixture  # type: ignore[misc]
def tensor() -> Mock:
    slot = Mock()
    slot.numpy.return_value = bytearray(_DATA)
    slot.data_ptr.return_value = 1234
    slot.numel.return_value = len(_DATA)
    return slot


@pytest.fixture  # type: ignore[misc]
def client(monkeypatch: pytest.MonkeyPatch) -> Mock:
    module = Mock()
    monkeypatch.setitem(sys.modules, "mooncake.store", module)
    store: Mock = module.MooncakeDistributedStore.return_value
    store.setup.return_value = store.register_buffer.return_value = 0
    store.unregister_buffer.return_value = 0
    store.put_from.return_value = store.put.return_value = 0
    return store


@pytest.fixture  # type: ignore[misc]
def store(client: Mock, tensor: Mock) -> Iterator[LocalStore]:
    local = LocalStore(12345, tensor)
    yield local
    local.close()
    assert client.method_calls[-2:] == [call.unregister_buffer(1234), call.close()]


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize("fault", ["short", "corrupt", "none"])  # type: ignore[misc]
def test_only_complete_validated_payloads_are_hits(
    store: LocalStore, client: Mock, fault: str
) -> None:
    size = len(_DATA)
    store.write(_KEY, size)
    assert client.method_calls[-2:] == [
        call.put_from(_OBJECT, 1234, size),
        call.put(_KEY, _CHECKSUM),
    ]
    client.get.return_value = _CHECKSUM
    client.get_into.return_value = size - 1 if fault == "short" else size
    if fault == "corrupt":
        store.buffer[-1] ^= 1
    assert store.read(_KEY, size) is (fault == "none")
    client.get_into.assert_called_once_with(_OBJECT, 1234, size)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("size", [-1, 0, True, len(_DATA) + 1])  # type: ignore[misc]
def test_reject_invalid_transfer_size_before_native_call(
    store: LocalStore, client: Mock, size: int
) -> None:
    with pytest.raises(ValueError, match="byte slot"):
        store.read(_KEY, size)
    with pytest.raises(ValueError, match="byte slot"):
        store.write(_KEY, size)
    client.get.assert_not_called()
    client.put_from.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("manifest", [None, b"partial"])  # type: ignore[misc]
def test_invalid_manifest_skips_transfer(
    store: LocalStore, client: Mock, manifest: bytes | None
) -> None:
    client.get.return_value = manifest
    assert not store.read(_KEY, len(_DATA))
    client.get_into.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
def test_failed_write_never_publishes_manifest(store: LocalStore, client: Mock) -> None:
    client.put_from.return_value = -1
    with pytest.raises(RuntimeError, match="KV write failed"):
        store.write(_KEY, len(_DATA))
    client.put.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
def test_failed_registration_closes_client(client: Mock, tensor: Mock) -> None:
    client.register_buffer.return_value = -1
    with pytest.raises(RuntimeError, match="registration failed"):
        LocalStore(12345, tensor)
    client.register_buffer.assert_called_once_with(1234, len(_DATA))
    client.unregister_buffer.assert_not_called()
    client.close.assert_called_once_with()


@pytest.fixture  # type: ignore[misc]
def connection(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    # Emulate Linux peer credentials on any host.
    monkeypatch.setattr(os, "getuid", lambda: 42, raising=False)
    monkeypatch.setattr(socket, "SO_PEERCRED", 17, raising=False)
    monkeypatch.setattr(socket, "AF_UNIX", 1, raising=False)
    factory = MagicMock()
    monkeypatch.setattr(socket, "socket", factory)
    conn: MagicMock = factory.return_value.__enter__.return_value
    conn.getsockopt.return_value = struct.pack("3i", 1, 42, 42)
    conn.recv.return_value = b"1"
    return conn


@pytest.fixture  # type: ignore[misc]
def publication(connection: MagicMock, tensor: Mock) -> io.BytesIO:
    publisher = SocketPublisher("test.sock", tensor)
    publisher.write(_KEY, len(_DATA))
    publisher.close()
    wire = b"".join(bytes(c.args[0]) for c in connection.sendall.call_args_list)
    connection.sendall.reset_mock()
    stream = io.BytesIO(wire)
    connection.recv_into.side_effect = lambda buf: stream.readinto(buf[:7])
    return stream


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "cut,error", [(len(_DATA) + 1, "Short publish header"), (1, "Truncated payload")]
)
def test_incomplete_publication(
    connection: MagicMock, publication: io.BytesIO, client: Mock, cut: int, error: str
) -> None:
    publication.truncate(len(publication.getvalue()) - cut)
    with pytest.raises(ValueError, match=error):
        receive(connection, client)
    client.register_buffer.assert_not_called()
    client.put.assert_not_called()
    connection.sendall.assert_not_called()


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.usefixtures("publication")  # type: ignore[misc]
def test_fragmented_publication(connection: MagicMock, client: Mock) -> None:
    def put_from(name: str, ptr: int, size: int) -> int:
        assert name == _OBJECT
        assert ctypes.string_at(ptr, size) == _DATA
        return 0

    client.put_from.side_effect = put_from
    receive(connection, client)
    ptr, size = client.register_buffer.call_args.args
    assert size == len(_DATA)
    client.put_from.assert_called_once_with(_OBJECT, ptr, size)
    client.unregister_buffer.assert_called_once_with(ptr)
    client.put.assert_called_once_with(_KEY, _CHECKSUM)
    connection.sendall.assert_called_once_with(b"1")


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.usefixtures("publication")  # type: ignore[misc]
def test_failed_publication_unregisters_without_ack(connection: MagicMock, client: Mock) -> None:
    client.put_from.return_value = -1
    with pytest.raises(RuntimeError, match="Mooncake PUT failed"):
        receive(connection, client)
    ptr, _ = client.register_buffer.call_args.args
    client.unregister_buffer.assert_called_once_with(ptr)
    client.put.assert_not_called()
    connection.sendall.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("capacity", [True, 0, -1, (1 << 30) + 1])  # type: ignore[misc]
def test_bounded_capacity(client: Mock, capacity: int) -> None:
    with pytest.raises(ValueError, match="capacity"), _slot(client, capacity):
        pytest.fail("Invalid capacity accepted")
    client.register_buffer.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
def test_registration_failure_prevents_reuse(client: Mock) -> None:
    client.register_buffer.return_value = -1
    with pytest.raises(RuntimeError, match="register payload"), _slot(client, 32):
        pytest.fail("Registration failed but a slot was returned")
    client.unregister_buffer.assert_not_called()


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "fault", ["peer", "key", "empty", "limit", "header", "body", "payload", "manifest"]
)
def test_slot_cleared_before_retry(
    connection: MagicMock, publication: io.BytesIO, client: Mock, fault: str
) -> None:
    wire = publication.getvalue()
    if fault == "peer":
        connection.getsockopt.return_value = struct.pack("3i", 1, 0, 0)
    if fault in ("key", "empty", "limit"):
        key = b"invalid" if fault == "key" else _KEY.encode()
        size = 0 if fault == "empty" else len(_DATA) + (fault == "limit")
        publication.write(struct.pack("!67s32sQ", key, _CHECKSUM, size))
        publication.seek(0)
    if fault in ("header", "body"):
        publication.truncate(8 if fault == "header" else len(wire) - 1)
    if fault == "payload":
        client.put_from.return_value = -1
    if fault == "manifest":
        client.put.return_value = -1
    with _slot(client, len(_DATA)) as slot:
        with pytest.raises((ValueError, PermissionError, RuntimeError)):
            receive(connection, client, slot)
        assert slot[0][:] == bytes(len(_DATA))
        if fault == "peer":
            connection.recv_into.assert_not_called()
        if fault not in ("payload", "manifest"):
            client.put_from.assert_not_called()
        if fault != "manifest":
            client.put.assert_not_called()
        connection.sendall.assert_not_called()
        client.put_from.return_value = client.put.return_value = 0
        connection.getsockopt.return_value = struct.pack("3i", 1, 42, 42)
        publication.seek(0)
        publication.write(wire)
        publication.seek(0)
        receive(connection, client, slot)
        connection.sendall.assert_called_once_with(b"1")
        assert slot[0][:] == bytes(len(_DATA))
        client.unregister_buffer.assert_not_called()
    client.register_buffer.assert_called_once()
    client.unregister_buffer.assert_called_once_with(slot[1])


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.skipif(sys.platform != "linux", reason="Linux peer credentials")  # type: ignore[misc]
@pytest.mark.parametrize("capacity", [None, 32])  # type: ignore[misc]
def test_socket_modes_with_real_sender(client: Mock, tensor: Mock, capacity: int | None) -> None:
    copied: list[bytes] = []

    def put_from(name: str, ptr: int, size: int) -> int:
        copied.append(ctypes.string_at(ptr, size))
        assert name == _KEY + "-" + hashlib.sha256(hashlib.sha256(copied[-1]).digest()).hexdigest()
        return 0

    client.put_from.side_effect = put_from
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        path = Path(tmp) / "publish.sock"
        with publisher(client, path, capacity):
            writer = SocketPublisher(path, tensor)
            for size in (32, 1, 17):
                writer.write(_KEY, size)
            writer.close()
            if capacity is not None:
                client.unregister_buffer.assert_not_called()
        assert not path.exists()
    assert copied == [_DATA, _DATA[:1], _DATA[:17]]
    assert client.register_buffer.call_count == (3 if capacity is None else 1)
    assert client.unregister_buffer.call_count == client.register_buffer.call_count
