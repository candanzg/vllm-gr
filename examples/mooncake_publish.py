# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Optional same-UID Linux PUT relay for workers with private loopback.

Use one synchronous Store owner. Reads always go directly to Mooncake.
"""

import ctypes
import mmap
import os
import socket
import struct
import threading
from contextlib import contextmanager, nullcontext
from pathlib import Path

import regex as re

_HEADER = struct.Struct("!67s32sQ")
_MAX_BYTES = 1 << 30


def _recv_exact(conn, target, size, error):
    with memoryview(target) as buf:
        offset = 0
        while offset < size:
            with buf[offset:size] as chunk:
                n = conn.recv_into(chunk)
            if not n:
                raise ValueError(error)
            offset += n


@contextmanager
def _registered(owner, data):
    ptr = ctypes.addressof(ctypes.c_char.from_buffer(data))
    if owner.register_buffer(ptr, len(data)) != 0:
        raise RuntimeError("Cannot register payload")
    try:
        yield ptr
    finally:
        if owner.unregister_buffer(ptr) not in (0, None):
            raise RuntimeError("Cannot unregister payload")


@contextmanager
def _slot(owner, capacity):
    if type(capacity) is not int or not 0 < capacity <= _MAX_BYTES:
        raise ValueError("Invalid receive capacity")
    with mmap.mmap(-1, capacity) as data, _registered(owner, data) as ptr:
        yield data, ptr


@contextmanager
def _receive_payload(conn, owner, size, slot):
    if slot is None:
        with mmap.mmap(-1, size) as data:
            _recv_exact(conn, data, size, "Truncated payload")
            with _registered(owner, data) as ptr:
                yield ptr
    else:
        data, ptr = slot
        try:
            _recv_exact(conn, data, size, "Truncated payload")
            yield ptr
        finally:
            # Synchronous PUT no longer owns these bytes, even on failure.
            ctypes.memset(ptr, 0, size)


def receive(conn, owner, slot=None):
    """Handle a single connection. The publisher serializes access to the slot."""
    conn.settimeout(30)
    peer = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
    if struct.unpack("3i", peer)[1] != os.getuid():
        raise PermissionError("Unexpected producer UID")
    raw = bytearray(_HEADER.size)
    _recv_exact(conn, raw, len(raw), "Short publish header")
    key, checksum, size = _HEADER.unpack(raw)
    limit = _MAX_BYTES if slot is None else len(slot[0])
    if not re.fullmatch(b"gr-[0-9a-f]{64}", key) or not 0 < size <= limit:
        raise ValueError("Invalid publish request")
    name = key.decode("ascii")
    with _receive_payload(conn, owner, size, slot) as ptr:
        if owner.put_from(name + "-" + checksum.hex(), ptr, size) != 0:
            raise RuntimeError("Mooncake PUT failed")
    if owner.put(name, checksum) != 0:
        raise RuntimeError("Mooncake manifest failed")
    conn.sendall(b"1")


@contextmanager
def publisher(owner, path, capacity=None):
    """Optionally reuse one registered buffer until the last connection drains."""
    from socketserver import BaseRequestHandler, UnixStreamServer

    directory = Path(path).parent.stat()
    if directory.st_uid != os.getuid() or directory.st_mode & 0o077:
        raise PermissionError("Expected a private directory")

    class Handler(BaseRequestHandler):
        def handle(self):
            receive(self.request, owner, slot)

    # UnixStreamServer accepts the next request only after handle() returns.
    with _slot(owner, capacity) if capacity is not None else nullcontext() as slot:
        with UnixStreamServer(str(path), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, name="kv-publisher")
            thread.start()
            try:
                yield
            finally:
                server.shutdown()
                thread.join()
                Path(path).unlink()
