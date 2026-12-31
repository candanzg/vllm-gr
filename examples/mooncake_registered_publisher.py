# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-slot Linux publisher for same-host Mooncake KV transfers.

The producer sends a key, a 32-byte integrity manifest and a byte count
followed by a full payload. A separate trusted Store owner already exists.
Its synchronous put_from must finish accessing the source before it returns.
Readers verify the checksum against the payload before using it.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import socket
import struct
import threading
from contextlib import contextmanager
from pathlib import Path

import regex as re

_HEADER = struct.Struct("!67s32sQ")
_PEER = struct.Struct("3i")
_MAX_BYTES = 1 << 30


def _fill(conn, target, size):
    with memoryview(target) as view:
        pos = 0
        while pos < size:
            with view[pos:size] as chunk:
                count = conn.recv_into(chunk)
            if not count:
                raise ValueError("Truncated publish request")
            pos += count


class RegisteredReceiver:
    """One bounded host mapping, registered for the lifetime of the receiver."""

    def __init__(self, owner, capacity: int):
        if type(capacity) is not int or not 0 < capacity <= _MAX_BYTES:
            raise ValueError("Expected a capacity between 1 byte and 1 GiB")
        self.owner = owner
        self.capacity = capacity
        self._lock = threading.Lock()
        self._data = None

    def __enter__(self):
        with self._lock:
            if self._data is not None:
                raise RuntimeError("Receiver already active")
            data = mmap.mmap(-1, self.capacity)
            try:
                addr = ctypes.addressof(ctypes.c_char.from_buffer(data))
                if self.owner.register_buffer(addr, self.capacity) != 0:
                    raise RuntimeError("Cannot register staging slot")
            except BaseException:
                data.close()
                raise
            self._data = data
            self._addr = addr
            return self

    def __exit__(self, *_):
        with self._lock:
            if self._data is not None:
                rc = self.owner.unregister_buffer(self._addr)
                if rc not in (0, None):
                    raise RuntimeError("Cannot unregister staging slot")
                self._data.close()
                self._data = None

    def receive(self, conn):
        with self._lock:
            if self._data is None:
                raise RuntimeError("Receiver is inactive")
            conn.settimeout(30)
            peer = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, _PEER.size)
            if _PEER.unpack(peer)[1] != os.getuid():
                raise PermissionError("Unexpected producer UID")
            raw = bytearray(_HEADER.size)
            _fill(conn, raw, len(raw))
            key, digest, size = _HEADER.unpack(raw)
            if not re.fullmatch(b"gr-[0-9a-f]{64}", key) or not 0 < size <= self.capacity:
                raise ValueError("Invalid publish request")

            name = key.decode("ascii")
            try:
                _fill(conn, self._data, size)
                obj = name + "-" + digest.hex()
                if self.owner.put_from(obj, self._addr, size) != 0:
                    raise RuntimeError("Mooncake payload PUT failed")
            finally:
                # Clear even partial input before any acknowledgement or reuse.
                ctypes.memset(self._addr, 0, size)
            if self.owner.put(name, digest) != 0:
                raise RuntimeError("Mooncake manifest PUT failed")
            conn.sendall(b"1")


@contextmanager
def publisher(owner, path, capacity: int):
    """Start the opt-in receiver next to the owner. Drain it before owner.close()."""
    from socketserver import BaseRequestHandler, UnixStreamServer

    directory = Path(path).parent.stat()
    if directory.st_uid != os.getuid() or directory.st_mode & 0o077:
        raise PermissionError("Expected a private directory")

    class Handler(BaseRequestHandler):
        def handle(self):
            slot.receive(self.request)

    with RegisteredReceiver(owner, capacity) as slot:
        with UnixStreamServer(str(path), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, name="kv-publisher")
            thread.start()
            try:
                yield
            finally:
                server.shutdown()
                thread.join()
                Path(path).unlink()
