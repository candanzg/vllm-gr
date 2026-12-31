# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host-side Mooncake transport for same-host offline Beam prefix pages."""

import hashlib
import os


class Payload:
    """One registered or locally staged host span."""

    def __init__(self, tensor):
        self.buffer = memoryview(tensor.numpy())
        if not self.buffer.c_contiguous or self.buffer.format != "B" or self.buffer.ndim != 1:
            raise ValueError("Expected a contiguous byte slot")

    def _validate_size(self, size):
        if type(size) is not int or not 0 < size <= len(self.buffer):
            raise ValueError("Transfer exceeds the registered byte slot")

    def _checksum(self, size):
        # Release the GIL on independent payload spans. Include the checks in E2E.
        from concurrent.futures import ThreadPoolExecutor

        chunks = (self.buffer[i : min(i + (16 << 20), size)] for i in range(0, size, 16 << 20))
        with ThreadPoolExecutor(max_workers=8) as pool:
            hashes = pool.map(hashlib.sha256, chunks)
            return hashlib.sha256(b"".join(h.digest() for h in hashes)).digest()


class SocketPublisher(Payload):
    """Only PUT uses same-UID IPC when workers cannot share a loopback address."""

    def __init__(self, path, tensor):
        super().__init__(tensor)
        self.path = os.fspath(path)

    def write(self, key, size):
        import socket
        import struct

        self._validate_size(size)
        header = struct.pack("!67s32sQ", key.encode("ascii"), self._checksum(size), size)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(30)
            sock.connect(self.path)
            peer = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
            if struct.unpack("3i", peer)[1] != os.getuid():
                raise PermissionError("Unexpected publisher UID")
            sock.sendall(header)
            sock.sendall(self.buffer[:size])
            if sock.recv(1) != b"1":
                raise RuntimeError("Prefix was not published")

    def close(self):
        self.buffer.release()


class LocalStore(Payload):
    """Use only the separate DRAM owner's segment, never the producer's memory.

    Publish a manifest last. A partial write or short read is always a miss.
    Cache data is synthetic or belongs to a single trusted deployment namespace.
    """

    def __init__(self, port, tensor):
        from mooncake.store import MooncakeDistributedStore

        super().__init__(tensor)
        self.client = MooncakeDistributedStore()
        self.addr = tensor.data_ptr()
        rc = self.client.setup(
            "127.0.0.1", "P2PHANDSHAKE", 0, 64 << 20, "tcp", "", f"127.0.0.1:{port}"
        )
        if rc:
            raise RuntimeError(f"Store setup failed: {rc}")
        rc = self.client.register_buffer(self.addr, tensor.numel())
        if rc:
            self.client.close()
            raise RuntimeError(f"KV slot registration failed: {rc}")

    def close(self):
        self.client.unregister_buffer(self.addr)
        self.client.close()

    def write(self, key, size):
        self._validate_size(size)
        checksum = self._checksum(size)
        obj = key + "-" + checksum.hex()
        if self.client.put_from(obj, self.addr, size) != 0:
            raise RuntimeError("KV write failed")
        if self.client.put(key, checksum) != 0:
            raise RuntimeError("KV publication failed")

    def read(self, key, size):
        self._validate_size(size)
        checksum = self.client.get(key)
        if not checksum or len(checksum) != 32:
            return False
        obj = key + "-" + checksum.hex()
        if self.client.get_into(obj, self.addr, size) != size:
            return False
        return self._checksum(size) == checksum
