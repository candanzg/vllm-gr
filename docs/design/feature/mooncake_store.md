# Same-host Mooncake transport for Beam KV pages

The optional transport in `vllm_gr.v1.beam.mooncake_store`
exchanges a contiguous CPU byte slot between independent, trusted workers.
Keep one producer per prefix and one immutable deployment per namespace.
The caller owns the slot, identifies compatible KV layouts, and must keep
the memory alive and unchanged until each synchronous operation returns.

## Set up an independent DRAM owner

Install the Mooncake wheel for the target runtime. The transport imports no
accelerator-specific code. Qualify each device layout separately. Run a dedicated
local Master with its RPC endpoint on loopback and a separate Store client
contributing the DRAM segment. Use TCP and `P2PHANDSHAKE` metadata. Keep the
owner alive across worker exits. The workers contribute zero storage.

Use a trusted, isolated network namespace. The manifest verifies payload
integrity. It cannot authenticate the writer. Keep different users, weights,
tokenizers, attention configurations and KV layouts in separate deployments.

## Publish and retrieve

1. Register a contiguous one-dimensional uint8 host slot with `LocalStore`.
   The writer puts the payload under a checksum-qualified object name before
   publishing its 32-byte manifest. A crash can leave an orphan until eviction.
2. A reader retrieves the manifest and calls `get_into` on the registered slot.
   Accept the payload only when the byte count and checksum match. A failed
   read can modify the slot. Discard its contents on every miss.
3. Close the client before releasing the host slot. Account for registration,
   checksums, copies and publication when measuring end-to-end latency.

## Separate loopback interfaces on one Linux host

For workers in separate network namespaces, enter the
`publisher(owner, socket_path)` context from `examples/mooncake_publish.py`
beside the DRAM owner. Use a private directory accessible to both processes.
The writer can pass the socket path and slot to `SocketPublisher`. Both peers
check the UID. One serial handler validates a payload of at most 1 GiB, publishes
the object, releases the temporary mapping and publishes its manifest before
sending an acknowledgement. Readers always access Mooncake directly.

For repeated writes, pass a byte capacity as the optional third argument
to `publisher`. The owner retains one mapping until shutdown. It clears the
touched span after each synchronous PUT or failed receive. For example, 79
BF16 pages of 128 tokens, 48 layers, 4 KV heads and head size 128 need
`79 * 128 * 48 * 2 * 4 * 128 * 2` bytes (948 MiB). The Store must finish
accessing the buffer before returning, including on failure. Exit the context
before closing the owner. Omit the capacity to use per-request allocation.
