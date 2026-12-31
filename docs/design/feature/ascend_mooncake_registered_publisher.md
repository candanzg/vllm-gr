# Reuse one Mooncake publisher slot on a trusted Linux host

An offline producer and a separate Mooncake DRAM owner can share a private
Unix socket even when they cannot share loopback. The optional publisher
registers one CPU mapping on entry and unregisters it after the last request.
Only the publisher changes. The producer and reader keep the same key,
manifest and payload format. The default worker path is unchanged.

## Use the publisher

Run the example beside an existing Store owner. Enter this context after
initializing the owner and exit before closing it. Both processes must use
the same UID and a private directory. Choose an unused socket path.

```python
from examples.mooncake_registered_publisher import publisher

# 79 full BF16 pages of 128 tokens at 48 layers, 4 KV heads, head size 128.
capacity = 79 * 128 * 48 * 2 * 4 * 128 * 2
with publisher(owner, socket_path, capacity):
    run_producer_and_wait_for_exit(socket_path)
```

The last call represents the deployment's existing producer launcher.
A compatible Beam writer sets `GR_MOONCAKE_PUBLISH_SOCKET` to this path.
Readers use Mooncake directly. The owner must outlive both workers.

## Contract and limits

- Reserve the whole slot for the publisher lifetime, up to 1 GiB. There is
  one active request at a time. The Store must finish accessing source bytes
  before its synchronous `put_from` returns.
- Send a network-order `!67s32sQ` header and exactly the declared bytes.
  The fields are the ASCII prefix key, a 32-byte digest and a byte count.
  The publisher checks the peer UID, key syntax and size before reading data.
- Write the checksum-qualified object, clear the touched span, publish the
  digest manifest and only then acknowledge with `1`. Truncation or a failed
  payload PUT also clears the span. An acknowledgement can be lost after
  publication. A reader must verify the exact byte count and digest.
- Keep one trusted writer per key. Neither peer credentials nor the digest
  provide tenant isolation. A failed registration stops startup. Restore
  the per-request publisher to roll back or avoid the persistent reservation.

## Compare implementations

Keep payloads, Store size, model, device assignment and checksums fixed.
Warm up both receivers and alternate the per-request and registered receivers
in A-B-B-A order. Record writer latency through acknowledgement, receiver time,
registration, payload PUT and manifest PUT. Report slot setup and teardown
separately. Check readable objects after writer exit and compare restored Beam
IDs and scores with native prefix hits. The read path itself is unchanged.
