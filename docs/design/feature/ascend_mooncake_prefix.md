# Same-host Ascend Beam prefix sharing with Mooncake

This opt-in offline path uses two single-rank workers in one trusted deployment.
Use a fixed causal text model, a single homogeneous KV group, FP16 or BF16,
128-token pages and head dimension 128. Capture full and suffix Prefill graphs.
Budget a full cold allocation, a pinned prefix slot and one device scratch plane.

## Run a comparison

1. Set up the [independent DRAM owner](https://github.com/vllm-project/vllm-gr/pull/1424). Give each
   worker the same `GR_MOONCAKE_PORT` (Master RPC) and `GR_MOONCAKE_NAMESPACE`.
   Choose a fresh namespace for each immutable model and layout. Live weight
   reload disables sharing. Leave `GR_MOONCAKE_ROLE` unset for the control.
2. Start a cold producer with `GR_MOONCAKE_ROLE=writer`. For isolated loopback
   interfaces, also set `GR_MOONCAKE_PUBLISH_SOCKET` to the publisher socket.
   Complete the request and exit. Only successful outputs authorize publication.
3. Start a fresh consumer with `GR_MOONCAKE_ROLE=reader`. Replay the request
   twice. Compare the first restore with the second native prefix hit, including
   ordered Beam IDs and scores. Report cold-Prefill differences separately.

## Execution

The scheduler keeps its cold budget. A validated GET allows the worker to
restore `floor((prompt_length - 1) / 128) * 128` tokens before running the suffix.
A miss keeps the full query. Device errors propagate. Native hits, salts,
adapters, multimodal inputs and batches larger than one bypass sharing.
Managed user histories stay on their version-aware path even when cold
Prefill has no warm plan. They never read or publish an ordinary prefix.

Inspect `last_event()` in `vllm_gr.platforms.npu.gr.beam.mooncake` in a single
in-process worker. Check actual graph query lengths independently and measure
the synchronous publication cost as well as reader latency.
