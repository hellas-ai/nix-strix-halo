# Heterogeneous MoE expert server

This package is a scaffold for one expert service per Strix Halo node. The
service owns a contiguous expert range for every MoE layer, accepts routed
activations, computes its partial expert output, and sends that partial back to
the dense SGLang rank.

The server speaks a small length-prefixed `torch.save` protocol today. It is a
trusted-cluster development fallback, not an exposed or hardened RPC protocol.
Both the server and client depend only on the abstract transport contracts in
`transport.py`, so an RCCL, libfabric, or verbs implementation can replace the
socket fallback without changing the expert engine.

Strix Halo's iGPU does not provide NIC PeerDirect for this design. Network
payloads therefore stage through pinned CPU tensors in unified host memory
before a `cuda:` device copy. The socket implementation makes that staging
visible rather than hiding it behind a false device-to-device claim.

## Shape and weight contract

For each layer, the dense-side loader sends:

- `gate_up`: `[experts_count, 2 * intermediate, hidden]`
- `down`: `[experts_count, hidden, intermediate]`
- optional quantization scales for a future fp8 kernel

A forward request contains `x [tokens, hidden]`, `topk_ids [tokens, top_k]`,
and `topk_weights [tokens, top_k]`. IDs not owned by this server are ignored.
The response is a `[tokens, hidden]` partial sum with router weights already
applied.

The included bf16 kernel groups routes by expert and runs the gate/up, SiLU,
and down projections with ordinary PyTorch operations. It is a correctness
fallback, not the intended performance kernel. PyTorch `bmm` does not provide
the required fp8 grouped-GEMM path on this gfx1151 ROCm stack; fp8 execution is
left behind the `GroupedExpertKernel` seam for a custom Triton or hipBLASLt
implementation.

## Development invocation

From this directory, install the package into an environment containing ROCm
PyTorch, then start one shard:

```console
python -m expert_server \
  --rank 0 \
  --port 29550 \
  --experts-start 0 \
  --experts-count 48 \
  --hidden 4096 \
  --intermediate 1536 \
  --layers 80 \
  --dtype bf16
```

The process starts without weights and accepts `load_weights` messages from the
staged SGLang wrapper before forward requests. `--dtype fp8` describes the
intended storage mode but forward execution deliberately fails until a real fp8
kernel is supplied.

## TODOs before deployment

- Implement a persistent, concurrent transport with request correlation,
  batching, flow control, timeouts, and authentication.
- Implement RoCE/RCCL or direct verbs transfers with registered host buffers;
  keep host staging because the iGPU has no PeerDirect path.
- Add a fused fp8 grouped-GEMM kernel, scale formats, calibration metadata, and
  numerical tests for gate/up + SiLU + down.
- Preallocate and reuse pinned activation/output buffers.
- Add per-layer load completeness checks, warmup, metrics, and graceful drain.
- Decide whether replicas, erasure/failure recovery, or deterministic request
  replay handles an unavailable expert node.

