# Heterogeneous MoE serving scaffolds

This directory stages the out-of-process expert side of a heterogeneous
Mixture-of-Experts serving design. Dense work (attention, routing, shared
experts, and the KV cache) remains on the fast inference GPUs. Routed experts
are distributed over the larger unified-memory pools on Strix Halo nodes.

The initial target model has 192 routed experts, top-8 routing, hidden size
4096, intermediate size 1536, 80 layers, and fp8 expert weights. Four expert
nodes would commonly own 48 contiguous experts each.

Contents:

- `expert_server/`: a standalone Python service and swappable transport/kernel
  interfaces.
- `../sglang/scaffolds/remote-ep/`: the matching staged SGLang foreign-executor
  wrapper.

This directory is deliberately not connected to the flake or package overlay.
That packaging and service wiring belongs to a separate task.

## Production TODOs

- Add a Nix derivation and expose it from `overlays/pkgs.nix` in the owning
  integration task.
- Replace the framed TCP transport with the selected RoCE/RCCL or verbs data
  plane, while retaining the transport contracts.
- Implement and tune the gfx1151 fp8 grouped-GEMM kernel.
- Add request batching, backpressure, health checking, and failure recovery.
- Define the checkpoint-to-node shard format and avoid materializing all
  expert weights on the dense ranks during loading.

