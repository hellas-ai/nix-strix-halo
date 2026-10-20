# GLM-5.3 USB4 TP2 × PP2 candidate

Prepared 2026-10-20 from `grw/glm53-lan-transport` at
`5a00ee4a90ba5f3db8811aad405665c9a3a3f04f`. This is an unqualified transport
candidate. Building it does not deploy, restart, switch or publish anything.

## Engine and checkpoint

Keep the pinned SGLang 0.5.20 runtime. Its `Glm5NextForConditionalGeneration`
already implements pipeline partitioning, stage-local weight loading and
`PPProxyTensors`, and it includes the GLM-5.3 FP8/KDA/DSA patches used by the
current service. The July vLLM result used GLM-5.2 AWQ-INT4; importing that
engine/checkpoint would also change the model and quantization under test.

The fleet keeps `/models/GLM-5.3-Flash-Uncensored-FP8`, revision
`150bd5e3a957db747db1224cc4f8891bcfa7a7f0`, 328,366,185,037 bytes / 72 files.
No weight conversion or new quantization is introduced. Compute and KV stay
BF16, as in the existing launcher. TP2/EP2 changes reduction order and kernel
shapes, so numerical parity still needs measurement; this is not a bitwise
equivalence claim.

## Transport

| Global rank | Host | TP partner, HCAs 5/6 | PP partner, HCAs 0/1 |
| --- | --- | --- | --- |
| 0 | strix-1 | strix-2 | strix-4 |
| 1 | strix-2 | strix-1 | strix-3 |
| 2 | strix-4 | strix-3 | strix-1 |
| 3 | strix-3 | strix-4 | strix-2 |

The default process transport is Socket on `eno1` for WORLD/control traffic.
Each TP/attention-TP/MoE communicator uses `NCCL_NET=IB` and
`RCCL_COMM_IB_HCA==usb4_rdma5:1,usb4_rdma6:1`; each PP communicator uses
`=usb4_rdma0:1,usb4_rdma1:1`. The first equals sign in that notation separates
the variable from its value; the value itself starts with `=` for exact HCA
matching. Unknown multi-rank data groups fail instead of silently using LAN.

`SGLANG_NCCL_ENV_BY_GROUP` ports the July `VLLM_NCCL_ENV_BY_GROUP` idea. A lock
and context manager restore environment values even on failure. PyTorch groups
are initialized eagerly with `device_id` while their environment is in force;
PyNccl initialization is wrapped too. Communicator initialization is blocking.
The pinned PyTorch source confirms that eager groups reuse the initialized
communicator for P2P instead of creating a later lazy P2P communicator:
[ProcessGroupNCCL at the serving wheel's commit](https://github.com/pytorch/pytorch/blob/6596a0dea537c1c78520c73cc6678214781a9d06/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp#L3854).

`rccl-usb4-topology` ports the communicator-local HCA map from `cf6b1151`
to the pinned ROCm 10 source. It records the selected devices at communicator
creation and maps network send/receive connections onto those devices. Channels
alternate over the two selected rails. The unrelated historical global-ring,
peer-map and DMA-BUF experiments are not required for these two-rank groups.

The bootstrap preloads the serving wheel's HIP/HSA and the candidate RCCL,
including its handle in `rocm_sdk`'s cache, before torch imports. PyNccl gets the
same explicit RCCL path. This avoids mixing HIP/HSA installations or leaving
torch's PP sends on the stock RCCL.
The candidate disables ROCm profiling-tool autoload: preloading HIP while the
default tool points at `libtorch_cpu.so` recursively loads torch and aborts.
The build checks the actual bootstrap/library combination with GPUs hidden.

Initial settings follow the conservative July run: TP2, PP2, EP2, eager mode,
no custom all-reduce, Ring, four channels, one QP per connection, no NIC merge,
GID 0, host staging, no GDR or DMA-BUF. PM4, MSCCL++ and overlap scheduling are
disabled. Local KV/radix caching remains available. There is no Mooncake linker
or NVMe-oF dependency in the USB4 service; weights use the read-only NFS export
`192.168.23.8:/strix-models`.

The launcher verifies rank/hostname, Thunderbolt peer names, all four active
InfiniBand ports and their link-local GID 0 before starting inference.

## Build and fleet integration

```sh
nix build --builders '' --max-jobs 8 --cores 8 .#glm53-usb4-serve \
  --out-link result-usb4
```

`nixos-config/machines/x86/strix-halo/glm53-serve.nix` selects the candidate
when all four hosts have `strix.glm53Transport = "usb4-tp2pp2"`. An unset toggle
retains `serveOverLan`/CX5 behavior; explicit `"lan"` selects TCP TP4.
The USB4 coordinator/API rank is Strix-1, and
`packages/sglang-serving/settings.nix` follows it for gateway and metrics.
The shared GPU lock and `restartIfChanged = false` / `stopIfChanged = false`
remain in place. No host has been opted into USB4 by this change.

Offline routing tests run as a build dependency, including the installed SGLang
initialization blocks and the actual shell launcher's LAN/USB4 arguments.
Build and read-only host receipts live in `artifacts/glm53-usb4-20261020/`.
The unit build expression there evaluates the full fleet host with an in-memory
USB4 network override; it does not edit `network.nix` or activate the unit.

## Qualification after explicit user approval

1. Coordinate the Strix-3 `titan_net` work, restore read-only SSH access, and
   verify its two cable peers and HCA/domain mapping directly. Strix-1/2/4 were
   checked on October 20; Strix-3 SSH reset during key exchange. Repeat all four
   preflights after any cable/driver changes.
2. In an approved maintenance window, drain GLM and acquire the shared GPU
   lock on all ranks. No GPU collective benchmark was run alongside live GLM.
   First run small exact-value TP all-reduces and bidirectional PP send/recv
   with this runtime/library and rank map. Check `USB4 group` /
   `RCCL_COMM_IB_HCA` logs and per-HCA counters: TP only on 5/6, PP only on 0/1.
   Require both rails to carry traffic, exact results, no retries/timeouts and
   no IB-to-Socket fallback in TP/PP. WORLD/control Socket traffic is expected.
3. Launch the actual FP8 checkpoint at short context (512), bounded KV memory
   and 32 request slots. Verify cold loading, `/health`, `/v1/models`, streaming,
   chat/tool parsing, every PP stage's layer range, memory and repeated requests.
   Compare deterministic completions and selected logits against the current
   same-checkpoint LAN baseline; record reduction-order differences.
4. Repeat July's 64-output-token sweep at concurrency 1, 2, 4, 8, 16 and 32.
   Record total throughput, per-request decode, TTFT p50/p95, failures, memory,
   temperature, clocks and rail counters. July's TP2×PP2 targets were
   **5.6176 tok/s at c1 and 28.9220 total tok/s at c32**, versus TP4
   **6.38 / 31.1**. Those were GLM-5.2 AWQ-INT4 numbers: useful historical
   targets, not an equivalent-model benchmark. Also compare GLM-5.3 LAN TP4.
5. Increase context/KV capacity in steps and exercise the hybrid cache across
   repeated and divergent prompts before considering graph/PM4 tuning or
   production promotion. Restore all four hosts' previous transport and the
   gateway target together if qualification fails. Switching, restarting and
   publishing remain separate actions requiring user approval.
