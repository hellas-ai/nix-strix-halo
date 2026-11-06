# RCCL/RDMA expert transport

The production data path is PyTorch `torch.distributed` with
`backend="nccl"`. On ROCm that backend is RCCL, and RCCL loads the
aws-ofi-nccl plugin backed by libfabric's `verbs` provider. There is no raw
ibverbs code in M1 or M2.

## Collective layout

There is one dense origin and one iGPU expert-server process on each of four
nodes. Each process owns one RCCL rank. The default paired rank layout is:

| Global ranks | Role | Device |
| --- | --- | --- |
| 0, 1, 2, 3 | SGLang dense origins for nodes 0, 1, 2, 3 | V620 |
| 4, 5, 6, 7 | M1 expert shards for nodes 0, 1, 2, 3 | gfx1151 iGPU |

Set `REMOTE_EP_SERVER_RANKS=4,5,6,7` in the dense processes and pass
`--rdma-server-ranks 4,5,6,7` to M1. The logical placement values 0--3 map to
those four global ranks.

The fabric microbenchmark has four ranks because each benchmark rank models a
dense origin and its local expert holder together. A standalone M1 process and
a separate SGLang process cannot share one distributed rank: both must enter
every collective. Therefore the separated serving layout has eight ranks in
one transport communicator, while still having exactly one M1 server rank per
node and one dense rank per node. Zero-length splits keep ranks with no local
payload in the same collective order.

Every forward has these phases:

1. All ranks gather a six-element int64 control row: opcode, request ID, layer
   ID, token count, hidden size, and top-k width. Every rank -- including idle
   expert servers and shutdown initiators -- advertises a v2-family opcode
   (`IDLE_V2`, `REQUEST_V2`, `STOP_V2`, or `ERROR_V2`). Any other row fails
   every v2 rank immediately after the control gather, before any
   variable-split collective; v1 code likewise rejects v2-family opcodes as
   unknown, so a mixed v1/v2 deployment fails loudly in both directions
   instead of hanging.
2. Each dense rank turns valid remote routes into assignment rows, sorts them
   by destination, and deduplicates (destination, token) pairs. A rank that
   discovers an invalid request inside the dispatch worker (an out-of-range
   expert ID at packing) advertises `ERROR_V2` in its control row, and every
   rank aborts the dispatch together before the payload collectives. This
   consensus covers only in-worker validation: pre-entry validation in
   `submit_request` (zero tokens, bad shapes, dtypes, devices, or a missing
   placement map) raises synchronously on the offending rank before the
   control gather, poisons that transport instance, and leaves peers to fail
   by collective timeout, as does a local crash. Client code must therefore
   stay symmetric across ranks so such failures cannot occur on one rank
   alone. One packed `[world_size, 2]` int64 `all_to_all_single` then
   exchanges the per-destination assignment counts and unique-pair counts,
   destination-major.
3. Four `all_to_all_single` calls dispatch `[U_send, H]` bf16 hidden rows (one
   per unique pair, unique-pair splits), `[A_send]` int64 global expert IDs,
   `[A_send]` fp32 route weights, and `[A_send]` int32 destination-local pair
   indices (the last three on assignment splits). The server rebases the pair
   indices into its source-major concatenated unique rows and gathers
   `[U_local, H]` back to `[A_local, H]`, so the expert kernel still sees
   `[A_local, H]`, `[A_local, 1]`, and `[A_local, 1]`.
4. M1 computes one already route-weighted output row per received assignment,
   pre-reduces those rows into `[U_local, H]` in fp32, and casts once to
   bf16. This replaces the old bf16 accumulation chain (one rounding per
   assignment) with single-rounding per pair. An inverse `all_to_all_single`
   returns `[U_send, H]` rows to each origin, which retains one token index
   per unique pair and uses `index_add_` to produce `[T, H]`.
5. Every rank then reduces a one-element int64 error flag (`all_reduce` MAX):
   the final fixed-size collective of the uniform sequence. If any rank
   flagged a combine-time failure, every rank poisons its transport and
   raises before any origin merges or returns rows -- no rank returns a
   partial result from a failed forward.

Negative expert IDs are padding and are ignored. Experts absent from the
remote placement remain hot in SGLang and are also ignored by this transport;
neither ever creates a hidden row. Split sizes are derived from the actual
routes, so duplicated experts, uneven expert loads, zero-count destinations,
and padded top-k tensors are supported, and zero-length splits keep every
rank in the same unconditional collective order. Duplicated same-node routes
share one hidden row per (token, destination) pair in both directions.
Payload and ping-pong buffers stay on the GPU and grow geometrically for reuse.

Failure behavior is part of the protocol. Two classes stay collective-safe:
an invalid request discovered inside the dispatch worker aborts every rank
through the `ERROR_V2` control row (phase 2), and a post-payload failure
(pair-index rebase corruption, an invalid expert response, a mismatched
response request ID, or a server-side layer/compute failure reported through
`fail_response`) still completes the reverse exchange with zero rows of the
correct shape and then fails every rank through the phase-5 error-flag
consensus. Everything else -- pre-entry `submit_request` validation, local
crashes, collective timeouts, and worker failures -- poisons only the local
transport instance, and peers fail by timeout. A poisoned transport retains
its in-flight state and every later
`submit_request`/`recv_request`/`send_response`/`sync_response` raises
immediately; it cannot be reused, and recovery requires a process restart.

## RoCE environment

Set these on every participating process. Replace the paths and interface
names with values from the target cluster:

```bash
export NCCL_NET_PLUGIN=/nix/store/REPLACE-aws-ofi-nccl/lib/librccl-net.so
export FI_PROVIDER=verbs
export NCCL_SOCKET_IFNAME=enp1s0
export GLOO_SOCKET_IFNAME=enp1s0
export NCCL_NET_GDR_LEVEL=0
export NCCL_DEBUG=INFO

# HARDWARE-TUNABLE: select the ConnectX/RoCE interface and the RoCEv2 GID
# validated on this host. Confirm the accepted variable names against the
# packaged libfabric verbs provider, then inspect the RCCL/OFI logs.
export FI_VERBS_IFACE=enp1s0
export FI_VERBS_GID_IDX=3

# These constrain RCCL's internal IB path as well. The OFI plugin may report
# its chosen provider/HCA separately in NCCL_DEBUG=INFO output.
export NCCL_IB_HCA=mlx5_0
export NCCL_IB_DISABLE=0
export NCCL_IB_GID_INDEX=3
```

`NCCL_SOCKET_IFNAME`, `FI_VERBS_IFACE`, `FI_VERBS_GID_IDX`, `NCCL_IB_HCA`, and
`NCCL_IB_GID_INDEX` are **HARDWARE-TUNABLE**. Inspect `rdma link`, `ibv_devinfo`,
the host GID table, routing, MTU, PFC, and ECN before choosing them. A successful
run is not proof of RDMA: accept it only when `NCCL_DEBUG=INFO` shows the OFI
plugin using `FI_PROVIDER=verbs` on the intended mlx5/RoCE device.

The expert-server process must expose the gfx1151 iGPU only. With the validated
device enumeration where the iGPU is ordinal 1:

```bash
export ROCR_VISIBLE_DEVICES=1
export HIP_VISIBLE_DEVICES=1
export HSA_OVERRIDE_GFX_VERSION=11.5.1
```

The visible device is `cuda:0` inside PyTorch. Do not apply the gfx1151 HSA
override to a V620 dense process. `NCCL_NET_GDR_LEVEL=0` is intentional for the
iGPU: RCCL/OFI owns the pinned host-bounce path. Python still passes device
tensors to RCCL.

## M1 and M2 launch settings

Put the M1 module on the dense process's Python path so the graft imports the
same transport implementation rather than a copy:

```bash
export PYTHONPATH=/path/to/nix-strix-halo/pkgs/moe-expert-server:"${PYTHONPATH:-}"
export REMOTE_EP_TRANSPORT_MODULE=transport
export REMOTE_EP_SERVER_RANKS=4,5,6,7
```

M2's default `RemoteEPClient` calls
`RCCLRDMAAllToAllTransport.submit_request()` from `submit_forward` and
`sync_response()` from `sync_forward`. `--remote-ep-client-class` is no longer
required. All dense ranks must enter layers in the same order and use the same
layer ID and hidden width. The current wrapper permits one in-flight request
per layer client.

Start the M1 process for node `N` at global rank `4+N` with the same rendezvous
used by the dense ranks:

```bash
python pkgs/moe-expert-server/expert_server.py \
  --transport rccl-rdma \
  --rdma-server-ranks 4,5,6,7 \
  --expert-rank "$NODE_RANK" \
  --weights-dir /srv/model/expert-shards \
  --device cuda:0
```

The enclosing launcher must give the four dense processes global ranks 0--3,
the four server processes ranks 4--7, and the same `MASTER_ADDR`, `MASTER_PORT`,
and `WORLD_SIZE=8`. The transport initializes `backend="nccl"` if the default
group does not already exist and rejects a non-NCCL group.

## Hardware correctness test

First keep the existing CPU/Gloo test as the model-compute/framing baseline:

```bash
python pkgs/moe-expert-server/reference_correctness.py
```

Then run `rdma_correctness.py`. It uses the paired rank layout above and
exercises uneven and duplicated routes, a padded route, heavy same-node
duplication, identical local token indices from every origin, an origin with
no remote routes, the no-dedup extreme, and a large-magnitude cancellation
case for the fp32 pre-reduction. Dense ranks compare each merged RDMA result
with an independent CPU route-weighted reference. It does not need model
weights.

The following is the exact static `torchrun` launch. Run the block on all four
nodes with `NODE_RANK=0`, `1`, `2`, or `3`. It starts two one-process torchrun
agents per physical node so the V620 and iGPU can have distinct visibility:

```bash
export NODE_RANK=0                    # 0..3 on strix-1..strix-4
export MASTER_ADDR=strix-1
export MASTER_PORT=29720
export REPO=/path/to/nix-strix-halo

# Set the common OFI/RoCE variables from the preceding section before this.
(
  export ROCR_VISIBLE_DEVICES=0       # HARDWARE-TUNABLE: V620 ordinal
  export HIP_VISIBLE_DEVICES=0
  unset HSA_OVERRIDE_GFX_VERSION
  torchrun \
    --nnodes=8 --nproc-per-node=1 --node-rank="$NODE_RANK" \
    --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    "$REPO/pkgs/moe-expert-server/rdma_correctness.py"
) &
dense_pid=$!

(
  export ROCR_VISIBLE_DEVICES=1       # HARDWARE-TUNABLE: gfx1151 ordinal
  export HIP_VISIBLE_DEVICES=1
  export HSA_OVERRIDE_GFX_VERSION=11.5.1
  server_rank=$((4 + NODE_RANK))
  torchrun \
    --nnodes=8 --nproc-per-node=1 --node-rank="$server_rank" \
    --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    "$REPO/pkgs/moe-expert-server/rdma_correctness.py"
) &
server_pid=$!

wait "$dense_pid" "$server_pid"
```

Rank 0 prints:

```text
PASS: RCCL/RDMA packed dispatch and inverse route-weighted merge match the CPU reference
```

Stop other RCCL jobs first, use a fresh reachable rendezvous port, and confirm
the verbs/OFI data path in logs before treating the test as a cluster pass.
