# RCCL, ibverbs, and TheRock Python

## Chosen approach

There are two complementary fixes.

1. The normal `therock-python` wrapper now puts `rdma-core` in its runtime
   library path. The RCCL shipped by the 7.15.0a20260719 Python wheels already
   contains the built-in `NET/IB` transport and `NCCL_IB_GID_INDEX`, but it uses
   NCCL's dynamic verbs mode (`dlopen("libibverbs.so.1")`). Consequently,
   `ldd` and `nm -D` do not show ibverbs for that vendored library. Without an
   accessible `libibverbs.so.1`, initialization quietly falls back to sockets.
   Adding `rdma-core` to the wrapper fixes that without replacing RCCL, so this
   path has no RCCL ABI risk.

2. `therock-rccl-ibverbs` is a forceable standalone fallback. It is built from
   the same locked RCCL source as the wheels, for both `gfx1030` and `gfx1151`,
   and is directly linked to Nix's `rdma-core`. Its build fails unless
   `librccl.so.1` has both a `DT_NEEDED` entry for `libibverbs.so.1` and dynamic
   `ibv_*` references.

Rebuilding all of TheRock is unnecessary. The wheel library is not missing the
IB transport; it was missing the runtime library that its dynamic transport
tries to open.

## Source and ABI verdict

The source is not taken from the old `ROCm/rccl` 7.2 tag. RCCL has moved into
the `ROCm/rocm-systems` super-repository. The relevant pins are:

- TheRock: `1de3171d00f6de55e9ed517dc6ca6e825d1e4b55`
- ROCm Systems / RCCL:
  `8ceab8e581fbd0e191b1a0a56f9e59d8d1ca4e00`
- Nix source hash:
  `sha256-M6jbvyL+R9yVZ3iezUx5w67oXWRHJBFgR+Bh/6TzF68=`
- ROCm package version: `7.15.0`; wheel release:
  `7.15.0a20260719`
- RCCL/NCCL API version from `projects/rccl/makefiles/version.mk`: `2.30.4`

The vendored 7.15.0a20260719 binary identifies itself as `RCCL version 2.30.4`
compiled from ROCm revision `8ceab8e5`. The standalone build therefore has the
same RCCL/NCCL API and source revision, the same `librccl.so.1` SONAME, and the
same ROCm 7.15 stack. Preloading it is a low-risk replacement, not the unsafe
7.2.2-versus-7.15 substitution. It is still less conservative than using the
vendored library: direct system-rdma-core linkage and a separately compiled
GPU fat binary remain differences. Prefer the repaired vendored path first and
unset `LD_PRELOAD` as the immediate fallback if a preload-only regression is
seen.

## Build

On an x86_64 Linux builder with the repository's required `big-parallel`
system feature:

```sh
nix build --print-build-logs .#therock-rccl-ibverbs
nix build --print-build-logs .#therock-python
nix build --print-build-logs '.#legacyPackages.x86_64-linux.gfx1030.therock-python'
nix eval --json .#packages.x86_64-linux.therock-rccl-ibverbs.gpuTargets
```

The final command must print `["gfx1030","gfx1151"]`.

For commands below, obtain stable output paths without relying on `result`
symlinks:

```sh
RCCL_IB=$(nix build .#therock-rccl-ibverbs --no-link --print-out-paths)
STRIX_PY=$(nix build .#therock-python --no-link --print-out-paths)
V620_PY=$(nix build '.#legacyPackages.x86_64-linux.gfx1030.therock-python' \
  --no-link --print-out-paths)
```

## Runtime recipes

### Preferred: use the wheel's version-identical RCCL

Use the rebuilt `therock-python` wrapper (or `therock-python-env`) and do not
set `LD_PRELOAD`. The wrapper now makes `libibverbs.so.1` visible to RCCL's
dynamic loader.

```sh
unset LD_PRELOAD
export NCCL_IB_HCA=mlx5
export NCCL_IB_GID_INDEX=3
export NCCL_SOCKET_IFNAME=eno1
export NCCL_IB_DISABLE=0
# Disable the abandoned OFI plugin if it is still on a library search path.
export NCCL_NET_PLUGIN=none

"$STRIX_PY/bin/python" your_program.py
```

Use `$V620_PY/bin/python` on a V620/gfx1030 rank. For a service command or a
console script, run it through the environment wrapper:

```sh
"$STRIX_PY/bin/therock-python-env" your-command arguments...
```

### Force the directly linked standalone RCCL

`LD_PRELOAD` wins over the wheel's later `librccl.so.1` lookup because both
libraries have the same SONAME. Keep the absolute Nix store path in the
environment inherited by every worker:

```sh
export LD_PRELOAD="$RCCL_IB/lib/librccl.so.1${LD_PRELOAD:+:$LD_PRELOAD}"
export NCCL_IB_HCA=mlx5
export NCCL_IB_GID_INDEX=3
export NCCL_SOCKET_IFNAME=eno1
export NCCL_IB_DISABLE=0
export NCCL_NET_PLUGIN=none

"$STRIX_PY/bin/python" your_program.py
```

Do not replace a file inside `/nix/store`. If an application launcher cannot
preserve `LD_PRELOAD`, wrap the command with the same exports or construct a
new `symlinkJoin`; mutating the wheel output would violate Nix store
immutability.

## Verification

The standalone package is intentionally direct-linked, so both checks must
produce output:

```sh
RCCL_LIB="$RCCL_IB/lib/librccl.so.1"
ldd "$RCCL_LIB" | grep libibverbs
nm -D "$RCCL_LIB" | grep ' U ibv_'
readelf -d "$RCCL_LIB" | grep 'Shared library: \[libibverbs.so.1\]'
strings "$RCCL_LIB" | grep NCCL_IB_GID_INDEX
```

For the wheel's dynamic-mode RCCL, empty `ldd | grep ibverbs` and
`nm -D | grep ibv_` results are expected. Verify its compiled-in transport and
then verify the runtime load instead:

```sh
WHEEL_RCCL=$("$STRIX_PY/bin/python" -c \
  'import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent.parent / "_rocm_sdk_libraries/lib/librccl.so.1")')
strings "$WHEEL_RCCL" | grep -E 'NCCL_IB_GID_INDEX|NET/IB|libibverbs.so.1'
```

The `therock-python` environment itself lives in a separate wheel output, so
the most reliable runtime proof is the two-node collective below. `LD_DEBUG=libs`
may additionally be used around the launcher to confirm that
`libibverbs.so.1` is opened.

Save this as `rccl-allreduce.py` on both nodes:

```python
import torch
import torch.distributed as dist

dist.init_process_group("nccl")
rank = dist.get_rank()
x = torch.tensor([rank + 1.0], device="cuda")
dist.all_reduce(x)
torch.cuda.synchronize()
print(f"rank={rank} value={x.item()}", flush=True)
dist.destroy_process_group()
```

For validation, `NCCL_NET=IB` makes an unavailable IB transport fail instead
of silently selecting sockets. On node 0:

```sh
export NCCL_IB_HCA=mlx5 NCCL_IB_GID_INDEX=3
export NCCL_SOCKET_IFNAME=eno1 NCCL_IB_DISABLE=0
export NCCL_NET_PLUGIN=none NCCL_NET=IB
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
"$STRIX_PY/bin/python" -m torch.distributed.run \
  --nnodes=2 --nproc-per-node=1 --node-rank=0 \
  --master-addr=<NODE0_ENO1_IP> --master-port=29500 rccl-allreduce.py
```

On node 1, use its target-appropriate Python path and `--node-rank=1`:

```sh
export NCCL_IB_HCA=mlx5 NCCL_IB_GID_INDEX=3
export NCCL_SOCKET_IFNAME=eno1 NCCL_IB_DISABLE=0
export NCCL_NET_PLUGIN=none NCCL_NET=IB
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
"$V620_PY/bin/python" -m torch.distributed.run \
  --nnodes=2 --nproc-per-node=1 --node-rank=1 \
  --master-addr=<NODE0_ENO1_IP> --master-port=29500 rccl-allreduce.py
```

Both ranks must print `value=3.0`. The RCCL log must report `NET/IB` and the
selected `mlx5` device/GID. Socket messages used for bootstrap are normal;
the collective data path must not report `NET/Socket`. After validation,
`NCCL_NET=IB` may be removed while retaining the four RoCE variables above.
Keep `NCCL_NET_PLUGIN=none` if the old OFI plugin remains discoverable; this
RCCL revision treats `none` as an explicit request to load no external network
plugin and then considers its built-in IB and socket transports.

If the direct-linked preload fails before initialization, unset `LD_PRELOAD`
and retry with the repaired `therock-python` wrapper. If the vendored dynamic
path still says it cannot open verbs, run with `LD_DEBUG=libs` and confirm that
the wrapper's `LD_LIBRARY_PATH` contains the Nix `rdma-core` `lib` output before
changing any GID or HCA settings.
