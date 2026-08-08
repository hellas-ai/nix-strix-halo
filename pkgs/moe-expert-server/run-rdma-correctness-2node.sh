#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH="$SCRIPT_DIR/$(basename -- "${BASH_SOURCE[0]}")"
PYTHON=/nix/store/nmqsgn06cx80aznabw6rz323y9zxp8m3-therock-python-gfx1151-7.15.0a20260719/bin/python
NCCL_NET_PLUGIN=/nix/store/pn5aqxfnmgfalpqf54hjs8f4bfmjkfrd-aws-ofi-nccl-1.20.0/lib/librccl-net.so
FI_INFO=/nix/store/mcccxx2zn3v1wslhx5lgbafzy456l08i-libfabric-2.6.0/bin/fi_info
LOG_ROOT=/tmp/rdma-2node-logs
MASTER_ADDR=strix-3
MASTER_PORT=29720
STRIX3_FABRIC_ADDR=192.168.25.103/24
STRIX3_FABRIC_IFACE=enp71s0f0np0

configure_gpu_env() {
  local host=$1
  local rocr_ordinal=$2

  export ROCR_VISIBLE_DEVICES=$rocr_ordinal
  # HIP ordinals are evaluated after the ROCR filter, so the one remaining
  # gfx1151 is cuda:0 even when its physical ROCr ordinal is 4 on strix-3.
  export HIP_VISIBLE_DEVICES=0
  export HSA_OVERRIDE_GFX_VERSION=11.5.1
  unset HSA_OVERRIDE_GFX_VERSION_1 HSA_OVERRIDE_GFX_VERSION_2
  unset HSA_OVERRIDE_GFX_VERSION_3 HSA_OVERRIDE_GFX_VERSION_4
  if [[ $host == strix-3 ]]; then
    # libhsakmt applies the global override before ROCR filtering.  Preserve
    # the native gfx10 version on V620 KFD nodes 1--4 so that only KFD node 5,
    # the selected gfx1151 iGPU, receives the required global gfx11 override.
    export HSA_OVERRIDE_GFX_VERSION_1=10.3.0
    export HSA_OVERRIDE_GFX_VERSION_2=10.3.0
    export HSA_OVERRIDE_GFX_VERSION_3=10.3.0
    export HSA_OVERRIDE_GFX_VERSION_4=10.3.0
  fi
}

configure_transport_env() {
  local rdma_hca=$1
  local rdma_iface=$2
  local rdma_gid_index=$3

  export NCCL_NET_PLUGIN
  export NCCL_NET="AWS Libfabric"
  export FI_PROVIDER=verbs
  export FI_VERBS_DEVICE_NAME=$rdma_hca
  export FI_VERBS_IFACE=$rdma_iface
  export FI_VERBS_GID_IDX=$rdma_gid_index
  export OFI_NCCL_CQ_SIZE=1024
  export OFI_NCCL_PROGRESS_MODEL=MANUAL
  export FI_OFI_RXM_DATA_AUTO_PROGRESS=0
  # RXM sizes its underlying MSG CQ by this value; the job has four ranks.
  export FI_UNIVERSE_SIZE=4
  export NCCL_SOCKET_IFNAME=$rdma_iface
  export GLOO_SOCKET_IFNAME=$rdma_iface
  export NCCL_NET_GDR_LEVEL=0
  export NCCL_IB_HCA=$rdma_hca
  export NCCL_IB_DISABLE=0
  export NCCL_IB_GID_INDEX=$rdma_gid_index
  # The dense and server rank on each node intentionally share its one iGPU.
  export NCCL_MULTI_RANK_GPU_ENABLE=1
  # Extra auto-generated rings are invalid when two local ranks share one PCI GPU.
  export NCCL_MIN_NCHANNELS=1
  export NCCL_MAX_NCHANNELS=1
  export NCCL_DEBUG=INFO
  export NCCL_DEBUG_SUBSYS=INIT,NET,ENV
  export FI_LOG_LEVEL=warn
  export FI_LOG_PROV=verbs,ofi_rxm
}

preflight() {
  local host=$1
  local rocr_ordinal=$2
  local rdma_hca=$3
  local rdma_iface=$4
  local rdma_gid_index=$5
  local process_list
  local rocm_smi_output
  local rocminfo_output
  local fi_info_output

  configure_gpu_env "$host" "$rocr_ordinal"
  configure_transport_env "$rdma_hca" "$rdma_iface" "$rdma_gid_index"

  [[ -x $PYTHON ]]
  [[ -r $NCCL_NET_PLUGIN ]]
  [[ -x $FI_INFO ]]
  [[ -d $SCRIPT_DIR ]]
  [[ -e /dev/kfd ]]

  echo "[$host] ps aux (relevant processes)"
  process_list=$(ps aux | awk '
    /rdma_correctness[.]py|torch[.]distributed[.]run/ { print }
  ')
  if [[ -n $process_list ]]; then
    printf '%s\n' "$process_list"
    echo "[$host] refusing to overlap an existing correctness/torchrun process" >&2
    return 1
  fi
  echo "[$host] none"

  echo "[$host] rocm-smi --showpids"
  rocm_smi_output=$(rocm-smi --showpids 2>&1)
  printf '%s\n' "$rocm_smi_output"
  if ! grep -q "No KFD PIDs currently running" <<<"$rocm_smi_output"; then
    echo "[$host] refusing to use a GPU with an existing KFD client" >&2
    return 1
  fi

  rocminfo_output=$(rocminfo 2>&1)
  if grep -q "AMD Radeon Pro V620" <<<"$rocminfo_output"; then
    echo "[$host] V620 remained visible after ROCR filtering" >&2
    return 1
  fi
  grep -q "Name:[[:space:]]*gfx1151" <<<"$rocminfo_output"
  grep -q "Marketing Name:[[:space:]]*AMD Radeon 8060S Graphics" \
    <<<"$rocminfo_output"

  "$PYTHON" - <<'PY'
import os
import torch

assert torch.cuda.device_count() == 1, torch.cuda.device_count()
props = torch.cuda.get_device_properties(0)
assert props.name == "AMD Radeon 8060S Graphics", props
assert props.gcnArchName.startswith("gfx1151"), props
print(
    "torch device preflight:"
    f" count=1 name={props.name!r} arch={props.gcnArchName!r}"
    f" ROCR_VISIBLE_DEVICES={os.environ['ROCR_VISIBLE_DEVICES']!r}"
    f" HIP_VISIBLE_DEVICES={os.environ['HIP_VISIBLE_DEVICES']!r}"
    f" HSA_OVERRIDE_GFX_VERSION={os.environ['HSA_OVERRIDE_GFX_VERSION']!r}",
    flush=True,
)
PY

  fi_info_output=$(FI_LOG_LEVEL=warn \
    FI_PROVIDER=verbs \
    FI_VERBS_DEVICE_NAME=$rdma_hca \
    FI_VERBS_IFACE=$rdma_iface \
    FI_VERBS_GID_IDX=$rdma_gid_index \
    "$FI_INFO" -p verbs -t FI_EP_RDM)
  grep -q "domain: $rdma_hca" <<<"$fi_info_output"
  echo "[$host] preflight PASS"
}

run_rank() {
  local host=$1
  local node_rank=$2
  local rocr_ordinal=$3
  local rdma_hca=$4
  local rdma_iface=$5
  local rdma_gid_index=$6
  local run_id=$7
  local log_dir=$LOG_ROOT/$run_id
  local log_file=$log_dir/rank-$node_rank.log

  configure_gpu_env "$host" "$rocr_ordinal"
  configure_transport_env "$rdma_hca" "$rdma_iface" "$rdma_gid_index"
  export EXPERT_NODES=2
  export PYTHONPATH=$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}

  mkdir -p "$log_dir"
  exec >"$log_file" 2>&1
  echo "host=$host rank=$node_rank log=$log_file"
  env | sort | grep -E \
    '^(EXPERT_NODES|FI_|GLOO_|HIP_VISIBLE|HSA_OVERRIDE|NCCL_|OFI_|ROCR_VISIBLE).*='
  exec "$PYTHON" -m torch.distributed.run \
    --nnodes=4 \
    --nproc-per-node=1 \
    --node-rank="$node_rank" \
    --master-addr="$MASTER_ADDR" \
    --master-port="$MASTER_PORT" \
    --rdzv-id="$run_id" \
    "$SCRIPT_DIR/rdma_correctness.py" \
    --timeout-ms=120000
}

if [[ ${1-} == --preflight ]]; then
  preflight "$2" "$3" "$4" "$5" "$6"
  exit
fi

if [[ ${1-} == --rank ]]; then
  run_rank "$2" "$3" "$4" "$5" "$6" "$7" "$8"
  exit
fi

run_id=${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$$}
if [[ ! $run_id =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "RUN_ID must contain only letters, digits, dot, underscore, or hyphen" >&2
  exit 2
fi
specs=(
  "strix-3:0:4:mlx5_0:enp71s0f0np0:3"
  "strix-4:1:0:mlx5_1:cx5fabric0:3"
  "strix-3:2:4:mlx5_0:enp71s0f0np0:3"
  "strix-4:3:0:mlx5_1:cx5fabric0:3"
)

echo "Run ID: $run_id"
echo "Logs: $LOG_ROOT/$run_id on strix-3 and strix-4"
echo "Transport: OFI verbs/RXM strix-3=mlx5_0/enp71s0f0np0/gid3 strix-4=mlx5_1/cx5fabric0/gid3"

fabric_addr_added=0
if ! ssh -o BatchMode=yes strix-3 \
  "ip -4 address show dev '$STRIX3_FABRIC_IFACE' | grep -q '192\\.168\\.25\\.103/24'"; then
  ssh -o BatchMode=yes strix-3 \
    "sudo -n ip address add '$STRIX3_FABRIC_ADDR' dev '$STRIX3_FABRIC_IFACE'"
  fabric_addr_added=1
  echo "Temporarily added $STRIX3_FABRIC_ADDR to strix-3:$STRIX3_FABRIC_IFACE"
fi

cleanup() {
  if (( fabric_addr_added )); then
    ssh -o BatchMode=yes strix-3 \
      "sudo -n ip address del '$STRIX3_FABRIC_ADDR' dev '$STRIX3_FABRIC_IFACE'" \
      || true
    echo "Removed temporary $STRIX3_FABRIC_ADDR from strix-3:$STRIX3_FABRIC_IFACE"
  fi
  if [[ -n ${transport_log-} ]]; then
    rm -f "$transport_log"
  fi
}

stop_remote_run() {
  local host
  local remote_pids

  for host in strix-3 strix-4; do
    remote_pids=$(ssh -o BatchMode=yes "$host" \
      "ps -eo pid=,args= | awk -v marker='--rdzv-id=$run_id' \
       'index(\$0, marker) && index(\$0, \"torch.distributed.run\") { printf \"%s \", \$1 }'") \
      || true
    if [[ -n $remote_pids ]]; then
      # The rendezvous ID uniquely identifies torchrun parents from this run.
      ssh -o BatchMode=yes "$host" "kill -TERM $remote_pids" || true
    fi
  done
}

handle_signal() {
  trap - HUP INT TERM
  stop_remote_run
  exit 130
}

trap cleanup EXIT
trap handle_signal HUP INT TERM

ssh -o BatchMode=yes strix-3 bash "$SCRIPT_PATH" --preflight \
  strix-3 4 mlx5_0 enp71s0f0np0 3
ssh -o BatchMode=yes strix-4 bash "$SCRIPT_PATH" --preflight \
  strix-4 0 mlx5_1 cx5fabric0 3

pids=()
for spec in "${specs[@]}"; do
  IFS=: read -r host rank ordinal hca iface gid <<<"$spec"
  ssh -o BatchMode=yes "$host" bash \
    "$SCRIPT_PATH" --rank "$host" "$rank" "$ordinal" \
    "$hca" "$iface" "$gid" "$run_id" &
  pids+=("$!")
done

overall_status=0
set +e
for index in "${!pids[@]}"; do
  IFS=: read -r host rank ordinal hca iface gid <<<"${specs[$index]}"
  wait "${pids[$index]}"
  status=$?
  echo "$host rank $rank exit status: $status"
  if (( status != 0 )); then
    overall_status=1
  fi
done
set -e

for spec in "${specs[@]}"; do
  IFS=: read -r host rank ordinal hca iface gid <<<"$spec"
  log_file=$LOG_ROOT/$run_id/rank-$rank.log
  echo "===== $host rank $rank device/result ====="
  ssh -o BatchMode=yes "$host" \
    "grep -E '^rank $rank: (DEVICE|PASS|error:)' '$log_file' || true"
  if ! ssh -o BatchMode=yes "$host" \
    "grep -q \"^rank $rank: DEVICE count=1 .*name='AMD Radeon 8060S Graphics' arch='gfx1151' ROCR_VISIBLE_DEVICES='$ordinal' HIP_VISIBLE_DEVICES='0' HSA_OVERRIDE_GFX_VERSION='11.5.1'\" '$log_file'"; then
    echo "$host rank $rank did not prove exclusive gfx1151 selection" >&2
    overall_status=1
  fi
done

for dense_spec in "strix-3:0" "strix-4:1"; do
  IFS=: read -r host rank <<<"$dense_spec"
  log_file=$LOG_ROOT/$run_id/rank-$rank.log
  if ! ssh -o BatchMode=yes "$host" \
    "test \"\$(grep -c '^rank $rank: PASS scenario ' '$log_file')\" -eq 6 &&
     grep -q '^rank $rank: PASS all RCCL/RDMA' '$log_file'"; then
    echo "$host dense rank $rank did not pass all six scenarios" >&2
    overall_status=1
  fi
done

transport_log=$(mktemp)
for spec in "${specs[@]}"; do
  IFS=: read -r host rank ordinal hca iface gid <<<"$spec"
  log_file=$LOG_ROOT/$run_id/rank-$rank.log
  ssh -o BatchMode=yes "$host" \
    "grep -iE 'NET/OFI|AWS Libfabric|verbs|ofi_rxm|mlx5_|NET/Socket|Using network' '$log_file' || true" \
    >>"$transport_log"
done
echo "===== transport evidence ====="
tail -n 160 "$transport_log"

if ! grep -qiE 'NET/OFI|AWS Libfabric' "$transport_log"; then
  echo "OFI plugin use was not proven" >&2
  overall_status=1
fi
if ! grep -qiE 'verbs(;ofi_rxm)?|provider.*verbs' "$transport_log"; then
  echo "libfabric verbs provider use was not proven" >&2
  overall_status=1
fi
if ! grep -q "mlx5_0" "$transport_log" ||
   ! grep -q "mlx5_1" "$transport_log"; then
  echo "intended per-node ConnectX HCA use was not proven" >&2
  overall_status=1
fi
if grep -qiE 'NET/Socket|Using network Socket' "$transport_log"; then
  echo "socket data-transport fallback detected" >&2
  overall_status=1
fi

exit "$overall_status"
