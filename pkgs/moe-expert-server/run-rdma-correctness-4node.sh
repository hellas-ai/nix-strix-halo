#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH="$SCRIPT_DIR/$(basename -- "${BASH_SOURCE[0]}")"
# shellcheck source=rdma-cluster-common.sh
source "$SCRIPT_DIR/rdma-cluster-common.sh"

LOG_ROOT=/tmp/rdma-4node-logs
# strix-1 already owns .101/24 on its USB4/management interface.  A distinct
# address keeps both the rendezvous and RoCE traffic on the ConnectX netdev.
MASTER_ADDR=192.168.25.105
MASTER_PORT=${MASTER_PORT:-29720}
WORLD_SIZE=8
RDMA_SSH_KNOWN_HOSTS=${RDMA_SSH_KNOWN_HOSTS:-/home/grw/.ssh/known_hosts}
RDMA_SSH_USER=${RDMA_SSH_USER:-grw}
SSH_BASE=(
  ssh -F /dev/null -o BatchMode=yes
  -o "UserKnownHostsFile=$RDMA_SSH_KNOWN_HOSTS"
)
RSYNC_SSH="ssh -F /dev/null -o BatchMode=yes -o UserKnownHostsFile=$RDMA_SSH_KNOWN_HOSTS"

rdma_mgmt_address() {
  case "$1" in
    strix-1) echo 192.168.23.136 ;;
    strix-2) echo 192.168.23.192 ;;
    strix-3) echo 192.168.23.25 ;;
    strix-4) echo 192.168.23.26 ;;
    *) return 2 ;;
  esac
}

rdma_ssh() {
  local host=$1
  shift
  "${SSH_BASE[@]}" -o "HostKeyAlias=$host" \
    "$RDMA_SSH_USER@$(rdma_mgmt_address "$host")" "$@"
}

discover() {
  local host=$1
  local expected_ip=$2
  local ordinal
  local fabric

  ordinal=$(rdma_discover_gpu_ordinal)
  fabric=$(rdma_discover_fabric "$host" "$expected_ip")
  printf '%s|%s\n' "$ordinal" "$fabric"
}

run_rank() {
  local host=$1
  local node_rank=$2
  local rocr_ordinal=$3
  local rdma_hca=$4
  local rdma_iface=$5
  local rdma_gid_index=$6
  local run_id=$7
  local source_dir=$8
  local log_dir=$LOG_ROOT/$run_id
  local log_file=$log_dir/rank-$node_rank.log

  rdma_configure_gpu_env "$host" "$rocr_ordinal"
  rdma_configure_transport_env \
    "$rdma_hca" "$rdma_iface" "$rdma_gid_index" "$WORLD_SIZE"
  # The original eight-rank shape deliberately exercises the default value.
  unset EXPERT_NODES
  export PYTHONPATH=$source_dir${PYTHONPATH:+:$PYTHONPATH}

  mkdir -p "$log_dir"
  exec >"$log_file" 2>&1
  echo "host=$host rank=$node_rank log=$log_file"
  env | sort | grep -E \
    '^(FI_|GLOO_|HIP_VISIBLE|HSA_OVERRIDE|NCCL_|OFI_|ROCR_VISIBLE).*='
  rdma_run_command "$RDMA_TEST_PYTHON" -m torch.distributed.run \
    --nnodes="$WORLD_SIZE" \
    --nproc-per-node=1 \
    --node-rank="$node_rank" \
    --master-addr="$MASTER_ADDR" \
    --master-port="$MASTER_PORT" \
    --rdzv-id="$run_id" \
    "$source_dir/rdma_correctness.py" \
    --timeout-ms=180000
}

if [[ ${1-} == --discover ]]; then
  discover "$2" "$3"
  exit
fi

if [[ ${1-} == --preflight ]]; then
  rdma_preflight "$2" "$3" "$4" "$5" "$6" "$7" "$WORLD_SIZE"
  exit
fi

if [[ ${1-} == --rank ]]; then
  run_rank "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$9"
  exit
fi

if [[ ${1-} == --check-log ]]; then
  rdma_assert_transport_log "$2" "$3"
  exit
fi

run_id=${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$$}
if [[ ! $run_id =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "RUN_ID must contain only letters, digits, dot, underscore, or hyphen" >&2
  exit 2
fi

hosts=(strix-1 strix-2 strix-3 strix-4)
addresses=(192.168.25.105 192.168.25.102 192.168.25.103 192.168.25.104)
remote_dirs=()
node_specs=()
added_addresses=()
added_routes=()
transport_log=

cleanup() {
  local entry
  local host
  local iface
  local address
  local destination

  for entry in "${added_routes[@]-}"; do
    [[ -n $entry ]] || continue
    IFS='|' read -r host iface destination address <<<"$entry"
    rdma_ssh "$host" \
      "sudo -n ip route del '$destination/32' dev '$iface' src '$address'" ||
      true
    echo "Removed temporary route $destination/32 from $host:$iface"
  done

  for entry in "${added_addresses[@]-}"; do
    [[ -n $entry ]] || continue
    IFS='|' read -r host iface address <<<"$entry"
    rdma_ssh "$host" \
      "sudo -n ip address del '$address/24' dev '$iface'" || true
    echo "Removed temporary $address/24 from $host:$iface"
  done
  if [[ -n $transport_log ]]; then
    rm -f "$transport_log"
  fi
}

stop_remote_run() {
  local host
  local remote_pids

  for host in "${hosts[@]}"; do
    remote_pids=$(rdma_ssh "$host" \
      "ps -eo pid=,comm=,args= | awk -v marker='--rdzv-id=$run_id' \
       'index(\$0, marker) && \$2 == \"pt_elastic\" { printf \"%s \", \$1 }'") \
      || true
    if [[ -n $remote_pids ]]; then
      # The rendezvous ID identifies only torchrun parents launched by this run.
      rdma_ssh "$host" "kill -TERM $remote_pids" || true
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

ensure_remote_tree() {
  local host=$1
  local remote_dir=/tmp/moe-expert-server-test-"${USER}"
  local ssh_status

  set +e
  rdma_ssh "$host" test -r "$SCRIPT_PATH"
  ssh_status=$?
  set -e
  if (( ssh_status == 0 )); then
    printf '%s\n' "$SCRIPT_DIR"
    return
  fi
  if (( ssh_status != 1 )); then
    return "$ssh_status"
  fi
  rdma_ssh "$host" mkdir -p "$remote_dir"
  rsync -a \
    --exclude __pycache__ \
    -e "$RSYNC_SSH -o HostKeyAlias=$host" \
    "$SCRIPT_DIR/" \
    "$RDMA_SSH_USER@$(rdma_mgmt_address "$host"):$remote_dir/"
  printf '%s\n' "$remote_dir"
}

echo "Run ID: $run_id"
echo "Logs: $LOG_ROOT/$run_id on each of strix-1..strix-4"
echo "Master: strix-1 ($MASTER_ADDR:$MASTER_PORT)"

for index in "${!hosts[@]}"; do
  host=${hosts[$index]}
  address=${addresses[$index]}
  remote_dir=$(ensure_remote_tree "$host")
  remote_dirs+=("$remote_dir")
  discovery=$(rdma_ssh "$host" bash \
    "$remote_dir/run-rdma-correctness-4node.sh" \
    --discover "$host" "$address")
  IFS='|' read -r ordinal hca iface gid missing <<<"$discovery"
  if [[ -z ${ordinal-} || -z ${hca-} || -z ${iface-} || -z ${gid-} ]]; then
    echo "invalid discovery result from $host: $discovery" >&2
    exit 1
  fi
  if [[ $missing == 1 ]]; then
    rdma_ssh "$host" \
      "sudo -n ip address add '$address/24' dev '$iface'"
    added_addresses+=("$host|$iface|$address")
    echo "Temporarily added $address/24 to $host:$iface"
  fi
  node_specs+=("$host|$ordinal|$hca|$iface|$gid|$address|$remote_dir")
  echo "$host: ROCr=$ordinal HCA=$hca iface=$iface GID=$gid IP=$address"
done

# strix-1 also has 192.168.25.101/24 on eno1.  Host routes keep connection
# setup for every remote RoCE endpoint on its mlx5_1 netdev without touching
# that user-owned address or route.
IFS='|' read -r host ordinal hca iface gid address remote_dir \
  <<<"${node_specs[0]}"
for destination in "${addresses[@]:1}"; do
  rdma_ssh "$host" \
    "sudo -n ip route add '$destination/32' dev '$iface' src '$address'"
  added_routes+=("$host|$iface|$destination|$address")
  echo "Temporarily routed $destination/32 through $host:$iface source $address"
done

for spec in "${node_specs[@]}"; do
  IFS='|' read -r host ordinal hca iface gid address remote_dir <<<"$spec"
  rdma_ssh "$host" bash \
    "$remote_dir/run-rdma-correctness-4node.sh" \
    --preflight "$host" "$ordinal" "$hca" "$iface" "$gid" "$address"
done

rank_specs=()
for node in "${!node_specs[@]}"; do
  IFS='|' read -r host ordinal hca iface gid address remote_dir \
    <<<"${node_specs[$node]}"
  rank_specs+=("$host|$node|$ordinal|$hca|$iface|$gid|$remote_dir")
  rank_specs+=("$host|$((4 + node))|$ordinal|$hca|$iface|$gid|$remote_dir")
done

pids=()
for spec in "${rank_specs[@]}"; do
  IFS='|' read -r host rank ordinal hca iface gid remote_dir <<<"$spec"
  rdma_ssh "$host" bash \
    "$remote_dir/run-rdma-correctness-4node.sh" \
    --rank "$host" "$rank" "$ordinal" "$hca" "$iface" "$gid" \
    "$run_id" "$remote_dir" &
  pids+=("$!")
done

overall_status=0
set +e
for index in "${!pids[@]}"; do
  IFS='|' read -r host rank ordinal hca iface gid remote_dir \
    <<<"${rank_specs[$index]}"
  wait "${pids[$index]}"
  status=$?
  echo "$host rank $rank exit status: $status"
  if (( status != 0 )); then
    overall_status=1
  fi
done
set -e

for spec in "${rank_specs[@]}"; do
  IFS='|' read -r host rank ordinal hca iface gid remote_dir <<<"$spec"
  log_file=$LOG_ROOT/$run_id/rank-$rank.log
  echo "===== $host rank $rank device/result ====="
  rdma_ssh "$host" \
    "grep -E '^rank $rank: (DEVICE|PASS|error:)' '$log_file' || true"
  if ! rdma_ssh "$host" \
    "grep -q \"^rank $rank: DEVICE count=1 .*name='AMD Radeon 8060S Graphics' arch='gfx1151' ROCR_VISIBLE_DEVICES='$ordinal' HIP_VISIBLE_DEVICES='0' HSA_OVERRIDE_GFX_VERSION='11.5.1'\" '$log_file'"; then
    echo "$host rank $rank did not prove exclusive gfx1151 selection" >&2
    overall_status=1
  fi
  if ! rdma_ssh "$host" bash \
    "$remote_dir/run-rdma-correctness-4node.sh" \
    --check-log "$log_file" "$hca"; then
    echo "$host rank $rank did not prove the required OFI verbs path" >&2
    overall_status=1
  fi
done

for rank in 0 1 2 3; do
  spec=${rank_specs[$((2 * rank))]}
  IFS='|' read -r host _rank ordinal hca iface gid remote_dir <<<"$spec"
  log_file=$LOG_ROOT/$run_id/rank-$rank.log
  if ! rdma_ssh "$host" \
    "test \"\$(grep -c '^rank $rank: PASS scenario ' '$log_file')\" -eq 6 &&
     grep -q '^rank $rank: PASS all RCCL/RDMA' '$log_file'"; then
    echo "$host dense rank $rank did not pass all six scenarios" >&2
    overall_status=1
  fi
done

transport_log=$(mktemp)
for spec in "${rank_specs[@]}"; do
  IFS='|' read -r host rank ordinal hca iface gid remote_dir <<<"$spec"
  log_file=$LOG_ROOT/$run_id/rank-$rank.log
  rdma_ssh "$host" \
    "grep -iE 'AWS Libfabric|Selected provider|verbs|ofi_rxm|mlx5_|NET/Socket|Using network' '$log_file' || true" \
    >>"$transport_log"
done
echo "===== transport evidence ====="
tail -n 240 "$transport_log"

for host in "${hosts[@]}"; do
  echo "===== $host post-run GPU/process state ====="
  rdma_ssh "$host" \
    "ps aux | awk '/rdma_correctness[.]py|torch[.]distributed[.]run/ { print }'; rocm-smi --showpids 2>&1"
done

if (( overall_status != 0 )); then
  echo "RCCL/RDMA four-node correctness FAILED" >&2
  exit 1
fi
echo "RCCL/RDMA four-node correctness PASS: all dense scenarios and per-rank OFI verbs evidence verified"
