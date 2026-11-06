#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH="$SCRIPT_DIR/$(basename -- "${BASH_SOURCE[0]}")"
# shellcheck source=rdma-cluster-common.sh
source "$SCRIPT_DIR/rdma-cluster-common.sh"

LOG_ROOT=/tmp/rdma-transport-bench-logs
RDMA_SSH_KNOWN_HOSTS=${RDMA_SSH_KNOWN_HOSTS:-/home/grw/.ssh/known_hosts}
RDMA_SSH_USER=${RDMA_SSH_USER:-grw}
SSH_BASE=(
  ssh -F /dev/null -o BatchMode=yes
  -o "UserKnownHostsFile=$RDMA_SSH_KNOWN_HOSTS"
)
RSYNC_SSH="ssh -F /dev/null -o BatchMode=yes -o UserKnownHostsFile=$RDMA_SSH_KNOWN_HOSTS"
MASTER_PORT_BASE=${MASTER_PORT_BASE:-29820}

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

usage() {
  echo "usage: $0 [--shape 2|4|both] [--profile NAME|--sweep|--protocol-sweep] [-- BENCHMARK_ARGS...]"
  echo "profiles: baseline buff-1m buff-8m threads-128 threads-256 channels-2 cq-512 cq-2048 rxm-512 rxm-2048 bounce-64 sdma-off proto-simple proto-ll proto-ll128 gdr-sys gdr-read-off dmabuf-off threads-256-rxm-2048"
}

apply_profile() {
  local profile=$1

  unset NCCL_BUFFSIZE NCCL_NTHREADS
  unset NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS
  unset NCCL_PROTO NCCL_NET_GDR_READ NCCL_DMABUF_ENABLE
  unset OFI_NCCL_CQ_SIZE
  unset FI_OFI_RXM_MSG_TX_SIZE FI_OFI_RXM_MSG_RX_SIZE
  unset OFI_NCCL_RDMA_MIN_POSTED_BOUNCE_BUFFERS
  unset OFI_NCCL_RDMA_MAX_POSTED_BOUNCE_BUFFERS
  unset HSA_ENABLE_SDMA
  case "$profile" in
    baseline)
      ;;
    buff-1m)
      export NCCL_BUFFSIZE=1048576
      ;;
    buff-8m)
      export NCCL_BUFFSIZE=8388608
      ;;
    threads-128)
      export NCCL_NTHREADS=128
      ;;
    threads-256)
      export NCCL_NTHREADS=256
      ;;
    channels-2)
      export NCCL_MIN_NCHANNELS=2
      export NCCL_MAX_NCHANNELS=2
      ;;
    cq-512)
      export OFI_NCCL_CQ_SIZE=512
      ;;
    cq-2048)
      export OFI_NCCL_CQ_SIZE=2048
      ;;
    rxm-512)
      export FI_OFI_RXM_MSG_TX_SIZE=512
      export FI_OFI_RXM_MSG_RX_SIZE=512
      ;;
    rxm-2048)
      export FI_OFI_RXM_MSG_TX_SIZE=2048
      export FI_OFI_RXM_MSG_RX_SIZE=2048
      ;;
    bounce-64)
      export OFI_NCCL_RDMA_MIN_POSTED_BOUNCE_BUFFERS=64
      export OFI_NCCL_RDMA_MAX_POSTED_BOUNCE_BUFFERS=128
      ;;
    sdma-off)
      export HSA_ENABLE_SDMA=0
      ;;
    proto-simple)
      export NCCL_PROTO=Simple
      ;;
    proto-ll)
      export NCCL_PROTO=LL
      ;;
    proto-ll128)
      export NCCL_PROTO=LL128
      ;;
    gdr-sys)
      export NCCL_NET_GDR_LEVEL=SYS
      ;;
    gdr-read-off)
      export NCCL_NET_GDR_READ=0
      ;;
    dmabuf-off)
      export NCCL_DMABUF_ENABLE=0
      ;;
    threads-256-rxm-2048)
      export NCCL_NTHREADS=256
      export FI_OFI_RXM_MSG_TX_SIZE=2048
      export FI_OFI_RXM_MSG_RX_SIZE=2048
      ;;
    *)
      echo "unknown tuning profile: $profile" >&2
      return 2
      ;;
  esac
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
  local expert_nodes=$9
  local profile=${10}
  local master_addr=${11}
  local master_port=${12}
  shift 12
  local world_size=$((2 * expert_nodes))
  local log_dir=$LOG_ROOT/$run_id/"${expert_nodes}node"/"$profile"
  local log_file=$log_dir/rank-$node_rank.log

  rdma_configure_gpu_env "$host" "$rocr_ordinal"
  apply_profile "$profile"
  rdma_configure_transport_env \
    "$rdma_hca" "$rdma_iface" "$rdma_gid_index" "$world_size"
  if [[ $profile == gdr-sys ]]; then
    export NCCL_NET_GDR_LEVEL=SYS
  fi
  export PYTHONPATH=$source_dir${PYTHONPATH:+:$PYTHONPATH}

  mkdir -p "$log_dir"
  exec >"$log_file" 2>&1
  echo "host=$host rank=$node_rank shape=$expert_nodes profile=$profile log=$log_file"
  env | sort | grep -E \
    '^(FI_|GLOO_|HIP_VISIBLE|HSA_ENABLE|HSA_OVERRIDE|NCCL_|OFI_|ROCR_VISIBLE).*='
  rdma_run_command "$RDMA_TEST_PYTHON" -m torch.distributed.run \
    --nnodes="$world_size" \
    --nproc-per-node=1 \
    --node-rank="$node_rank" \
    --master-addr="$master_addr" \
    --master-port="$master_port" \
    --rdzv-id="$run_id-$expert_nodes-$profile" \
    "$source_dir/rdma_transport_benchmark.py" \
    --expert-nodes="$expert_nodes" \
    --json-output="$log_dir/result.json" \
    "$@"
}

if [[ ${1-} == --discover ]]; then
  discover "$2" "$3"
  exit
fi

if [[ ${1-} == --preflight ]]; then
  rdma_preflight "$2" "$3" "$4" "$5" "$6" "$7" "$8"
  exit
fi

if [[ ${1-} == --rank ]]; then
  run_rank "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$9" \
    "${10}" "${11}" "${12}" "${13}" "${@:14}"
  exit
fi

if [[ ${1-} == --check-log ]]; then
  rdma_assert_transport_log "$2" "$3"
  exit
fi

shape=both
profiles=(baseline)
benchmark_args=()
while (( $# )); do
  case "$1" in
    --shape)
      shape=$2
      shift 2
      ;;
    --profile)
      profiles=("$2")
      shift 2
      ;;
    --sweep)
      profiles=(
        baseline
        buff-1m
        buff-8m
        threads-128
        threads-256
        channels-2
        cq-512
        cq-2048
        rxm-512
        rxm-2048
        bounce-64
        sdma-off
      )
      shift
      ;;
    --protocol-sweep)
      profiles=(
        proto-simple
        proto-ll
        proto-ll128
        gdr-sys
        gdr-read-off
        dmabuf-off
        threads-256-rxm-2048
      )
      shift
      ;;
    --)
      shift
      benchmark_args=("$@")
      break
      ;;
    -h|--help)
      usage
      exit
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done
case "$shape" in
  2) shapes=(2) ;;
  4) shapes=(4) ;;
  both) shapes=(2 4) ;;
  *)
    echo "--shape must be 2, 4, or both" >&2
    exit 2
    ;;
esac
for profile in "${profiles[@]}"; do
  apply_profile "$profile"
done
# Profile validation above leaves variables set in the orchestrator only; the
# remote rank applies its profile again from a clean SSH environment.
unset NCCL_BUFFSIZE NCCL_NTHREADS NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS
unset NCCL_PROTO NCCL_NET_GDR_READ NCCL_DMABUF_ENABLE
unset OFI_NCCL_CQ_SIZE FI_OFI_RXM_MSG_TX_SIZE FI_OFI_RXM_MSG_RX_SIZE
unset OFI_NCCL_RDMA_MIN_POSTED_BOUNCE_BUFFERS
unset OFI_NCCL_RDMA_MAX_POSTED_BOUNCE_BUFFERS HSA_ENABLE_SDMA

run_id=${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$$}
if [[ ! $run_id =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "RUN_ID must contain only letters, digits, dot, underscore, or hyphen" >&2
  exit 2
fi

all_hosts=(strix-1 strix-2 strix-3 strix-4)
all_addresses=(192.168.25.105 192.168.25.102 192.168.25.103 192.168.25.104)
remote_dirs=()
all_specs=()
added_addresses=()
added_routes=()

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
}

stop_remote_run() {
  local host
  local remote_pids

  for host in "${all_hosts[@]}"; do
    remote_pids=$(rdma_ssh "$host" \
      "ps -eo pid=,comm=,args= | awk -v marker='--rdzv-id=$run_id-' \
       'index(\$0, marker) && \$2 == \"pt_elastic\" { printf \"%s \", \$1 }'") \
      || true
    if [[ -n $remote_pids ]]; then
      # The run ID prefix identifies only torchrun parents from this benchmark.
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

echo "Benchmark run ID: $run_id"
echo "Logs: $LOG_ROOT/$run_id/<shape>/<profile> on participating nodes"

for index in "${!all_hosts[@]}"; do
  host=${all_hosts[$index]}
  address=${all_addresses[$index]}
  remote_dir=$(ensure_remote_tree "$host")
  remote_dirs+=("$remote_dir")
  discovery=$(rdma_ssh "$host" bash \
    "$remote_dir/bench-rdma-transport.sh" --discover "$host" "$address")
  IFS='|' read -r ordinal hca iface gid missing <<<"$discovery"
  if [[ $missing == 1 ]]; then
    rdma_ssh "$host" \
      "sudo -n ip address add '$address/24' dev '$iface'"
    added_addresses+=("$host|$iface|$address")
    echo "Temporarily added $address/24 to $host:$iface"
  fi
  all_specs+=("$host|$ordinal|$hca|$iface|$gid|$address|$remote_dir")
  echo "$host: ROCr=$ordinal HCA=$hca iface=$iface GID=$gid IP=$address"
done

IFS='|' read -r host ordinal hca iface gid address remote_dir \
  <<<"${all_specs[0]}"
for destination in "${all_addresses[@]:1}"; do
  rdma_ssh "$host" \
    "sudo -n ip route add '$destination/32' dev '$iface' src '$address'"
  added_routes+=("$host|$iface|$destination|$address")
  echo "Temporarily routed $destination/32 through $host:$iface source $address"
done

overall_status=0
profile_index=0
for expert_nodes in "${shapes[@]}"; do
  if (( expert_nodes == 2 )); then
    node_indexes=(2 3)
    master_addr=192.168.25.103
  else
    node_indexes=(0 1 2 3)
    master_addr=192.168.25.105
  fi
  world_size=$((2 * expert_nodes))

  for node_index in "${node_indexes[@]}"; do
    IFS='|' read -r host ordinal hca iface gid address remote_dir \
      <<<"${all_specs[$node_index]}"
    rdma_ssh "$host" bash \
      "$remote_dir/bench-rdma-transport.sh" \
      --preflight "$host" "$ordinal" "$hca" "$iface" "$gid" \
      "$address" "$world_size"
  done

  for profile in "${profiles[@]}"; do
    profile_index=$((profile_index + 1))
    master_port=$((MASTER_PORT_BASE + profile_index))
    rank_specs=()
    for node in "${!node_indexes[@]}"; do
      node_index=${node_indexes[$node]}
      IFS='|' read -r host ordinal hca iface gid address remote_dir \
        <<<"${all_specs[$node_index]}"
      rank_specs+=("$host|$node|$ordinal|$hca|$iface|$gid|$remote_dir")
      rank_specs+=(
        "$host|$((expert_nodes + node))|$ordinal|$hca|$iface|$gid|$remote_dir"
      )
    done

    echo "===== ${expert_nodes}-node profile=$profile port=$master_port ====="
    pids=()
    for spec in "${rank_specs[@]}"; do
      IFS='|' read -r host rank ordinal hca iface gid remote_dir <<<"$spec"
      rdma_ssh "$host" bash \
        "$remote_dir/bench-rdma-transport.sh" \
        --rank "$host" "$rank" "$ordinal" "$hca" "$iface" "$gid" \
        "$run_id" "$remote_dir" "$expert_nodes" "$profile" \
        "$master_addr" "$master_port" "${benchmark_args[@]}" &
      pids+=("$!")
    done

    profile_status=0
    set +e
    for index in "${!pids[@]}"; do
      wait "${pids[$index]}"
      status=$?
      IFS='|' read -r host rank ordinal hca iface gid remote_dir \
        <<<"${rank_specs[$index]}"
      echo "$host rank $rank exit status: $status"
      if (( status != 0 )); then
        profile_status=1
      fi
    done
    set -e

    for spec in "${rank_specs[@]}"; do
      IFS='|' read -r host rank ordinal hca iface gid remote_dir <<<"$spec"
      log_file=$LOG_ROOT/$run_id/"${expert_nodes}node"/"$profile"/rank-$rank.log
      if ! rdma_ssh "$host" \
        "grep -q \"^rank $rank: DEVICE count=1 .*name='AMD Radeon 8060S Graphics' arch='gfx1151' ROCR_VISIBLE_DEVICES='$ordinal' HIP_VISIBLE_DEVICES='0' HSA_OVERRIDE_GFX_VERSION='11.5.1'\" '$log_file'"; then
        echo "$host rank $rank did not prove exclusive gfx1151 selection" >&2
        profile_status=1
      fi
      if ! rdma_ssh "$host" bash \
        "$remote_dir/bench-rdma-transport.sh" \
        --check-log "$log_file" "$hca"; then
        echo "$host rank $rank did not prove the required OFI verbs path" >&2
        profile_status=1
      fi
    done

    rank0_spec=${rank_specs[0]}
    IFS='|' read -r rank0_host _rank ordinal hca iface gid remote_dir \
      <<<"$rank0_spec"
    rank0_log=$LOG_ROOT/$run_id/"${expert_nodes}node"/"$profile"/rank-0.log
    echo "===== ${expert_nodes}-node profile=$profile results ====="
    rdma_ssh "$rank0_host" \
      "grep -E '^(RAW|LINK|PROTOCOL|ACCEPTANCE|RESULT) ' '$rank0_log' || true"
    if (( profile_status != 0 )); then
      overall_status=1
      echo "${expert_nodes}-node profile=$profile FAILED or missed an acceptance bar" >&2
    fi
  done
done

for host in "${all_hosts[@]}"; do
  echo "===== $host post-run GPU/process state ====="
  rdma_ssh "$host" \
    "ps aux | awk '/rdma_transport_benchmark[.]py|torch[.]distributed[.]run/ { print }'; rocm-smi --showpids 2>&1"
done

if (( overall_status != 0 )); then
  echo "One or more benchmark profiles failed; no failing profile is a winner" >&2
  exit 1
fi
echo "All requested benchmark profiles completed and every evaluated acceptance bar passed"
