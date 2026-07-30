#!/usr/bin/env bash

# Shared, source-only helpers for the Strix Halo RCCL/OFI hardware tests.
# Callers keep orchestration and result policy in their own scripts.

RDMA_TEST_PYTHON=${RDMA_TEST_PYTHON:-/nix/store/nmqsgn06cx80aznabw6rz323y9zxp8m3-therock-python-gfx1151-7.15.0a20260719/bin/python}
RDMA_TEST_NCCL_PLUGIN=${RDMA_TEST_NCCL_PLUGIN:-/nix/store/pn5aqxfnmgfalpqf54hjs8f4bfmjkfrd-aws-ofi-nccl-1.20.0/lib/librccl-net.so}
RDMA_TEST_FI_INFO=${RDMA_TEST_FI_INFO:-/nix/store/mcccxx2zn3v1wslhx5lgbafzy456l08i-libfabric-2.6.0/bin/fi_info}
RDMA_TEST_STAGED_STORE=${RDMA_TEST_STAGED_STORE:-/tmp/rdma-runtime-root/nix/store}
RDMA_TEST_RUNTIME_ENTER=${RDMA_TEST_RUNTIME_ENTER:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/rdma-runtime-enter.py}

rdma_run_command() {
  if [[ -d $RDMA_TEST_STAGED_STORE ]]; then
    RDMA_TEST_STAGED_STORE=$RDMA_TEST_STAGED_STORE \
      /run/current-system/sw/bin/unshare -Ur -m \
      /etc/profiles/per-user/grw/bin/python3 \
      "$RDMA_TEST_RUNTIME_ENTER" "$@"
  else
    "$@"
  fi
}

rdma_runtime_path_exists() {
  local path=$1

  if [[ -d $RDMA_TEST_STAGED_STORE ]]; then
    [[ -e $RDMA_TEST_STAGED_STORE/${path#/nix/store/} ]]
  else
    [[ -e $path ]]
  fi
}

rdma_configure_gpu_env() {
  local host=$1
  local rocr_ordinal=$2

  export ROCR_VISIBLE_DEVICES=$rocr_ordinal
  # HIP renumbers after the ROCr filter.  Exactly one GPU must become cuda:0.
  export HIP_VISIBLE_DEVICES=0
  export HSA_OVERRIDE_GFX_VERSION=11.5.1
  unset HSA_OVERRIDE_GFX_VERSION_{1..16}
  if [[ $host == strix-3 ]]; then
    # The global override is applied before ROCr visibility on this host.
    # Preserve the native version of KFD nodes 1--4 so the selected KFD node 5
    # is the only agent receiving the gfx1151 override.
    export HSA_OVERRIDE_GFX_VERSION_1=10.3.0
    export HSA_OVERRIDE_GFX_VERSION_2=10.3.0
    export HSA_OVERRIDE_GFX_VERSION_3=10.3.0
    export HSA_OVERRIDE_GFX_VERSION_4=10.3.0
  fi
}

rdma_configure_transport_env() {
  local rdma_hca=$1
  local rdma_iface=$2
  local rdma_gid_index=$3
  local world_size=$4

  export NCCL_NET_PLUGIN=$RDMA_TEST_NCCL_PLUGIN
  export NCCL_NET="AWS Libfabric"
  export FI_PROVIDER=verbs
  export FI_VERBS_DEVICE_NAME=$rdma_hca
  export FI_VERBS_IFACE=$rdma_iface
  export FI_VERBS_GID_IDX=$rdma_gid_index
  export OFI_NCCL_CQ_SIZE=${OFI_NCCL_CQ_SIZE:-1024}
  export OFI_NCCL_PROGRESS_MODEL=${OFI_NCCL_PROGRESS_MODEL:-MANUAL}
  export FI_OFI_RXM_DATA_AUTO_PROGRESS=${FI_OFI_RXM_DATA_AUTO_PROGRESS:-0}
  export FI_UNIVERSE_SIZE=$world_size
  export NCCL_SOCKET_IFNAME=$rdma_iface
  export GLOO_SOCKET_IFNAME=$rdma_iface
  export NCCL_NET_GDR_LEVEL=0
  export NCCL_IB_HCA=$rdma_hca
  export NCCL_IB_DISABLE=0
  export NCCL_IB_GID_INDEX=$rdma_gid_index
  export NCCL_MULTI_RANK_GPU_ENABLE=1
  # Two ranks deliberately share one PCI GPU.  Additional auto-generated
  # rings were malformed on this topology; one channel is the validated base.
  export NCCL_MIN_NCHANNELS=${NCCL_MIN_NCHANNELS:-1}
  export NCCL_MAX_NCHANNELS=${NCCL_MAX_NCHANNELS:-1}
  export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
  export NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,NET,ENV}
  export FI_LOG_LEVEL=${FI_LOG_LEVEL:-warn}
  export FI_LOG_PROV=${FI_LOG_PROV:-verbs,ofi_rxm}
}

rdma_discover_gpu_ordinal() {
  local ordinals

  # ROCr ordinals count GPU agents, not DRM card numbers.  Keep raw discovery
  # out of process logs; every launched process repeats a filtered check.
  ordinals=$(env -u ROCR_VISIBLE_DEVICES -u HIP_VISIBLE_DEVICES \
    -u HSA_OVERRIDE_GFX_VERSION rocminfo 2>/dev/null |
    awk '
      $1 == "Name:" && $2 ~ /^gfx[0-9]+$/ {
        if ($2 == "gfx1151") print gpu_ordinal + 0
        gpu_ordinal++
      }
    ')
  if [[ $(wc -w <<<"$ordinals") -ne 1 ]]; then
    echo "expected exactly one gfx1151 ROCr agent; ordinals=$ordinals" >&2
    return 1
  fi
  printf '%s\n' "$ordinals"
}

rdma_discover_fabric() {
  local host=$1
  local expected_ip=$2
  local iface
  local hca
  local missing=0
  local -a candidates=()
  local -a mlx_paths=()

  iface=$(ip -o -4 address show |
    awk -v target="$expected_ip/24" '$4 == target { print $2; exit }')
  if [[ -n $iface ]]; then
    mlx_paths=("/sys/class/net/$iface/device/infiniband/"/mlx5_*)
    if [[ ! -d ${mlx_paths[0]} ]]; then
      # The address may currently live on the USB4/management interface.
      # It does not select the required ConnectX data path.
      iface=
    fi
  fi
  if [[ -z $iface ]]; then
    missing=1
    # Prefer the two already validated names when present.  Otherwise require
    # exactly one active mlx5 netdev; ambiguity is a hard stop, not a guess.
    case "$host" in
      strix-3)
        [[ -d /sys/class/net/enp71s0f0np0 ]] &&
          candidates+=(enp71s0f0np0)
        ;;
      strix-4)
        [[ -d /sys/class/net/cx5fabric0 ]] &&
          candidates+=(cx5fabric0)
        ;;
    esac
    if (( ${#candidates[@]} == 0 )); then
      for hca_path in /sys/class/infiniband/mlx5_*; do
        [[ -d $hca_path ]] || continue
        [[ $(<"$hca_path/ports/1/state") == 4:* ]] || continue
        for net_path in "$hca_path"/device/net/*; do
          [[ -d $net_path ]] || continue
          iface=${net_path##*/}
          [[ $(<"/sys/class/net/$iface/operstate") == up ]] || continue
          candidates+=("$iface")
        done
      done
    fi
    mapfile -t candidates < <(printf '%s\n' "${candidates[@]}" | sort -u)
    if (( ${#candidates[@]} != 1 )); then
      echo "cannot safely choose the $expected_ip fabric netdev on $host; active mlx5 candidates: ${candidates[*]-none}" >&2
      return 1
    fi
    iface=${candidates[0]}
  fi

  mapfile -t hcas < <(
    for path in "/sys/class/net/$iface/device/infiniband/"*; do
      [[ -d $path ]] && basename "$path"
    done
  )
  if (( ${#hcas[@]} != 1 )); then
    echo "expected one RDMA HCA behind $host:$iface; got ${hcas[*]-none}" >&2
    return 1
  fi
  hca=${hcas[0]}
  [[ $hca == mlx5_* ]] || {
    echo "$host:$iface resolved to non-mlx5 HCA $hca" >&2
    return 1
  }
  printf '%s|%s|3|%s\n' "$hca" "$iface" "$missing"
}

rdma_verify_gid() {
  local hca=$1
  local iface=$2
  local gid_index=$3
  local expected_ip=$4
  local octet1 octet2 octet3 octet4
  local expected_suffix
  local gid
  local gid_type
  local gid_netdev

  IFS=. read -r octet1 octet2 octet3 octet4 <<<"$expected_ip"
  printf -v expected_suffix '%02x%02x:%02x%02x' \
    "$octet1" "$octet2" "$octet3" "$octet4"
  gid=$(<"/sys/class/infiniband/$hca/ports/1/gids/$gid_index")
  gid_type=$(<"/sys/class/infiniband/$hca/ports/1/gid_attrs/types/$gid_index")
  gid_netdev=$(<"/sys/class/infiniband/$hca/ports/1/gid_attrs/ndevs/$gid_index")
  [[ $gid_type == "RoCE v2" ]]
  [[ $gid_netdev == "$iface" ]]
  [[ ${gid,,} == *":ffff:$expected_suffix" ]]
}

rdma_preflight() {
  local host=$1
  local rocr_ordinal=$2
  local rdma_hca=$3
  local rdma_iface=$4
  local rdma_gid_index=$5
  local expected_ip=$6
  local world_size=$7
  local process_list
  local rocm_smi_output
  local rocminfo_output
  local fi_info_output

  rdma_configure_gpu_env "$host" "$rocr_ordinal"
  rdma_configure_transport_env \
    "$rdma_hca" "$rdma_iface" "$rdma_gid_index" "$world_size"

  rdma_runtime_path_exists "$RDMA_TEST_PYTHON"
  rdma_runtime_path_exists "$RDMA_TEST_NCCL_PLUGIN"
  rdma_runtime_path_exists "$RDMA_TEST_FI_INFO"
  [[ -e /dev/kfd ]]
  ip -4 address show dev "$rdma_iface" |
    grep -q "inet $expected_ip/24"
  rdma_verify_gid "$rdma_hca" "$rdma_iface" "$rdma_gid_index" "$expected_ip"

  echo "[$host] fabric"
  ip -details link show dev "$rdma_iface"
  ibv_devinfo -d "$rdma_hca" -i 1

  echo "[$host] ps aux (Python/distributed processes)"
  ps aux | awk '/[p]ython|[t]orchrun|[r]dma_correctness|[r]dma_transport_benchmark/ { print }'
  process_list=$(ps aux | awk '
    /rdma_correctness[.]py|rdma_transport_benchmark[.]py|torch[.]distributed[.]run/ {
      print
    }
  ')
  if [[ -n $process_list ]]; then
    echo "[$host] refusing to overlap an existing test/torchrun process" >&2
    return 1
  fi

  echo "[$host] rocm-smi --showpids"
  rocm_smi_output=$(rocm-smi --showpids 2>&1)
  printf '%s\n' "$rocm_smi_output"
  if ! grep -q "No KFD PIDs currently running" <<<"$rocm_smi_output"; then
    echo "[$host] refusing to use an iGPU with an existing KFD client" >&2
    return 1
  fi

  rocminfo_output=$(rocminfo 2>&1)
  if grep -qiE 'Radeon Pro|0x73a1|gfx1030' <<<"$rocminfo_output"; then
    echo "[$host] a prohibited accelerator remained visible after ROCr filtering" >&2
    return 1
  fi
  [[ $(grep -c "Name:[[:space:]]*gfx1151" <<<"$rocminfo_output") -eq 1 ]]
  grep -q "Marketing Name:[[:space:]]*AMD Radeon 8060S Graphics" \
    <<<"$rocminfo_output"

  rdma_run_command "$RDMA_TEST_PYTHON" - <<'PY'
import os
import torch

assert torch.cuda.device_count() == 1, torch.cuda.device_count()
props = torch.cuda.get_device_properties(0)
assert props.name == "AMD Radeon 8060S Graphics", props
assert props.gcnArchName.startswith("gfx1151"), props
assert torch.distributed.is_nccl_available()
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
    rdma_run_command "$RDMA_TEST_FI_INFO" -p verbs -t FI_EP_RDM)
  grep -q "domain: $rdma_hca" <<<"$fi_info_output"
  echo "[$host] preflight PASS ordinal=$rocr_ordinal hca=$rdma_hca iface=$rdma_iface gid=$rdma_gid_index ip=$expected_ip"
}

rdma_assert_transport_log() {
  local log_file=$1
  local hca=$2

  grep -qiE 'Selected provider is verbs;ofi_rxm|provider.*verbs.*ofi_rxm' \
    "$log_file"
  grep -q "Using network AWS Libfabric" "$log_file"
  grep -q "via NET/AWS Libfabric" "$log_file"
  grep -q "$hca" "$log_file"
  ! grep -q "NET/Socket" "$log_file"
  ! grep -qiE 'Radeon Pro|0x73a1|gfx1030' "$log_file"
}
