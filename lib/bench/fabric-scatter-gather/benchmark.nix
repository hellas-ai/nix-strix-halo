{
  callPackage,
  lib,
  writeShellApplication,
  therock-python,
  target,
}:

let
  worker = callPackage ./. { };
  name = "fabric-scatter-gather-${target.packageSuffix}";
in
writeShellApplication {
  name = "fabric-scatter-gather-benchmark";
  runtimeInputs = [ therock-python ];
  text = ''
    node_rank="''${NODE_RANK:-}"
    master_addr="''${MASTER_ADDR:-}"
    master_port="''${MASTER_PORT:-29500}"

    usage() {
      echo "usage: fabric-scatter-gather-benchmark --node-rank N --master-addr HOST [--master-port PORT] [-- BENCHMARK_ARGS...]" >&2
    }

    while [ "$#" -gt 0 ]; do
      case "$1" in
        --node-rank)
          [ "$#" -ge 2 ] || { usage; exit 2; }
          node_rank="$2"
          shift 2
          ;;
        --master-addr)
          [ "$#" -ge 2 ] || { usage; exit 2; }
          master_addr="$2"
          shift 2
          ;;
        --master-port)
          [ "$#" -ge 2 ] || { usage; exit 2; }
          master_port="$2"
          shift 2
          ;;
        --)
          shift
          break
          ;;
        -h|--help)
          usage
          exit 0
          ;;
        *)
          echo "unknown launcher argument: $1" >&2
          usage
          exit 2
          ;;
      esac
    done

    if [ -z "$node_rank" ] || [ -z "$master_addr" ]; then
      echo "--node-rank/\$NODE_RANK and --master-addr/\$MASTER_ADDR are required" >&2
      usage
      exit 2
    fi
    case "$node_rank" in
      0|1|2|3) ;;
      *) echo "node rank must be one of 0, 1, 2, or 3" >&2; exit 2 ;;
    esac

    export NCCL_IB_DISABLE="''${NCCL_IB_DISABLE:-0}"
    export NCCL_IB_HCA="''${NCCL_IB_HCA:-mlx5}"
    export NCCL_NET_GDR_LEVEL="''${NCCL_NET_GDR_LEVEL:-0}"
    export NCCL_DEBUG="''${NCCL_DEBUG:-INFO}"
    ${lib.optionalString ((target.hsaOverride or null) != null) ''
      export HSA_OVERRIDE_GFX_VERSION="''${HSA_OVERRIDE_GFX_VERSION:-${target.hsaOverride}}"
    ''}

    exec ${therock-python}/bin/python -m torch.distributed.run \
      --nnodes=4 \
      --nproc-per-node=1 \
      --node-rank="$node_rank" \
      --rdzv-backend=c10d \
      --rdzv-id=fabric-scatter-gather \
      --rdzv-endpoint="$master_addr:$master_port" \
      --no-python \
      ${worker}/bin/fabric-scatter-gather \
      "$@"
  '';
  passthru.benchmark = {
    inherit name;
    command = [ "fabric-scatter-gather-benchmark" ];
    env = {
      NCCL_IB_DISABLE = "0";
      NCCL_IB_HCA = "mlx5";
      NCCL_NET_GDR_LEVEL = "0";
    }
    // lib.optionalAttrs ((target.hsaOverride or null) != null) {
      HSA_OVERRIDE_GFX_VERSION = target.hsaOverride;
    };
    packages = [
      "therock-python"
      "fabric-scatter-gather"
    ];
    requirements = {
      systemFeatures = [
        "benchmark"
        target.systemFeature
      ];
      hostProfiles = [ "linux-amd-kfd" ];
      sandboxPaths = [
        "/dev/dri"
        "/dev/infiniband"
        "/dev/kfd"
        "/sys/class/infiniband"
        "/sys/class/kfd"
      ];
      distributed = {
        nodes = 4;
        ranksPerNode = 1;
        launcher = "torchrun";
        manual = true;
      };
    };
    metadata = {
      kind = "fabric-scatter-gather";
      suite = "heterogeneous-moe";
      accelerator = "rocm";
      backend = "rccl";
      scenario = "four-node-rocev2-all-to-all";
      params = {
        batchSizes = [
          1
          4
          16
          64
        ];
        hidden = 4096;
        layers = 80;
        phasesPerLayer = 2;
        dtype = "bf16";
        ranks = 4;
      };
      target = {
        inherit (target)
          packageSuffix
          runtimeArch
          systemFeature
          ;
      };
      tool = {
        backend = "pytorch-rccl";
        packageRole = "therock-python";
      };
    };
  };
  meta = {
    description = "Launch the four-node gfx1151 RCCL scatter/gather benchmark";
    maintainers = with lib.maintainers; [ georgewhewell ];
    platforms = [ "x86_64-linux" ];
  };
}
