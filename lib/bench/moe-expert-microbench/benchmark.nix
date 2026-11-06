{
  pkgs,
  target,
  hostProfile ? "linux-amd-kfd",
}:

let
  benchLib = import ../lib.nix { inherit (pkgs) lib; };
  package = pkgs.callPackage ./. { };
  runner = pkgs.writeShellScript "moe-expert-${target.packageSuffix}-roofline-runner" ''
    set -euo pipefail

    ${benchLib.hipArchGuard target.runtimeArch}
    exec ${package}/bin/moe-expert-microbench \
      --experts 48 \
      --layers 80 \
      --hidden 4096 \
      --intermediate 1536 \
      --dtype fp8_e4m3 \
      --iters 7
  '';
  name = "moe-expert-${target.packageSuffix}-roofline";
  benchmark = benchLib.mkBenchmark {
    inherit
      pkgs
      name
      package
      ;
    command = [ runner ];
    env = pkgs.lib.optionalAttrs (target.hsaOverride or null != null) {
      HSA_OVERRIDE_GFX_VERSION = target.hsaOverride;
    };
    requirements = {
      systemFeatures = [ target.systemFeature ];
      hostProfiles = [ hostProfile ];
      sandboxPaths = [
        "/dev/dri"
        "/dev/kfd"
        "/sys/class/drm"
        "/sys/class/kfd"
      ];
    };
    metadata = {
      kind = "moe-expert-roofline";
      suite = "heterogeneous-moe";
      accelerator = "rocm";
      scenario = "resident-expert-weight-read";
      params = {
        experts = 48;
        layers = 80;
        hidden = 4096;
        intermediate = 1536;
        dtype = "fp8_e4m3";
        batchSizes = [
          1
          2
          4
          8
          16
          32
          64
        ];
      };
      target = {
        inherit (target)
          packageSuffix
          runtimeArch
          systemFeature
          ;
      };
      tool = {
        backend = "pytorch-rocm";
        packageRole = "therock-python";
      };
    };
    meta.platforms = [ "x86_64-linux" ];
    description = "Measure the gfx1151 resident MoE expert weight-read roofline";
  };
in
{
  benchmarks.heterogeneous-moe.${name} = benchmark;
}
