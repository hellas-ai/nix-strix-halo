{ mkRocmTarget }:

let
  rocmTargetsBySuffix = {
    gfx1010 = mkRocmTarget {
      packageSuffix = "gfx1010";
      runtimeArch = "gfx1010";
      therockTarget = "gfx101X-dgpu";
      supportsRocWmma = false;
      description = "gfx1010 ROCm target";
    };

    gfx1030 = mkRocmTarget {
      packageSuffix = "gfx1030";
      therockTarget = "gfx103X-all";
      # The source checkout is architecture-independent; share its lock graph.
      therockSourceTarget = "gfx1151";
      supportsRocWmma = false;
      description = "Radeon Pro V620 (gfx1030) ROCm target";
    };

    gfx1036 = mkRocmTarget {
      packageSuffix = "gfx1036";
      runtimeArch = "gfx1036";
      buildTargets = [ "gfx1030" ];
      hsaOverride = "10.3.0";
      therockTarget = "gfx103X-all";
      supportsRocWmma = false;
      description = "gfx1036 ROCm target built as gfx1030";
    };

    gfx1103 = mkRocmTarget {
      packageSuffix = "gfx1103";
      runtimeArch = "gfx1103";
      buildTargets = [ "gfx1102" ];
      hsaOverride = "11.0.2";
      therockTarget = "gfx110X-all";
      description = "gfx1103 ROCm target built as gfx1102";
    };

    gfx1151 = mkRocmTarget {
      packageSuffix = "gfx1151";
      # The SDK supports gfx1151 natively. A global HSA override also changes
      # other GPUs on hybrid builders and can prevent runtime initialization.
      description = "gfx1151 ROCm target";

      # gfx90a is a composable_kernel build workaround; top-level TheRock target
      # packages are still keyed by the explicit target records below.
      rocmGpuTargets = [
        "gfx1151"
        "gfx90a"
      ];
    };

    # One SDK + torch wheel set carrying device code for both the Strix Halo
    # iGPU and the Radeon Pro V620. TheRock 10.x splits device code into
    # per-arch kpacks/device wheels next to arch-neutral host libraries, so the
    # composition merges the gfx1030 device payload into the gfx1151 set.
    # Not part of `rocmTargets`; see `composedRocmTargets`.
    "gfx1151-gfx1030" = mkRocmTarget {
      packageSuffix = "gfx1151-gfx1030";
      runtimeArch = "gfx1151";
      buildTargets = [
        "gfx1151"
        "gfx1030"
      ];
      rocmGpuTargets = [
        "gfx1151"
        "gfx1030"
        # gfx90a is a composable_kernel build workaround (see gfx1151).
        "gfx90a"
      ];
      therockSourceTarget = "gfx1151";
      composedOf = [
        "gfx1151"
        "gfx1030"
      ];
      description = "gfx1151 (Strix Halo) + gfx1030 (Radeon Pro V620) combined ROCm target";
    };
  };
  defaultRocmTarget = rocmTargetsBySuffix.gfx1151;
in
{
  inherit rocmTargetsBySuffix;

  inherit defaultRocmTarget;

  defaultRocmGpuTargets = defaultRocmTarget.rocmGpuTargets;
  composedRocmTargets = [ rocmTargetsBySuffix."gfx1151-gfx1030" ];
  rocmTargets = [
    rocmTargetsBySuffix.gfx1010
    rocmTargetsBySuffix.gfx1030
    rocmTargetsBySuffix.gfx1036
    rocmTargetsBySuffix.gfx1103
    rocmTargetsBySuffix.gfx1151
  ];
}
