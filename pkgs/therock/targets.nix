{ mkRocmTarget }:

let
  rocmTargetsBySuffix = {
    gfx1030 = mkRocmTarget {
      packageSuffix = "gfx1030";
      therockTarget = "gfx103X-all";
      supportsRocWmma = false;
      description = "Radeon Pro V620 (gfx1030) ROCm target";
    };

    gfx1151 = mkRocmTarget {
      packageSuffix = "gfx1151";
      # The SDK supports gfx1151 natively. A global HSA override also changes
      # other GPUs on hybrid builders and can prevent runtime initialization.
      description = "gfx1151 ROCm target";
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
      ];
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
    rocmTargetsBySuffix.gfx1030
    rocmTargetsBySuffix.gfx1151
  ];
}
