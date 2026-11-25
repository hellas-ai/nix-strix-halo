{
  mkRocmTarget =
    {
      packageSuffix,
      runtimeArch ? packageSuffix,
      buildTargets ? [ runtimeArch ],
      rocmGpuTargets ? buildTargets,
      systemFeature ? runtimeArch,
      hsaOverride ? null,
      therockTarget ? packageSuffix,
      therockSourceTarget ? packageSuffix,
      # Per-arch TheRock targets whose device code is merged into one SDK/wheel set.
      composedOf ? [ ],
      supportsRocWmma ? true,
      description ? packageSuffix,
    }:
    {
      inherit
        packageSuffix
        runtimeArch
        buildTargets
        rocmGpuTargets
        systemFeature
        hsaOverride
        therockTarget
        therockSourceTarget
        composedOf
        supportsRocWmma
        description
        ;
    };
}
