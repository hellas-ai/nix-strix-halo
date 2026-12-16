{
  lib,
  mediaRuntime ? false,
  target,
  rocmTargets,
  therockRocmSources,
  therockPythonWheelSources,
  therockRocmSourcePins,
  therockRocmSourceTrees,
  therockPythonConfig ? import ./python-config.nix { inherit lib; },
}:
final: prev:
let
  therockPython = prev.${therockPythonConfig.packageAttr};
  therockPythonPackages = prev.${therockPythonConfig.packagesAttr};

  sourcePinsByTarget = therockRocmSourcePins.targets;

  sourceFor =
    rocmTarget:
    if builtins.hasAttr rocmTarget.therockSourceTarget sourcePinsByTarget then
      sourcePinsByTarget.${rocmTarget.therockSourceTarget}
    else
      throw "missing TheRock source pin for ${rocmTarget.packageSuffix}";

  defaultSource = sourceFor target;

  lockedSourceTreeFor =
    rocmTarget:
    let
      sourceTree = therockRocmSourceTrees.${rocmTarget.therockSourceTarget};
    in
    if !(builtins.hasAttr rocmTarget.therockSourceTarget therockRocmSourceTrees) then
      throw "missing locked TheRock source tree inputs for ${rocmTarget.packageSuffix}"
    else if !(builtins.isAttrs sourceTree && sourceTree ? root && sourceTree ? submodules) then
      throw "invalid locked TheRock source tree inputs for ${rocmTarget.packageSuffix}"
    else
      sourceTree;

  pythonWheelSourcesByTarget = therockPythonWheelSources.targets;

  # Composed targets (e.g. gfx1151-gfx1030) merge the per-arch device wheels of
  # their components. The arch-neutral host wheels are identical across
  # components (same pins), so the first component's entries win.
  composedPythonWheelSourcesFor =
    rocmTarget:
    let
      components = map (c: pythonWheelSourcesByTarget.${c} or null) rocmTarget.composedOf;
    in
    if lib.any (c: c == null) components then
      null
    else
      (builtins.head components)
      // {
        target = rocmTarget.packageSuffix;
        packages = lib.foldl' (acc: c: c.packages // acc) { } components;
      };

  pythonWheelSourcesFor =
    rocmTarget:
    let
      bySuffix = pythonWheelSourcesByTarget.${rocmTarget.packageSuffix} or null;
    in
    if rocmTarget.composedOf != [ ] then
      composedPythonWheelSourcesFor rocmTarget
    else if bySuffix != null then
      bySuffix
    else
      pythonWheelSourcesByTarget.${rocmTarget.runtimeArch} or null;

  hasPythonWheelSources = rocmTarget: pythonWheelSourcesFor rocmTarget != null;

  normalizeRocmVersion =
    version: if builtins.length (lib.splitVersion version) == 2 then "${version}.0" else version;

  mkTherockRocmSdkAttrs =
    suffix: source:
    let
      sdk = prev.callPackage ./rocm-sdk {
        target = suffix;
        inherit (source) version url hash;
      };
    in
    {
      "therock-rocm-${suffix}" = sdk;
    };

  therockRocmSdkPerArch = lib.foldl' lib.recursiveUpdate { } (
    lib.mapAttrsToList mkTherockRocmSdkAttrs therockRocmSources.linux
  );

  # The active target may be a composition of per-arch SDK families: take the
  # first component's SDK as primary and merge in the others' device payload.
  composedTarget = target.composedOf != [ ];

  # Stock CLR loads one kpack code object for all devices; the composed SDK and
  # wheels ship a CLR with a per-device patch instead. Built against the stock
  # single-arch SDK of the primary component (the composed SDK embeds this lib).
  composedHipRuntime =
    let
      primaryTarget = builtins.head target.composedOf;
      rocmSystemsSource =
        (lib.findFirst (
          m: m.path == "rocm-systems"
        ) (throw "no rocm-systems entry in the locked TheRock source tree") (lockedSourceTreeFor target).submodules).source;
    in
    prev.callPackage ./clr-kpack-per-device {
      rocmSdk = final."therock-rocm-${primaryTarget}";
      source = rocmSystemsSource;
    };

  composedNeedsPerDeviceClr = lib.versionOlder therockRocmSources.linux.${builtins.head target.composedOf}.version "10.2";

  composedRocmSdk =
    let
      components = map (
        c: therockRocmSources.linux.${c} or (throw "missing TheRock SDK pin for ${c}")
      ) target.composedOf;
      primary = builtins.head components;
    in
    {
      "therock-rocm-${target.packageSuffix}" = prev.callPackage ./rocm-sdk {
        target = target.packageSuffix;
        inherit (primary) version;
        inherit (primary) url hash;
        extraDeviceSrcs = map (c: prev.fetchurl { inherit (c) url hash; }) (builtins.tail components);
        # TheRock 10.2 CLR resolves a kpack code object per device ISA itself
        # (rocm-systems 43fa692e hip_fatbin.cpp: devices_by_isa), so only
        # older SDKs need the patched per-device CLR.
        hipRuntime = if composedNeedsPerDeviceClr then composedHipRuntime else null;
      };
    };

  mkTherockPythonStack =
    rocmTarget:
    let
      suffix = rocmTarget.packageSuffix;
      baseWheelSources = pythonWheelSourcesFor rocmTarget;
      wheelSources =
        baseWheelSources
        // lib.optionalAttrs mediaRuntime {
          packages = baseWheelSources.packages // {
            rocm-bootstrap = therockPythonWheelSources.mediaBootstrap;
          };
        };
      wheels = prev.callPackage ./python-wheels (
        {
          inherit
            therockPython
            therockPythonPackages
            wheelSources
            mediaRuntime
            ;
        }
        # triton 3.9 dropped gfx10 (RDNA1/2); swap in libtriton rebuilt from the
        # same commit with it restored so gfx1030 (V620) kernels still compile.
        // lib.optionalAttrs
          (
            wheelSources.packages ? triton
            && lib.hasPrefix "3.9.0+git0a6e13e6." wheelSources.packages.triton.packageVersion
          )
          {
            tritonLib = prev.callPackage ./triton-rdna2 {
              python = therockPython;
              tritonVersion = wheelSources.packages.triton.packageVersion;
            };
          }
        # The composed SDK already embeds the per-device CLR, so the wheels drop
        # their duplicate ROCm tree and resolve it from that one SDK instead.
        // lib.optionalAttrs (rocmTarget.composedOf != [ ]) {
          rocmSdk = final."therock-rocm-${suffix}";
        }
      );
    in
    assert lib.assertMsg (wheelSources.pythonTag == therockPythonConfig.pythonTag)
      "TheRock wheel pin for ${suffix} uses ${wheelSources.pythonTag}, but Python config expects ${therockPythonConfig.pythonTag}";
    {
      "therock-python-wheels-${suffix}" = wheels;
      "torch-rocm-${suffix}" = final."therock-python-wheels-${suffix}";
    };

  therockPythonTargets = builtins.filter hasPythonWheelSources (
    rocmTargets ++ lib.optional composedTarget target
  );

  therockPythonPerArch = lib.foldl' lib.recursiveUpdate { } (
    map mkTherockPythonStack therockPythonTargets
  );

  mkTherockSourceStack =
    rocmTarget:
    let
      suffix = rocmTarget.packageSuffix;
      source = sourceFor rocmTarget;
      sourceTreeInputs = lockedSourceTreeFor rocmTarget;

      mkLockedSource =
        source: lockedInputs:
        let
          installSubmodules = lib.concatMapStringsSep "\n" (submodule: ''
            install_source ${lib.escapeShellArg submodule.path} ${lib.escapeShellArg (toString submodule.source)}
          '') lockedInputs.submodules;
        in
        prev.runCommandLocal "therock-rocm-source-${suffix}-full-${builtins.substring 0 12 source.rev}"
          {
            nativeBuildInputs = [ prev.patch ];
          }
          ''
            install_source() {
              destination="$1"
              source_path="$2"

              mkdir -p "$out/$(dirname "$destination")"
              rm -rf "$out/$destination"
              mkdir -p "$out/$destination"
              cp -a --reflink=auto "$source_path"/. "$out/$destination"/
              chmod -R u+w "$out/$destination"
            }

            apply_project_patches() {
              patch_project="$1"
              source_path="$2"
              patch_dir="$out/patches/amd-mainline/$patch_project"

              if [ ! -d "$patch_dir" ]; then
                return 0
              fi

              for patch_file in "$patch_dir"/*.patch; do
                if [ -e "$patch_file" ]; then
                  patch -d "$out/$source_path" -p1 --forward --batch < "$patch_file"
                fi
              done
            }

            mkdir -p "$out"
            cp -a --reflink=auto ${lockedInputs.root}/. "$out/"
            chmod -R u+w "$out"

            ${installSubmodules}

            apply_project_patches rocm-systems rocm-systems
            apply_project_patches llvm-project compiler/amd-llvm
            apply_project_patches rocm-libraries rocm-libraries
          '';

      sourceTree = mkLockedSource source sourceTreeInputs;
    in
    {
      "therock-rocm-source-${suffix}" = sourceTree;
      "therock-rocm-${suffix}-core" = final.therockRocmPackages.${suffix}.rocm-core;
      "therock-rocm-${suffix}-cmake" = final.therockRocmPackages.${suffix}.rocm-cmake;
    };

  therockSourceTargets = builtins.filter (
    rocmTarget: builtins.hasAttr rocmTarget.therockSourceTarget sourcePinsByTarget
  ) rocmTargets;

  therockSourcePerArch = lib.foldl' lib.recursiveUpdate { } (
    map mkTherockSourceStack therockSourceTargets
  );
in
{
  therockRocmPackages = lib.recurseIntoAttrs (
    prev.callPackage ./rocm-modules {
      therockSource = final."therock-rocm-source-${target.packageSuffix}";
      therockVersion = defaultSource.rocmVersion or (normalizeRocmVersion defaultSource.version);
    }
  );
}
// therockRocmSdkPerArch
// lib.optionalAttrs composedTarget composedRocmSdk
// therockPythonPerArch
// therockSourcePerArch
// lib.optionalAttrs composedTarget {
  "clr-kpack-per-device-${target.packageSuffix}" = composedHipRuntime;
  "torch-blas-per-device-${target.packageSuffix}" = prev.callPackage ./torch-blas-per-device { };
  # Source checkout is architecture-independent; reuse the primary component's.
  "therock-rocm-source-${target.packageSuffix}" = final."therock-rocm-source-${target.therockSourceTarget}";
}
