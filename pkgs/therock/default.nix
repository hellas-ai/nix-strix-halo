{
  lib,
  sdkRdmaFor ? null,
  target,
  rocmTargets,
  therockRocmSources,
  therockPythonWheelSources,
  therockPythonConfig ? import ./python-config.nix { inherit lib; },
}:
final: prev:
let
  therockPython = prev.${therockPythonConfig.packageAttr};
  therockPythonPackages = prev.${therockPythonConfig.packagesAttr};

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

  rdma-core =
    if sdkRdmaFor == null then prev.rdma-core else sdkRdmaFor prev.stdenv.hostPlatform.system;

  mkTherockRocmSdkAttrs =
    suffix: source:
    let
      sdk = prev.callPackage ./rocm-sdk {
        inherit rdma-core;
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

  composedRocmSdk =
    let
      components = map (
        c: therockRocmSources.linux.${c} or (throw "missing TheRock SDK pin for ${c}")
      ) target.composedOf;
      primary = builtins.head components;
    in
    {
      "therock-rocm-${target.packageSuffix}" = prev.callPackage ./rocm-sdk {
        inherit rdma-core;
        target = target.packageSuffix;
        inherit (primary) version;
        inherit (primary) url hash;
        extraDeviceSrcs = map (c: prev.fetchurl { inherit (c) url hash; }) (builtins.tail components);
      };
    };

  mkTherockPythonStack =
    rocmTarget:
    let
      suffix = rocmTarget.packageSuffix;
      wheelSources = pythonWheelSourcesFor rocmTarget;
      wheels = prev.callPackage ./python-wheels (
        {
          inherit
            therockPython
            therockPythonPackages
            wheelSources
            ;
        }
        # triton 3.9 dropped gfx10 (RDNA1/2); swap in libtriton rebuilt from the
        # same commit with it restored so gfx1030 (V620) kernels still compile.
        //
          lib.optionalAttrs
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

  # One binary prefix supplies the component names used by Hellas, llama.cpp
  # and AITER. Clang lives under llvm/, whereas hipcc and bitcode use the root.
  sdk = final."therock-rocm-${target.packageSuffix}";
  # AITER stages its third-party dependencies under aiter_meta. Limit its
  # Composable Kernel tree to the headers, even if packaging follows symlinks.
  ckHeaders = prev.linkFarm "therock-ck-headers-${target.packageSuffix}-${sdk.version}" {
    "include/ck" = "${sdk}/include/ck";
    "include/ck_tile" = "${sdk}/include/ck_tile";
  };
  sdkPackages = lib.genAttrs [
    "hip-common"
    "hipcc"
    "hipblas"
    "hipblas-common"
    "hipblaslt"
    "hipcub"
    "hipfft"
    "hipsolver"
    "hipsparse"
    "rocblas"
    "rocm-core"
    "rocm-device-libs"
    "rocm-runtime"
    "rocprim"
    "rocsolver"
    "rocsparse"
    "rocthrust"
    "rocwmma"
  ] (_: sdk);
in
assert lib.assertMsg (
  lib.all (pin: pin.version == "10.2.0") (builtins.attrValues therockRocmSources.linux)
  && lib.all (
    pin:
    pin.rocmVersion == "10.2.0"
    && lib.all (pkg: pkg.rocmVersion == pin.rocmVersion) (builtins.attrValues pin.packages)
  ) (builtins.attrValues pythonWheelSourcesByTarget)
) "TheRock SDK and Python wheels must all be from ROCm 10.2.0";
{
  # Keep the generic package name on the same prefix as the explicit SDK.
  rocmPackages = final.therockRocmPackages;
  therockRocmPackages = sdkPackages // {
    # System profiles request these tools individually. Expose only their
    # entry points so they do not put the SDK toolchain on the system PATH.
    rocminfo = prev.linkFarm "therock-rocminfo-${target.packageSuffix}-${sdk.version}" {
      "bin/rocminfo" = "${sdk}/bin/rocminfo";
    };
    rocm-smi = prev.writeShellScriptBin "rocm-smi" ''
      exec ${prev.python3.interpreter} -B ${sdk}/libexec/rocm_smi/rocm_smi.py "$@"
    '';
    clang = "${sdk}/llvm";
    clr = sdk // {
      hipClangPath = "${sdk}/llvm/bin";
      # The vendor ICD is a bare soname. Its DSO sits in lib/opencl and lacks
      # the SDK's C++ runtime search path. Keep the SDK immutable and install
      # one loader-visible vendor file and a private copy of that DSO.
      icd =
        prev.runCommand "therock-opencl-icd-${target.packageSuffix}-${sdk.version}"
          {
            nativeBuildInputs = [ prev.patchelf ];
          }
          ''
            lib="$out/lib/libamdocl64.so"
            install -Dm755 ${sdk}/lib/opencl/libamdocl64.so "$lib"
            patchelf --set-rpath "${sdk}/lib:${sdk}/lib/rocm_sysdeps/lib:${sdk}/lib/llvm/lib:${sdk}/lib/llvm/lib/x86_64-unknown-linux-gnu:${prev.stdenv.cc.cc.lib}/lib" "$lib"
            mkdir -p "$out/etc/OpenCL/vendors"
            printf '%s\n' "$lib" > "$out/etc/OpenCL/vendors/amdocl64.icd"
          '';
    };
    composable_kernel = {
      src = ckHeaders;
      composable_kernel_src = ckHeaders;
    };
  };
}
// therockRocmSdkPerArch
// lib.optionalAttrs composedTarget composedRocmSdk
// therockPythonPerArch
