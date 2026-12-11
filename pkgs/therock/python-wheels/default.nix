{
  lib,
  mediaRuntime ? false,
  stdenv,
  fetchurl,
  therockPython,
  therockPythonPackages,
  zlib,
  zstd,
  ncurses,
  numactl,
  libffi,
  openssl,
  libxml2,
  expat,
  libxcrypt,
  libdrm,
  rdma-core,
  pciutils,
  ocl-icd,
  wheelSources,
  packageNames ? null,
  # Replacement HIP runtime (CLR build) installed over _rocm_sdk_core's libamdhip64.
  hipRuntime ? null,
  # One-SDK mode: resolve _rocm_sdk_core/_rocm_sdk_libraries from this TheRock
  # SDK tree instead of keeping the wheels' second copy of the same ROCm build.
  # rocprofv3 --attach needs the profiler, its tool and the target's runtime to
  # come from one tree (a mismatched librocprofiler-sdk path aborts the target).
  rocmSdk ? null,
  # ../triton-rdna2: libtriton.so (+ hip utils.py) rebuilt with gfx10 restored.
  tritonLib ? null,
  patchelf,
}:

let
  legacyRuntime = lib.hasPrefix "7.15" wheelSources.rocmVersion;
  dropAql =
    phase:
    if legacyRuntime || mediaRuntime then
      lib.replaceStrings
        [
          "# HSA dlopens the unversioned AQL profiling extension. The wheel only\n# ships its versioned SONAME, so counter collection otherwise aborts.\naql_lib=\"$site/_rocm_sdk_core/lib\"\nif [ -f \"$aql_lib/libhsa-amd-aqlprofile64.so.1\" ] \\\n  && [ ! -e \"$aql_lib/libhsa-amd-aqlprofile64.so\" ] \\\n  && [ ! -L \"$aql_lib/libhsa-amd-aqlprofile64.so\" ]; then\n  ln -s libhsa-amd-aqlprofile64.so.1 \"$aql_lib/libhsa-amd-aqlprofile64.so\"\nfi\n\n"
        ]
        [ "" ]
        phase
    else
      phase;
  runtimeLibraries = [
    stdenv.cc.cc.lib
    zlib
    zstd
    ncurses
    numactl
    libffi
    openssl
    libxml2
    expat
    libxcrypt
    libdrm
  ]
  ++ lib.optional (legacyRuntime || mediaRuntime) rdma-core
  ++ [
    pciutils
    ocl-icd
  ];
  runtimeLibraryPath = lib.makeLibraryPath runtimeLibraries;
  wheelRuntimeLibraryPath =
    site:
    lib.concatStringsSep ":" (
      [ runtimeLibraryPath ]
      ++ map (path: "${site}/${path}") [
        "_rocm_sdk_core/lib"
        "_rocm_sdk_core/lib64"
        "_rocm_sdk_core/lib/host-math/lib"
        "_rocm_sdk_core/lib/llvm/lib"
        "_rocm_sdk_core/lib/rocm_sysdeps/lib"
        "_rocm_sdk_libraries/lib"
        "torch/lib"
        "torchaudio/lib"
        "triton/backends/amd/lib"
      ]
    );

  # The pin file is already a deliberately curated closure. Installing every
  # pinned wheel keeps split device packages from the unified multi-arch index
  # together with their Python frontends.
  defaultPackageNames = builtins.attrNames wheelSources.packages;
  selectedPackageNames = if packageNames == null then defaultPackageNames else packageNames;

  wheels =
    lib.mapAttrsToList
      (project: source: {
        inherit project;
        filename = source.filename or "${project}.whl";
        src = fetchurl {
          inherit (source) url hash;
          name = source.filename or "${project}.whl";
        };
      })
      (lib.filterAttrs (project: _source: lib.elem project selectedPackageNames) wheelSources.packages);
in
therockPythonPackages.buildPythonPackage (finalAttrs: {
  pname = "therock-python-wheels-${wheelSources.target}";
  version = wheelSources.rocmVersion;
  format = "other";

  dontUnpack = true;
  dontConfigure = true;
  dontBuild = true;
  doCheck = false;

  # The unified TheRock wheels are a self-contained, $ORIGIN-linked SDK.
  # patchelf 0.15 cannot grow the RPATH on several of its unusual split-load
  # ELF files without breaking their segment alignment.
  dontPatchELF = true;
  dontAutoPatchelf = true;
  dontStrip = true;

  nativeBuildInputs = [
    therockPythonPackages.pip
    therockPythonPackages.setuptools
    therockPythonPackages.wheel
  ]
  ++ lib.optional (hipRuntime != null) patchelf;

  buildInputs = runtimeLibraries;

  env.LD_LIBRARY_PATH = runtimeLibraryPath;

  propagatedBuildInputs = with therockPythonPackages; [
    filelock
    fsspec
    jinja2
    markupsafe
    mpmath
    networkx
    numpy
    packaging
    pillow
    pyyaml
    setuptools_80
    sympy
    typing-extensions
  ];

  installPhase = dropAql ''
    runHook preInstall

    site="$out/${therockPython.sitePackages}"
    wheelhouse="$TMPDIR/therock-wheels"
    mkdir -p "$site" "$wheelhouse"

    ${lib.concatMapStringsSep "\n" (wheel: ''
      cp ${wheel.src} "$wheelhouse/${wheel.filename}"
    '') wheels}

    export HOME="$TMPDIR"
    python -m pip install \
      --no-index \
      --no-deps \
      --no-build-isolation \
      --disable-pip-version-check \
      --target "$site" \
      "$wheelhouse"/*

    # HSA dlopens the unversioned AQL profiling extension. The wheel only
    # ships its versioned SONAME, so counter collection otherwise aborts.
    aql_lib="$site/_rocm_sdk_core/lib"
    if [ -f "$aql_lib/libhsa-amd-aqlprofile64.so.1" ] \
      && [ ! -e "$aql_lib/libhsa-amd-aqlprofile64.so" ] \
      && [ ! -L "$aql_lib/libhsa-amd-aqlprofile64.so" ]; then
      ln -s libhsa-amd-aqlprofile64.so.1 "$aql_lib/libhsa-amd-aqlprofile64.so"
    fi

    if [ -f "$site/torchvision/_meta_registrations.py" ]; then
      sed -i \
        's#^@torch.library.register_fake("torchvision::nms")$#@register_meta("nms")#' \
        "$site/torchvision/_meta_registrations.py"
    fi

    if [ -d "$site/triton-${wheelSources.packages.triton.packageVersion}.dist-info" ]; then
      for metadata in "$site"/torch-*.dist-info/METADATA; do
        [ -e "$metadata" ] || continue
        sed -i \
          's#^Requires-Dist: triton==.*#Requires-Dist: triton==${wheelSources.packages.triton.packageVersion}#' \
          "$metadata"
      done
    fi

    ${lib.optionalString (tritonLib != null) ''
      for f in _C/libtriton.so language/extra/hip/utils.py; do
        [ -e "$site/triton/$f" ] || { echo "tritonLib: wheel lacks triton/$f" >&2; exit 1; }
        rm -f "$site/triton/$f"
        cp ${tritonLib}/triton/$f "$site/triton/$f"
      done
      rm -f "$site"/triton/language/extra/hip/__pycache__/utils.*.pyc
    ''}
    find "$site" -path "*/_rocm_sdk_core/bin/rocgdb-py3.*" \
      ! -name "rocgdb-py${lib.versions.majorMinor therockPython.version}" -delete

    # Python packages commonly import torch in their build-time checks. Export
    # the split wheel SDK's library closure to those consumers just like a
    # conventional Nix ROCm package exports its compiler/runtime setup.
    mkdir -p "$out/nix-support"
    cat > "$out/nix-support/setup-hook" <<EOF
    export LD_LIBRARY_PATH="${wheelRuntimeLibraryPath "$out/${therockPython.sitePackages}"}\''${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
    EOF

    runHook postInstall
  '';

  pythonImportsCheck = [
    "torch"
    "triton"
  ];

  passthru = {
    inherit wheelSources;
    pythonModule = therockPython;
    sitePackages = "${finalAttrs.finalPackage}/${therockPython.sitePackages}";
    rocmtoolkit_joined = "${finalAttrs.finalPackage}/${therockPython.sitePackages}/_rocm_sdk_core";
    gpuTargets = [ wheelSources.target ];
    gpuTargetString = wheelSources.target;
    cudaSupport = false;
    rocmSupport = true;
    rocmRuntimeEnv.LD_LIBRARY_PATH = wheelRuntimeLibraryPath "${finalAttrs.finalPackage}/${therockPython.sitePackages}";
    inherit stdenv;
  };

  meta = {
    description = "TheRock pinned ROCm/PyTorch/Triton wheels for ${wheelSources.target}";
    homepage = "https://github.com/ROCm/TheRock";
    maintainers = with lib.maintainers; [ georgewhewell ];
    platforms = [ "x86_64-linux" ];
  };
}
// lib.optionalAttrs (rocmSdk != null) {
  # The wheel trees and the SDK are the same TheRock build: every file the
  # wheels ship has a byte- or .text-identical counterpart at the same relative
  # path in the SDK (only RPATH/RUNPATH and shebangs differ), so this changes
  # packaging, not the code torch loads. Fail if a counterpart goes missing.
  postInstall = ''
    site="$out/${therockPython.sitePackages}"
    for module in _rocm_sdk_core _rocm_sdk_libraries; do
      (
        cd "$site/$module"
        missing=$(find . \( -type f -o -type l \) ! -name '*.py' ! -name '*.pyc' \
          ! -path './.devel_links/*' ! -path './__pycache__/*' \
          -exec sh -c 'for rel; do [ -e "$0/$rel" ] || [ -L "$0/$rel" ] || echo "$rel"; done' \
          ${rocmSdk} {} +)
        if [ -n "$missing" ]; then
          echo "one-SDK: ${rocmSdk} lacks $module files:" >&2
          echo "$missing" >&2
          exit 1
        fi
        shopt -s dotglob nullglob
        for entry in *; do
          case "$entry" in __init__.py|__pycache__|.devel_links) continue ;; esac
          rm -rf "$entry"
          ln -s "${rocmSdk}/$entry" "$entry"
        done
      )
    done
    # The devel tarball is a third copy of the toolchain; ROCM_PATH points
    # consumers at the SDK, and the store is read-only so it never expands.
    rm -rf "$site/rocm_sdk_devel"
  '';
}
// lib.optionalAttrs (rocmSdk == null && hipRuntime != null) {
  postInstall = ''
    hip_lib="$out/${therockPython.sitePackages}/_rocm_sdk_core/lib/libamdhip64.so.7"
    hip_real="$(readlink -f "$hip_lib")"
    rm -f "$hip_real"
    cp "$(readlink -f ${hipRuntime}/lib/libamdhip64.so.7)" "$hip_real"
    chmod 755 "$hip_real"
    strip --strip-debug "$hip_real"
    patchelf --set-rpath '$ORIGIN/rocm_sysdeps/lib:$ORIGIN/llvm/lib:$ORIGIN:$ORIGIN/../../_rocm_sdk_core/lib/llvm/lib:$ORIGIN/../../_rocm_sdk_core/lib/rocm_sysdeps/lib:${stdenv.cc.cc.lib}/lib' "$hip_real"
  '';
})
