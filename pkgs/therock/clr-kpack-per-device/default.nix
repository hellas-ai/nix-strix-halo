# Stock TheRock 10 HIP runtime (CLR, kpack enabled) + clr-kpack-per-device.patch.
# Stock CLR loads ONE kpack code object for every device (the first device's arch wins), so the second GPU of a
# different ISA in the same process (gfx1151 + gfx1030) fails. The patch resolves a code object per device.
# Recipe follows pkgs/rocm-pm4-split (clr), with the STOCK rocm-systems source (the one the SDK was built from) and
# the SDK's own HSA runtime. `rocmSdk` must be a single-arch stock SDK (not the composed one that embeds this lib).
{ lib, stdenv, runCommand, symlinkJoin, writeShellScript, cmake, pkg-config, python3, python3Packages, perl, patchelf,
  numactl, zlib, libffi, zstd, libGL, libxml2, libx11, khronos-ocl-icd-loader, rocmSdk, source }:
let
  sdk = symlinkJoin {
    name = "${rocmSdk.name or "rocm-sdk"}-clr-build";
    paths = [ rocmSdk ];
    postBuild = ''
      rm -f "$out/bin/hipcc"
      printf '%s\n' '#!${stdenv.shell}' 'needs_xhip=0' 'for arg in "$@"; do' '  case "$arg" in' \
        '    *.cu|*.hip|*.cpp|*.cc|*.cxx) needs_xhip=1 ;;' '  esac' 'done' \
        'if [ "$needs_xhip" = 1 ]; then' '  exec ${rocmSdk}/bin/therock-hip-clang++ -x hip "$@"' 'fi' \
        'exec ${rocmSdk}/bin/therock-hip-clang++ "$@"' > "$out/bin/hipcc"
      chmod 755 "$out/bin/hipcc"
    '';
  };
  llvmMc = runCommand "sdk-llvm-mc-nix-loader" { nativeBuildInputs = [ patchelf ]; } ''
    mkdir -p $out/bin
    cp ${sdk}/lib/llvm/bin/llvm-mc $out/bin/llvm-mc
    chmod +w $out/bin/llvm-mc
    patchelf --set-interpreter ${stdenv.cc.bintools.dynamicLinker} \
      --add-rpath ${sdk}/lib/llvm/lib:${sdk}/lib:${lib.makeLibraryPath [ stdenv.cc.cc.lib ]} $out/bin/llvm-mc
  '';
  pchClang = writeShellScript "sdk-pch-clang" ''
    if [ "$1" = -cc1 ]; then exec ${sdk}/lib/llvm/bin/clang "$@"; fi
    exec ${sdk}/bin/therock-hip-clang++ "$@"
  '';
in
stdenv.mkDerivation {
  pname = "clr-sdk10-kpack-per-device";
  version = "7.15.26333";
  src = source;
  sourceRoot = "source/projects/clr";
  patches = [ ./clr-kpack-per-device.patch ];
  nativeBuildInputs = [ cmake pkg-config python3 python3Packages.cppheaderparser perl sdk ];
  buildInputs = [ sdk numactl libffi zstd zlib libGL libxml2 libx11 khronos-ocl-icd-loader ];
  cmakeBuildType = "RelWithDebInfo";
  cmakeFlags = [
    "-DCMAKE_POLICY_DEFAULT_CMP0072=NEW"
    "-DROCM_KPACK_ENABLED=ON"
    "-Drocm-kpack_DIR=${sdk}/lib/cmake/rocm-kpack"
    "-DCLR_BUILD_HIP=ON"
    "-DCLR_BUILD_OCL=OFF"
    "-DHIP_PLATFORM=amd"
    "-DHIP_COMMON_DIR=${source}/projects/hip"
    "-DHIPCC_BIN_DIR=${sdk}/bin"
    "-DROCM_PATH=${sdk}"
    "-DLLVM_DIR=${sdk}/lib/llvm"
    "-Dllvm-mc=${llvmMc}/bin/llvm-mc"
    "-Dhsa-runtime64_DIR=${sdk}/lib/cmake/hsa-runtime64"
    "-DCMAKE_PREFIX_PATH=${sdk}"
    "-DCMAKE_INSTALL_LIBDIR=lib"
    "-DCMAKE_INSTALL_INCLUDEDIR=include"
  ];
  postPatch = ''
    patchShebangs hipamd
    substituteInPlace hipamd/src/hrr/playback/CMakeLists.txt \
      --replace-fail 'PRIVATE hrr_reader amdhip64 Threads::Threads' 'PRIVATE hrr_reader amdhip64 ${sdk}/lib/libhsa-runtime64.so Threads::Threads'
    substituteInPlace hipamd/src/CMakeLists.txt \
      --replace-fail 'COMMAND ''${CMAKE_C_COMPILER}' 'COMMAND ''${CMAKE_COMMAND} -E env NIX_HARDENING_ENABLE= ''${CMAKE_C_COMPILER}'
    substituteInPlace hipamd/src/hip_embed_pch.sh \
      --replace-fail '$LLVM_DIR/bin/clang' '${pchClang}' \
      --replace-fail '$LLVM_DIR/bin/llvm-mc' '${llvmMc}/bin/llvm-mc'
    substituteInPlace hipamd/CMakeLists.txt \
      --replace-fail 'install(PROGRAMS ''${HIPCC_BIN_DIR}/hipcc.bat DESTINATION bin)' "" \
      --replace-fail 'install(PROGRAMS ''${HIPCC_BIN_DIR}/hipconfig.bat DESTINATION bin)' ""
  '';
  postFixup = ''
    for f in $out/lib/*.so*; do
      if [ -f "$f" ] && [ ! -L "$f" ]; then patchelf --add-rpath "$out/lib:${sdk}/lib" "$f"; fi
    done
  '';
  meta.license = lib.licenses.mit;
}
