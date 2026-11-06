{
  lib,
  stdenv,
  therock-rocm,
  offloadArch,
}:

# Builds the hand-written INT4 decode MoE GEMV as a per-arch shared library.
# stdenv's cc supplies the libstdc++ / glibc / crt / libgcc paths that the
# bare TheRock clang otherwise can't find; we only hand it the toolchain roots
# symbolically (no store-path guessing).
stdenv.mkDerivation {
  pname = "strix-int4-hip-${offloadArch}";
  version = "0.1.0";
  src = lib.cleanSource ./.;

  nativeBuildInputs = [ therock-rocm ];
  dontConfigure = true;

  buildPhase = ''
    runHook preBuild
    gccInstall="${stdenv.cc.cc}/lib/gcc/${stdenv.hostPlatform.config}/${lib.getVersion stdenv.cc.cc}"
    export LIBRARY_PATH="${lib.getLib stdenv.cc.libc}/lib:${stdenv.cc.cc.lib}/lib"
    ${therock-rocm}/bin/hipcc \
      -O3 -std=c++17 -ffast-math -fno-math-errno \
      -munsafe-fp-atomics -fPIC --shared \
      --gcc-install-dir="$gccInstall" \
      -idirafter ${lib.getDev stdenv.cc.libc}/include \
      -B${lib.getLib stdenv.cc.libc}/lib \
      --offload-arch=${offloadArch} \
      int4_moe.hip -o libstrix_int4_moe_${offloadArch}.so
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    mkdir -p $out/lib $out/bin
    cp libstrix_int4_moe_${offloadArch}.so $out/lib/
    cp bench.py $out/bin/strix-int4-hip-bench.py
    runHook postInstall
  '';

  meta.description = "Hand-written INT4 decode MoE GEMV (${offloadArch}) for Strix Halo";
}
