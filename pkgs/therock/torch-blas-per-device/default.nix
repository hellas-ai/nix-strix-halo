# LD_PRELOAD shim answering at::Context::blasPreferredBackend() per CURRENT device.
#
# torch decides "hipBLASLt unsupported" globally: if any visible device lacks hipBLASLt support (gfx1030 does), every
# device falls back to rocBLAS, which makes gfx1151 GEMMs 1.6-3x slower in a mixed gfx1151+gfx1030 process. The shim
# interposes the same symbol and picks hipBLASLt on the archs in GLM_BLAS_LT_ARCHS (default "gfx1151") and rocBLAS
# elsewhere.
#
# This is the interim fix for AMD's prebuilt torch wheel. The real fix is torch-per-device-blas-backend.patch (same
# directory), applied to a torch built from source; it targets pytorch 6596a0de (torch 2.13.0+rocm10.0.0).
{ stdenv }:
stdenv.mkDerivation {
  pname = "torch-blas-per-device";
  version = "1";
  dontUnpack = true;
  buildPhase = ''
    runHook preBuild
    $CXX -std=c++17 -O2 -fPIC -shared -Wl,-soname,libtorch_blas_per_device.so \
      ${./blas_per_device.cpp} -o libtorch_blas_per_device.so -ldl
    runHook postBuild
  '';
  installPhase = ''
    runHook preInstall
    install -Dm755 libtorch_blas_per_device.so $out/lib/libtorch_blas_per_device.so
    runHook postInstall
  '';
  passthru.torchPatch = ./torch-per-device-blas-backend.patch;
}
