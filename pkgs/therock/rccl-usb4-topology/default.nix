{
  lib,
  stdenv,
  cmake,
  ninja,
  pkg-config,
  python3,
  perl,
  fmt,
  rocmSdk,
  therockSource,
  rdma-core,
  numactl,
  libdrm,
  patchelf,
  writeShellScript,
}:

# The July communicator-local HCA map, ported to the pinned ROCm 10 source.
# Only gfx1151; use the serving wheel's HIP/HSA via the Python bootstrap.
let
  hipify = writeShellScript "hipify-perl" ''
    exec ${perl}/bin/perl ${rocmSdk}/bin/hipify-perl "$@"
  '';
in
stdenv.mkDerivation {
  pname = "rccl-usb4-topology-gfx1151";
  version = "2026-10-20";
  src = "${therockSource}/rocm-systems/projects/rccl";
  patches = [ ./comm-hca.patch ];
  nativeBuildInputs = [
    cmake
    ninja
    pkg-config
    python3
    perl
    patchelf
  ];
  buildInputs = [
    rocmSdk
    rdma-core
    numactl
    libdrm
    fmt
  ];
  cmakeFlags = [
    "-DCMAKE_BUILD_TYPE=Release"
    "-DCMAKE_CXX_COMPILER=${rocmSdk}/bin/therock-hip-clang++"
    "-DCMAKE_PREFIX_PATH=${rocmSdk}"
    "-DROCM_PATH=${rocmSdk}"
    "-DEXPLICIT_ROCM_VERSION=10.0.0"
    "-DAMDGPU_TARGETS=gfx1151"
    "-DGPU_TARGETS=gfx1151"
    "-DBUILD_TESTS=OFF"
    "-DBUILD_BFD=OFF"
    "-DENABLE_DEVICE_LINKER=OFF"
    "-DGENERATE_SYM_KERNELS=OFF"
    "-DCMAKE_INSTALL_LIBDIR=lib"
    "-Dhipify-perl_executable=${hipify}"
  ];
  preConfigure = ''
    patchShebangs tools
  '';
  postFixup = ''
    for so in "$out"/lib/librccl.so.*; do
      [ -L "$so" ] && continue
      patchelf --add-rpath ${
        lib.escapeShellArg (
          lib.makeLibraryPath [
            rdma-core
            numactl
            libdrm
          ]
        )
      } "$so"
    done
  '';
  # Keep the compiler bounded even if the caller allows several derivations.
  enableParallelBuilding = true;
  NIX_BUILD_CORES = 8;
  meta.description = "RCCL with communicator-local USB4 HCA selection";
}
