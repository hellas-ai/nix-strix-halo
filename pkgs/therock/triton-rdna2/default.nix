# libtriton.so for TheRock's triton 3.9.0+git0a6e13e6 wheel, rebuilt from the same
# upstream commit with gfx10 (RDNA1/RDNA2) restored. Upstream #12042 (4c398335) mapped
# gfx10xx to ISAFamily::Unknown, so every gfx1030 (V620) compile fails in
# ConvertWarpPipeline ("unsupported target: 'gfx1030'"); every TheRock 10.2 torch pins
# exactly this triton, so the fix has to be this build, not a different triton.
#
# Only libtriton.so (the MLIR passes) and language/extra/hip/utils.py change. The AMD
# LLVM code generator (backends/amd/lib/libtriton_amd_codegen.so), libproton.so and the
# Python frontend stay the wheel's own files. Configured like setup.py does for the
# wheel (both backends, TritonRelBuildWithAsserts, same TRITON_VERSION) but offline:
# the prebuilt LLVM triton pins in cmake/llvm-info.json, nanobind at pyproject's pin.
{
  stdenv,
  fetchFromGitHub,
  fetchurl,
  autoPatchelfHook,
  cmake,
  ninja,
  python,
  nlohmann_json,
  zlib,
  zstd,
  libxml2,
  ncurses,
  tritonVersion,
}:
let
  rev = "0a6e13e6e31f18fa75a17ac72dee0dd1bcb507b8";
  llvmRev = "b010a18d";
  llvm = stdenv.mkDerivation {
    pname = "triton-llvm";
    version = llvmRev;
    src = fetchurl {
      url = "https://oaitriton.blob.core.windows.net/public/llvm-builds/llvm-${llvmRev}-ubuntu-x64-1.tar.gz";
      hash = "sha256-qPKWb8jK/zyMe4Y32jQSMcQyugAFzp2WCwl8XgDnhCg=";
    };
    nativeBuildInputs = [ autoPatchelfHook ];
    buildInputs = [
      stdenv.cc.cc.lib
      zlib
      zstd
      libxml2
      ncurses
    ];
    autoPatchelfIgnoreMissingDeps = true;
    dontStrip = true;
    installPhase = "cp -a . $out";
  };
  nanobind = fetchFromGitHub {
    owner = "wjakob";
    repo = "nanobind";
    rev = "v2.10.2";
    fetchSubmodules = true;
    hash = "sha256-io44YhN+VpfHFWyvvLWSanRgbzA0whK8WlDNRi3hahU=";
  };
in
stdenv.mkDerivation {
  pname = "triton-libtriton-rdna2";
  version = tritonVersion;
  src = fetchFromGitHub {
    owner = "triton-lang";
    repo = "triton";
    inherit rev;
    hash = "sha256-IHip2Wy9DXfezMwY5GsNuNURKeZ74tRZq4M8Se4aIVk=";
  };
  patches = [ ./restore-rdna1-rdna2.patch ];
  nativeBuildInputs = [
    cmake
    ninja
    python
  ];
  buildInputs = [
    zlib
    zstd
    libxml2
  ];
  dontUseCmakeConfigure = true;
  dontStrip = true;
  buildPhase = ''
    runHook preBuild
    export HOME=$TMPDIR
    # GCC 15's GC marker recurses deeply on AxisInfo.cpp and overflows the default 8 MiB stack.
    ulimit -s "$(ulimit -Hs)"
    mkdir -p build wheel/triton/_C
    cmake -S . -B build -G Ninja \
      -DCMAKE_BUILD_TYPE=TritonRelBuildWithAsserts \
      -DTRITON_BUILD_PYTHON_MODULE=ON \
      -DPython3_EXECUTABLE=${python.interpreter} \
      -DPython3_INCLUDE_DIR=${python}/include/${python.libPrefix} \
      "-DTRITON_CODEGEN_BACKENDS=nvidia;amd" \
      -DTRITON_PLUGIN_DIRS= \
      -DTRITON_WHEEL_DIR=$PWD/wheel \
      -DCMAKE_LIBRARY_OUTPUT_DIRECTORY=$PWD/wheel/triton/_C \
      -DTRITON_CACHE_PATH=$TMPDIR/triton-cache \
      -DTRITON_VERSION=${tritonVersion} \
      -Dnanobind_ROOT=${nanobind}/cmake \
      -DTRITON_OFFLINE_BUILD=ON \
      -DTRITON_BUILD_UT=OFF \
      -DTRITON_BUILD_PROTON=OFF \
      -DTRITON_EXT_ENABLED=0 \
      -DLLVM_SYSPATH=${llvm} \
      -DJSON_SYSPATH=${nlohmann_json} \
      -DTRITON_AMD_CODEGEN_PATH=/dev/null \
      -DLLVM_ENABLE_WERROR=OFF
    cmake --build build -j$NIX_BUILD_CORES --target triton
    runHook postBuild
  '';
  installPhase = ''
    mkdir -p $out/triton/_C $out/triton/language/extra/hip
    cp wheel/triton/_C/libtriton.so $out/triton/_C/
    cp third_party/amd/language/hip/utils.py $out/triton/language/extra/hip/utils.py
  '';
  passthru = { inherit llvm nanobind; };
}
