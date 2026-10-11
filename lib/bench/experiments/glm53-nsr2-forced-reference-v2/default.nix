{ runCommand, python3, patch, admissionFix ? false, checkpointGridFix ? false, cacheDepthDiagnostic ? false, moeWmma ? false, mhcPrefill ? false }:

assert builtins.isBool admissionFix;
assert builtins.isBool checkpointGridFix;
assert builtins.isBool cacheDepthDiagnostic;
assert builtins.isBool moeWmma;
assert builtins.isBool mhcPrefill;

# Experimental diagnostic only. Never derives from the current h6 package.
# storePath records the existing immutable production closure as an input.
# This deliberately requires --impure for an already-present pinned store base;
# a plain string/toPath would silently omit its build dependency.
let
  baseline = builtins.storePath "/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20";
  assets = ../glm53-nsr2-forced-reference-v1/assets;
  admissionPatch = ../../../../pkgs/sglang/glm53/patches/0053-glm53-chunked-owned-row-admission.patch;
  admissionArgs = if admissionFix then "--admission-fix --admission-patch ${admissionPatch}" else "";
  admissionTestArgs = if admissionFix then "${admissionArgs} --admission-test ${../../test-glm53-chunked-admission.py}" else "";
  checkpointArgs = if checkpointGridFix then "--checkpoint-grid-fix --checkpoint-grid-patch ${./0039-nsr2-absolute-checkpoint-grid.patch}" else "";
  checkpointTestArgs = if checkpointGridFix then "${checkpointArgs} --checkpoint-grid-test ${./test-checkpoint-grid.py} --checkpoint-fixture ${../../glm53-checkpoint-grid-cpu.py}" else "";
  diagnosticPatch = ../../../../pkgs/sglang/glm53/patches/0060-glm53-cache-depth-diagnostic.patch;
  diagnosticArgs = if cacheDepthDiagnostic then "--cache-depth-diagnostic --cache-depth-patch ${diagnosticPatch}" else "";
  diagnosticTestArgs = if cacheDepthDiagnostic then "${diagnosticArgs} --cache-depth-test ${../../glm53-cache-depth-diagnostic-cpu.py}" else "";
  wmmaArgs = if moeWmma then "--moe-wmma --moe-wmma-patch ${../../../../pkgs/sglang/glm53/patches/0016-glm53-moe-wmma-prefill.patch}" else "";
  mhcArgs = if mhcPrefill then "--mhc-prefill --mhc-prefill-patch ${../../../../pkgs/sglang/glm53/patches/0017-glm53-mhc-prefill.patch}" else "";
in
runCommand "sglang-rocm-gfx1151-nsr2-forced-reference${if admissionFix then "-admission" else ""}${if checkpointGridFix then "-checkpoint-grid" else ""}${if cacheDepthDiagnostic then "-cache-depth" else ""}${if moeWmma then "-moe-wmma" else ""}${if mhcPrefill then "-mhc-prefill" else ""}-0.5.20" {
  nativeBuildInputs = [ python3 patch ];
  passthru = {
    productionBaseline = baseline;
    diagnosticOnly = true;
    newArithmeticOrRecompiledLibraries = moeWmma || mhcPrefill;
    inherit admissionFix checkpointGridFix cacheDepthDiagnostic moeWmma mhcPrefill;
  };
  # Retain exact dependency/library bytes; no fixup, strip or wrapper rewriting
  # outside the explicit twelve-path transformation in package-source.py.
} ''
  export PYTHONDONTWRITEBYTECODE=1
  ${python3}/bin/python3 ${./package-source.py} construct \
    --baseline ${baseline} --candidate "$out" --profile ${./profile.json} \
    --patch ${assets}/0061.patch ${admissionArgs} ${checkpointArgs} ${diagnosticArgs} ${wmmaArgs} ${mhcArgs} --out "$TMPDIR/correspondence.json"
  NIX_PYTHONPATH="" PYTHONPATH="" ROCP_TOOL_LIBRARIES="" \
    HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" \
    OMP_NUM_THREADS=1 "$out/bin/sglang-python" ${./test-installed.py} \
    --runtime "$out" --baseline ${baseline} --profile ${./profile.json} \
    --auditor ${./package-source.py} --patch ${assets}/0061.patch \
    --reviewed-test ${assets}/reviewed-test.py ${admissionTestArgs} ${checkpointTestArgs} ${diagnosticTestArgs} ${wmmaArgs} ${mhcArgs} --out "$TMPDIR/installed-cpu.json"
  mkdir -p "$out/share/nsr2-forced-reference"
  cp "$TMPDIR/correspondence.json" "$out/share/nsr2-forced-reference/correspondence.json"
  cp "$TMPDIR/installed-cpu.json" "$out/share/nsr2-forced-reference/installed-cpu.json"
''
