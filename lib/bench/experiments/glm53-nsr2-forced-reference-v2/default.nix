{ runCommand, python3, patch, admissionFix ? false }:

assert builtins.isBool admissionFix;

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
in
runCommand "sglang-rocm-gfx1151-nsr2-forced-reference${if admissionFix then "-admission" else ""}-0.5.20" {
  nativeBuildInputs = [ python3 patch ];
  passthru = {
    productionBaseline = baseline;
    diagnosticOnly = true;
    newArithmeticOrRecompiledLibraries = false;
    inherit admissionFix;
  };
  # Retain exact dependency/library bytes; no fixup, strip or wrapper rewriting
  # outside the explicit twelve-path transformation in package-source.py.
} ''
  export PYTHONDONTWRITEBYTECODE=1
  ${python3}/bin/python3 ${./package-source.py} construct \
    --baseline ${baseline} --candidate "$out" --profile ${./profile.json} \
    --patch ${assets}/0061.patch ${admissionArgs} --out "$TMPDIR/correspondence.json"
  NIX_PYTHONPATH="" PYTHONPATH="" ROCP_TOOL_LIBRARIES="" \
    HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" \
    OMP_NUM_THREADS=1 "$out/bin/sglang-python" ${./test-installed.py} \
    --runtime "$out" --baseline ${baseline} --profile ${./profile.json} \
    --auditor ${./package-source.py} --patch ${assets}/0061.patch \
    --reviewed-test ${assets}/reviewed-test.py ${admissionTestArgs} --out "$TMPDIR/installed-cpu.json"
  mkdir -p "$out/share/nsr2-forced-reference"
  cp "$TMPDIR/correspondence.json" "$out/share/nsr2-forced-reference/correspondence.json"
  cp "$TMPDIR/installed-cpu.json" "$out/share/nsr2-forced-reference/installed-cpu.json"
''
