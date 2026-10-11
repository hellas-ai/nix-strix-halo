{
  gnugrep,
  patch,
  pythonPackages,
  runCommand,
  sglang-glm53-rocm,
  baseRuntime ? null,
  capturePlan ? ../../../lib/bench/experiments/glm53-kda-cache-boundary-v1/plan.json,
  capturePatch ? ../../../lib/bench/experiments/glm53-kda-cache-boundary-v1/capture.patch,
}:
let
  assets = ../../../lib/bench/experiments/glm53-kda-cache-boundary-v1;
  # An explicit immutable base is required for an NSR2 observer overlay.
  # Like the existing NSR2 builder, a pre-existing store base uses --impure.
  baseline = if baseRuntime == null then null else builtins.storePath (toString baseRuntime);
  diagnostic = sourceBase: {
    enabledByDefault = false;
    environmentVariable = "SGLANG_GLM53_KDA_CACHE_BOUNDARY_PLAN";
    inherit sourceBase;
    gpuQualification = "UNASSESSED";
    modelQualification = "UNASSESSED";
  };
in
if baseline != null then
  runCommand "sglang-rocm-gfx1151-nsr2-kda-cache-boundary-0.5.20" {
    nativeBuildInputs = [ patch pythonPackages.python ];
    passthru.kdaCacheBoundaryDiagnostic = diagnostic (toString baseline);
  } ''
    export PYTHONDONTWRITEBYTECODE=1
    NIX_PYTHONPATH="" PYTHONPATH="" ROCP_TOOL_LIBRARIES="" \
      HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" \
      ${pythonPackages.python.interpreter} ${assets}/installed-cpu.py \
      --construct --baseline-runtime ${baseline} --runtime "$out" \
      --plan ${capturePlan} --patch ${capturePatch} > "$TMPDIR/kda-cache-boundary-installed-cpu.json"
    cat "$TMPDIR/kda-cache-boundary-installed-cpu.json"
  ''
else
sglang-glm53-rocm.overrideAttrs (old: {
  pname = "${old.pname}-kda-cache-boundary";
  nativeBuildInputs = (old.nativeBuildInputs or [ ]) ++ [ patch gnugrep ];
  postFixup = (old.postFixup or "") + ''
    cd "$out/lib/python3.13/site-packages"
    ${patch}/bin/patch --batch --fuzz=0 -p1 < ${capturePatch} > "$TMPDIR/kda-cache-boundary-patch.log"
    if ${gnugrep}/bin/grep -Ei 'offset|fuzz' "$TMPDIR/kda-cache-boundary-patch.log"; then
      exit 1
    fi
    PYTHONDONTWRITEBYTECODE=1 ${pythonPackages.python.interpreter} ${assets}/installed-cpu.py \
      --package "$out/lib/python3.13/site-packages/sglang" --plan ${capturePlan} --patch ${capturePatch}
  '';
  passthru = (old.passthru or { }) // {
    kdaCacheBoundaryDiagnostic = diagnostic "h6wrps3l5p3syz9jikv7v4wa6mykldcv";
  };
})
