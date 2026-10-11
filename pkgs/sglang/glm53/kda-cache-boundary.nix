{
  gnugrep,
  patch,
  pythonPackages,
  sglang-glm53-rocm,
}:
let
  assets = ../../../lib/bench/experiments/glm53-kda-cache-boundary-v1;
in
sglang-glm53-rocm.overrideAttrs (old: {
  pname = "${old.pname}-kda-cache-boundary";
  nativeBuildInputs = (old.nativeBuildInputs or [ ]) ++ [ patch gnugrep ];
  postFixup = (old.postFixup or "") + ''
    cd "$out/lib/python3.13/site-packages"
    ${patch}/bin/patch --batch --fuzz=0 -p1 < ${assets}/capture.patch > "$TMPDIR/kda-cache-boundary-patch.log"
    if ${gnugrep}/bin/grep -Ei 'offset|fuzz' "$TMPDIR/kda-cache-boundary-patch.log"; then
      exit 1
    fi
    PYTHONDONTWRITEBYTECODE=1 ${pythonPackages.python.interpreter} ${assets}/installed-cpu.py \
      --package "$out/lib/python3.13/site-packages/sglang"
  '';
  passthru = (old.passthru or { }) // {
    kdaCacheBoundaryDiagnostic = {
      enabledByDefault = false;
      environmentVariable = "SGLANG_GLM53_KDA_CACHE_BOUNDARY_PLAN";
      sourceBase = "h6wrps3l5p3syz9jikv7v4wa6mykldcv";
      gpuQualification = "UNASSESSED";
      modelQualification = "UNASSESSED";
    };
  };
})
