{
  gnugrep,
  patch,
  pythonPackages,
  sglang-glm53-moe-observer-rocm,
}:

# Separate unpromoted experiment. Both OFF/ON use this exact runtime; the
# observer remains disabled. No production package or launcher is changed.
let
  directory = ../../../lib/bench/experiments/glm53-moe-expert-pair-runtime-v1;
  sitePackages = pythonPackages.python.sitePackages;
in
sglang-glm53-moe-observer-rocm.overrideAttrs (old: {
  pname = "${old.pname}-expert-pair";
  nativeBuildInputs = (old.nativeBuildInputs or [ ]) ++ [ patch gnugrep ];
  postFixup = old.postFixup + ''
    pair_log="$TMPDIR/glm53-expert-pair-patch.log"
    ${patch}/bin/patch --batch --fuzz=0 -p1 -d "$out/${sitePackages}" \
      < ${directory}/pair.patch > "$pair_log"
    cat "$pair_log"
    if ${gnugrep}/bin/grep -Eiq '\b(offset|fuzz)\b' "$pair_log"; then
      echo "GLM expert pair patch must apply with zero fuzz and zero offset" >&2
      exit 1
    fi
    ROCP_TOOL_LIBRARIES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" \
      OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      "$out/bin/sglang-python" ${directory}/test-dispatch.py \
      --source "$out/${sitePackages}/sglang" --installed
  '';
  passthru = (old.passthru or { }) // {
    glm53ExpertPair = {
      baselineRuntime = sglang-glm53-moe-observer-rocm;
      environmentVariable = "SGLANG_GLM53_MOE_EXPERT_PAIR";
      defaultEnabled = false;
      nativeQualification = "UNASSESSED";
      modelQualification = "UNASSESSED";
    };
  };
})
