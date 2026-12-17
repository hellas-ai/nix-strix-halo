{
  lib,
  symlinkJoin,
  writeShellApplication,
  sglang-glm53-rocm,
}:

# Offline per-rank TP checkpoints for the sharded_state loader (patch 0028),
# produced on a GPU-less host by this runtime's own GLM-5.3 weight loaders.
# SGLANG_GLM53_FUSED_QKVBFG=1 is the glm53-serve default; it fixes the KDA
# projection layout, and the loader rejects files written for another one.
let
  src = lib.fileset.toSource {
    root = ./.;
    fileset = lib.fileset.fileFilter (f: f.hasExt "py") ./.;
  };
  entry =
    name: script: description:
    writeShellApplication {
      inherit name;
      text = ''
        export HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" SGLANG_GLM53_FUSED_QKVBFG=1 PYTHONDONTWRITEBYTECODE=1
        exec ${sglang-glm53-rocm}/bin/sglang-python ${src}/${script} "$@"
      '';
      meta.description = description;
    };
in
symlinkJoin {
  name = "glm53-preshard";
  paths = [
    (entry "glm53-preshard" "preshard.py"
      "Write per-rank GLM-5.3 TP checkpoints for --load-format sharded_state"
    )
    (entry "glm53-preshard-verify" "verify.py"
      "Compare one rank's pre-sharded files with the stock loader, byte for byte"
    )
  ];
  meta.mainProgram = "glm53-preshard";
}
