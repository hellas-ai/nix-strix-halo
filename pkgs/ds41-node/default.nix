{
  lib,
  stdenvNoCC,
  bash,
  binutils,
  coreutils,
  gawk,
  gnugrep,
  util-linux,
  makeWrapper,
  writeText,
  sglang-v41-rocm,
  therock-python-wheels,
  rocm-pm4-bootstrap,
  rocm-pm4-clr-split,
  rocm-pm4-rocr-split,
  modelSnapshotUuid ? "c609331f-926a-4791-8ac4-b143a66a9af5",
}:

assert builtins.match "[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}" modelSnapshotUuid != null;
let
  pm4Env = writeText "ds41-pm4-env.sh" ''
    # Preload into the same wheel environment as the pinned SGLang runtime.
    export PYTHONPATH=${rocm-pm4-bootstrap}''${PYTHONPATH:+:$PYTHONPATH}
    export DS41_PM4_CLR=${rocm-pm4-clr-split}/lib/libamdhip64.so.7
    export DS41_PM4_ROCR=${rocm-pm4-rocr-split}/lib/libhsa-runtime64.so.1
    export DS41_PM4_SITE=${therock-python-wheels}/lib/python3.13/site-packages
    export DEBUG_HIP_GRAPH_PM4=1 DEBUG_HIP_GRAPH_PM4_UNQUALIFIED=0 DEBUG_HIP_GRAPH_PM4_SPLIT=1
  '';
in
stdenvNoCC.mkDerivation {
  name = "ds41-node";
  dontUnpack = true;
  nativeBuildInputs = [ makeWrapper ];

  installPhase = ''
    runHook preInstall
    install -Dm644 ${../../lib/bench/ds41-node.sh} "$out/libexec/ds41-node.sh"
    install -Dm644 ${../../lib/bench/ds41-model-check.py} "$out/libexec/ds41-model-check.py"
    # The model content identity stays fixed when the fleet publishes a new
    # immutable storage snapshot. Pin that storage identity in the package.
    substituteInPlace "$out/libexec/ds41-model-check.py" \
      --replace-fail 'c609331f-926a-4791-8ac4-b143a66a9af5' '${modelSnapshotUuid}'
    install -Dm644 ${pm4Env} "$out/libexec/ds41-pm4-env.sh"
    makeWrapper ${bash}/bin/bash "$out/bin/ds41-node" \
      --add-flags "$out/libexec/ds41-node.sh" \
      --set-default DS41_BINARY ${lib.getExe sglang-v41-rocm} \
      --set DS41_PM4_ENV "$out/libexec/ds41-pm4-env.sh" \
      --prefix PATH : ${
        lib.makeBinPath [
          bash
          binutils
          coreutils
          gawk
          gnugrep
          util-linux
        ]
      }
    runHook postInstall
  '';

  meta = {
    description = "Run a native DeepSeek V4.1 Flash TP4 rank on Strix Halo";
    mainProgram = "ds41-node";
    platforms = [ "x86_64-linux" ];
    maintainers = [ lib.maintainers.georgewhewell ];
  };
}
