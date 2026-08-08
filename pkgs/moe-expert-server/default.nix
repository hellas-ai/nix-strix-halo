{
  lib,
  writeShellApplication,
  therock-python,
}:

let
  source = ./.;
in
writeShellApplication {
  name = "moe-expert-server";
  runtimeInputs = [ therock-python ];
  text = ''
    if [[ "''${1-}" == "--reference-correctness" ]]; then
      shift
      exec ${therock-python}/bin/python ${source}/reference_correctness.py "$@"
    fi
    if [[ "''${1-}" == "--rdma-correctness" ]]; then
      shift
      exec ${therock-python}/bin/python ${source}/rdma_correctness.py "$@"
    fi
    exec ${therock-python}/bin/python ${source}/expert_server.py "$@"
  '';
  meta = {
    description = "Strix Halo resident MoE expert-shard server";
    maintainers = with lib.maintainers; [ georgewhewell ];
    platforms = [ "x86_64-linux" ];
  };
}
