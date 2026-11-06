{
  lib,
  writeShellApplication,
  therock-python,
}:

writeShellApplication {
  name = "moe-expert-microbench";
  runtimeInputs = [ therock-python ];
  text = ''
    exec ${therock-python}/bin/python ${./moe_expert_microbench.py} "$@"
  '';
  meta = {
    description = "Strix Halo resident MoE expert weight-read microbenchmark";
    maintainers = with lib.maintainers; [ georgewhewell ];
    platforms = [ "x86_64-linux" ];
  };
}
