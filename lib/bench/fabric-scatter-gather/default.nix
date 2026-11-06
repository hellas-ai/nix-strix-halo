{
  lib,
  writeShellApplication,
  therock-python,
}:

writeShellApplication {
  name = "fabric-scatter-gather";
  runtimeInputs = [ therock-python ];
  text = ''
    exec ${therock-python}/bin/python ${./fabric_scatter_gather.py} "$@"
  '';
  meta = {
    description = "Four-node RCCL MoE activation scatter/gather microbenchmark worker";
    maintainers = with lib.maintainers; [ georgewhewell ];
    platforms = [ "x86_64-linux" ];
  };
}
