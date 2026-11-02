{ python3, runCommand, writeShellApplication }:
let
  checked = runCommand "glm53-triton-cache-seed-check" { nativeBuildInputs = [ python3 ]; } ''
    cp ${./seed.py} seed.py
    cp ${./test_seed.py} test_seed.py
    python3 test_seed.py
    touch "$out"
  '';
in
writeShellApplication {
  name = "glm53-triton-cache-seed";
  runtimeInputs = [ python3 ];
  derivationArgs = {
    seedCheck = checked;
    passthru.tests = { inherit checked; };
  };
  text = ''
    exec python3 ${./seed.py} "$@"
  '';
  meta.description = "Validate and relocate a pinned GLM Triton warm-cache seed";
}
