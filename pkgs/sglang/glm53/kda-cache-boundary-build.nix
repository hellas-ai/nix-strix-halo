# Explicit experimental expression; default overlays/production are unchanged.
{ pkgs }:
let
  runtime = pkgs.callPackage ./kda-cache-boundary.nix {
    pythonPackages = pkgs.python313Packages;
  };
  serve = pkgs.glm53-serve.override { sglang-glm53-rocm = runtime; };
in
{
  inherit runtime serve;
}
