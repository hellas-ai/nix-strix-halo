{
  lib,
  sdkRdmaFor ? null,
  provider ? "therock-bin",
  rocmTarget,
  rocmTargets,
  sources,
  therockPythonConfig ? import ../pkgs/therock/python-config.nix { inherit lib; },
}:

let
  providers = import ../lib/providers.nix { inherit lib; };
  assertionOk = providers.assertRocmProvider provider;

  therockBinOverlay = import ../pkgs/therock {
    inherit lib rocmTargets sdkRdmaFor;
    target = rocmTarget;
    therockRocmSources = sources.rocm;
    therockPythonWheelSources = sources.pythonWheels;
    inherit therockPythonConfig;
  };

in

assert assertionOk;

final: prev: if !prev.stdenv.hostPlatform.isLinux then { } else therockBinOverlay final prev
