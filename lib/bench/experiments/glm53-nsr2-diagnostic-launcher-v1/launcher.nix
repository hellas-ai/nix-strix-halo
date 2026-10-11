{ callPackage, python3, diagnosticRuntime ? null, sourcePlan ? ./plan-unbound.json
, observerPlan ? null, observerCPU ? null }:

# Root supplies the completed exact NSR2 overlay. No current SGLang package
# default or newly selected ROCm/PM4 dependency enters this experiment.
assert diagnosticRuntime != null;
assert builtins.hashFile "sha256" ../../../../pkgs/sglang/glm53/serve.nix
  == "ee79c52433e0ba5113e289228cd008f37e7354c1afb9247eaf19579a70bc871a";
assert builtins.hashFile "sha256" ../../../../lib/bench/glm53-node.sh
  == "8ba67a4d98d1f2f29d98b4d7cab17ce7484bdc969e529e98966b086a628ecb94";
let
  fixed = builtins.storePath;
  plan = builtins.fromJSON (builtins.readFile sourcePlan);
  observerEnabled = plan ? kda_observer;
  observerBase = if observerEnabled then fixed plan.kda_observer.immediate_base else null;
  observerInputs = if observerEnabled then [ observerBase observerPlan observerCPU ] else [];
  # Every absolute store root opened by launcher-source.py, including proof-only
  # historical inputs. JSON path strings alone do not carry a Nix dependency.
  proofInputs = map fixed [
    "/nix/store/y217sbfy6293ji4z1zc898186dlfd3v9-glm53-serve"
    "/nix/store/l32sbq645v6qxsmqwbm751ypzhmlf1jb-glm53-serve"
    "/nix/store/sv4cy8imw63axx9s0kw7rkghyfmd3fqp-glm53-node.sh"
    "/nix/store/f7in8lnqwa9rp4xm33gryfplljkgghws-pm4-bootstrap"
    "/nix/store/gf68zwwwdsp8yd7fcrg3rdz4yg42j6p3-clr-sdk10-pm4-split-7.15.26333-pm4-7dda3ac-kpack"
    "/nix/store/1x06axw02vcg04pv3i26ycm2sj120jld-rocr-sdk10-pm4-scratchless-tmpring-dispatchptr-hypothesis-1"
    "/nix/store/wj1f56qky4pmjc7l0r6b6l7whnnw7hp6-python3-3.13.15"
    "/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7"
    "/nix/store/78y0gd6mgfzi329mpqjm85j6qdawdal7-python3.13-therock-python-wheels-gfx1151-10.0.0"
    "/nix/store/xfcs6p2a4aqfimb8i2nxb358ak0zmic8-mscclpp-gfx1151-0.9.0"
  ] ++ (if observerEnabled then [ observerBase ] else []);
  serving = callPackage ../../../../pkgs/sglang/glm53/serve.nix {
    sglang-glm53-rocm = diagnosticRuntime;
    therock-python-wheels = fixed "/nix/store/78y0gd6mgfzi329mpqjm85j6qdawdal7-python3.13-therock-python-wheels-gfx1151-10.0.0";
    rocm-pm4-bootstrap = fixed "/nix/store/f7in8lnqwa9rp4xm33gryfplljkgghws-pm4-bootstrap";
    rocm-pm4-clr-split = fixed "/nix/store/gf68zwwwdsp8yd7fcrg3rdz4yg42j6p3-clr-sdk10-pm4-split-7.15.26333-pm4-7dda3ac-kpack";
    rocm-pm4-rocr-split = fixed "/nix/store/1x06axw02vcg04pv3i26ycm2sj120jld-rocr-sdk10-pm4-scratchless-tmpring-dispatchptr-hypothesis-1";
    python3 = fixed "/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7";
    bash = fixed "/nix/store/2ndah67h0z5m31v2wkdmg2md4380ggr5-bash-interactive-5.3p15";
    coreutils = fixed "/nix/store/xjl7p8dvyk2j53kqf7f43kdj4ypbxz7g-coreutils-9.11";
    gawk = fixed "/nix/store/9zib1q94gka8i5q530364cvy25504qz5-gawk-5.4.1";
    gnugrep = fixed "/nix/store/xmvbzzxm5snla5a2cyfhm7hjy9bifx7n-gnugrep-3.12";
    hostname = fixed "/nix/store/3nlhbp13v0hz8277463qrb5g08mbzhmm-hostname-hostname-debian-3.25";
  };
in
assert if observerEnabled then observerPlan != null && observerCPU != null
  && plan.kda_observer.enabled == true
  && builtins.hashFile "sha256" observerPlan == plan.kda_observer.plan.sha256
  && builtins.hashFile "sha256" observerCPU == plan.kda_observer.installed_cpu.sha256
else observerPlan == null && observerCPU == null;
serving.overrideAttrs (old: {
  name = "glm53-serve-nsr2-forced-reference";
  inherit proofInputs;
  inherit observerInputs;
  passthru = (old.passthru or {}) // {
    experimentalDiagnosticOnly = true;
    exactRuntime = diagnosticRuntime;
    liveModuleAndMappedLibraryIdentityAssessed = false;
  };
  buildCommand = old.buildCommand + ''
    for proof in ${builtins.concatStringsSep " " proofInputs}; do
      test -e "$proof"
    done
  '' + (if observerEnabled then ''
    mkdir -p "$out/share/nsr2-forced-reference"
    cp ${observerPlan} "$out/share/nsr2-forced-reference/kda-observer-plan.json"
    cp ${observerCPU} "$out/share/nsr2-forced-reference/kda-observer-installed-cpu.json"
  '' else "") + ''
    PYTHONDONTWRITEBYTECODE=1 ${python3}/bin/python3 ${./launcher-source.py} \
      --runtime ${diagnosticRuntime} --launcher "$out" --plan ${sourcePlan} \
      --builder ${../../../../pkgs/sglang/glm53/serve.nix} \
      --node-source ${../../../../lib/bench/glm53-node.sh} ${if observerEnabled then "--observer-plan \"$out/share/nsr2-forced-reference/kda-observer-plan.json\" --observer-cpu \"$out/share/nsr2-forced-reference/kda-observer-installed-cpu.json\"" else ""} \
      --out "$TMPDIR/launcher-source.json"
    mkdir -p "$out/share/nsr2-forced-reference"
    cp "$TMPDIR/launcher-source.json" "$out/share/nsr2-forced-reference/launcher-source.json"
  '';
})
