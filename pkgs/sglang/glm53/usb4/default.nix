{
  lib,
  writeShellApplication,
  runCommand,
  python3,
  hostname,
  glm53-serve,
  sglang-glm53-rocm,
  therock-python-wheels,
  rccl-usb4-topology,
}:
let
  runtime = sglang-glm53-rocm.overrideAttrs (old: {
    pname = "sglang-glm53-usb4-rocm";
    postInstall = old.postInstall + ''
      site="$out/${python3.sitePackages}"
      patch --batch --fuzz=0 -p1 -d "$site" < ${./sglang-group-env.patch}
      cp ${./group_env.py} "$site/sglang/srt/distributed/usb4_group_env.py"
    '';
  });
  serve = glm53-serve.override { sglang-glm53-rocm = runtime; };
  bootstrap = runCommand "glm53-usb4-bootstrap" { } ''
    install -Dm444 ${./sitecustomize.py} $out/sitecustomize.py
  '';
  routingCheck = runCommand "glm53-usb4-routing-check" { nativeBuildInputs = [ hostname ]; } ''
    cp ${./test_cpu.py} test_cpu.py
    cp ${./group_env.py} group_env.py
    cp ${./preflight.py} preflight.py
    ${python3}/bin/python3 test_cpu.py ${runtime}/${python3.sitePackages}
    ${python3}/bin/python3 ${./test_launcher.py} ${../../../../lib/bench/glm53-node.sh}
    touch "$out"
  '';
  bootstrapEnvironment = ''
    export GLM_TRANSPORT=usb4-tp2pp2
    export GLM_PM4=0 GLM_CUDA_GRAPH=0 SGLANG_DSV41_MSAR=0
    # Loading HIP before torch must not recursively autoload libtorch_cpu as
    # a ROCm profiling tool. The normal SGLang wrapper honors an explicit "".
    export ROCP_TOOL_LIBRARIES="" ROCPROFILER_REGISTER_FORCE_LOAD=0
    export GLM_USB4_PREFLIGHT=${./preflight.py}
    export GLM_USB4_WHEEL_SITE=${therock-python-wheels}/${python3.sitePackages}
    export SGLANG_NCCL_SO_PATH=${rccl-usb4-topology}/lib/librccl.so.1
    export PYTHONPATH=${bootstrap}''${PYTHONPATH:+:$PYTHONPATH}
  '';
  libraryCheck = runCommand "glm53-usb4-library-check" { } ''
    ${bootstrapEnvironment}
    HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" \
      OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      ${runtime}/bin/sglang-python ${./test_libraries.py} > "$out"
  '';
in
writeShellApplication {
  name = "glm53-usb4-serve";
  derivationArgs = { inherit routingCheck libraryCheck; };
  text = bootstrapEnvironment + ''
    exec ${serve}/bin/glm53-serve "$@"
  '';
  passthru = { inherit runtime bootstrap serve; };
  meta.description = "GLM-5.3 FP8 TP2 x PP2 USB4 candidate (eager, host-staged RCCL)";
}
