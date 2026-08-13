{
  lib,
  fetchFromGitHub,
  pythonPackages,
  sglangRocm,
}:

let
  revision = "b6a09f38fcc5e96574324b4acc19d421c539cfc6";
  h3Src = fetchFromGitHub {
    owner = "sgl-project";
    repo = "sglang";
    rev = revision;
    hash = "sha256-6dOPfG+DMod67l3pC3+/Z/E/XrY+i6cdfkw++2SQ4H4=";
  };
  diffusionDependencies = with pythonPackages; [
    # The base package deliberately contains only the autoregressive server
    # closure. MiniMax-H3 enters through SGLang's multimodal diffusion server.
    # Keep its small media/config layer here and CUDA-only extras out.
    addict
    cloudpickle
    diffusers
    imageio
    imageio-ffmpeg
    pyyaml
  ];
  h3PostPatch = ''
    substituteInPlace sglang/multimodal_gen/runtime/layers/quantization/mxfp4.py \
      --replace-fail 'import logging' $'import logging\nimport os' \
      --replace-fail \
        $'_is_hip = is_hip()\n\nif _is_hip:' \
        $'_is_hip = is_hip()\n\nif _is_hip and os.environ.get("SGLANG_USE_AITER", "0") == "1":'

    substituteInPlace sglang/srt/layers/quantization/mxfp4.py \
      --replace-fail \
        $'_is_cpu_amx_available = cpu_has_amx_support()\n\nif _is_hip:' \
        $'_is_cpu_amx_available = cpu_has_amx_support()\n\nif _use_aiter:'

    # H3 needs only the base quantization type. Avoid importing every optional
    # CUDA/ROCm/NPU quantizer while config discovery selects an unquantized model.
    substituteInPlace sglang/multimodal_gen/configs/models/dits/base.py \
      --replace-fail \
        'from sglang.multimodal_gen.runtime.layers.quantization import QuantizationConfig' \
        'from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import QuantizationConfig'

    substituteInPlace sglang/srt/layers/quantization/__init__.py \
      --replace-fail 'import builtins' $'import builtins\nimport os' \
      --replace-fail \
        $'from sglang.srt.layers.quantization.quark.quark import QuarkConfig\nfrom sglang.srt.layers.quantization.quark_int4fp8_moe import QuarkInt4Fp8Config' \
        $'if os.environ.get("SGLANG_USE_AITER", "0") == "1":\n    from sglang.srt.layers.quantization.quark.quark import QuarkConfig\n    from sglang.srt.layers.quantization.quark_int4fp8_moe import QuarkInt4Fp8Config\nelse:\n    QuarkConfig = DummyConfig\n    QuarkInt4Fp8Config = DummyConfig'

    # Avoid a Python 3.13 recursive-import failure while the CLI resolves the
    # deeper diffusion serve module. Preserve the public API lazily.
    substituteInPlace sglang/multimodal_gen/__init__.py \
      --replace-fail \
        $'from sglang.multimodal_gen.configs.pipeline_configs import PipelineConfig\nfrom sglang.multimodal_gen.configs.sample import SamplingParams\nfrom sglang.multimodal_gen.runtime.entrypoints.diffusion_generator import DiffGenerator' \
        $'def __getattr__(name):\n    if name == "PipelineConfig":\n        from sglang.multimodal_gen.configs.pipeline_configs import PipelineConfig\n        return PipelineConfig\n    if name == "SamplingParams":\n        from sglang.multimodal_gen.configs.sample import SamplingParams\n        return SamplingParams\n    if name == "DiffGenerator":\n        from sglang.multimodal_gen.runtime.entrypoints.diffusion_generator import DiffGenerator\n        return DiffGenerator\n    raise AttributeError(name)'
  '';
in
(sglangRocm.override {
  packageVariant = "h3";
  packageVersion = "0.5.17";
  packageCacheTag = "sglang-0.5.17-h3";
  packageSrc = h3Src;
  packagePatches = [
    ./patches/0001-cache-dit-optional.patch
    ./patches/0002-diffusion-cli-spawn.patch
    ./patches/0003-bounded-shard-prefetch.patch
    ./patches/0004-stream-identity-weights.patch
  ];
  packageExtraDependencies = diffusionDependencies;
  packagePostPatch = h3PostPatch;
  packageDoCheck = false;
  packageDoInstallCheck = false;
}).overrideAttrs (old: {
  passthru = (old.passthru or { }) // {
    inherit revision;
    modelFamily = "MiniMax-H3";
  };

  meta = (old.meta or { }) // {
    description = "SGLang MiniMax-H3 server packaged against the target-specific TheRock ROCm stack";
    homepage = "https://docs.sglang.io/cookbook/diffusion/MiniMax/MiniMax-H3";
    license = lib.licenses.asl20;
  };
})
