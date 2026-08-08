{
  amd-aiter,
  fetchFromGitHub,
  lib,
  ...
}:

# Slim override of nixpkgs' ROCm/aiter packaging. Keep the upstream
# derivation and only add local gfx1151 fixes plus runtime CK layout
# compatibility for AITER's JIT code.
amd-aiter.overridePythonAttrs (old: {
  # SGLang 0.5.14's official ROCm image pins this newer AITER revision.  The
  # 0.1.11.post1 tag lacks shuffle_scale and the extended shuffle_weight API
  # that SGLang imports before model construction.
  src = fetchFromGitHub {
    owner = "ROCm";
    repo = "aiter";
    rev = "7d604afe5fa7efba63c0dce323b95d9daf2db112";
    hash = "sha256-OAtnNIwJWLfg6oByfpLi2ugWpmnSHm+H4ZBBSrf2xf0=";
  };

  # FlyDSL only backs optional AOT/tuned kernel families at this revision.
  # The gfx1151 DSV4 path intentionally uses CK/Triton fallbacks, and FlyDSL
  # is neither packaged in nixpkgs nor selected by our runtime configuration.
  pythonRemoveDeps = (old.pythonRemoveDeps or [ ]) ++ [ "flydsl" ];

  patches =
    (old.patches or [ ])
    ++ (
      let
        patchDir = ./patches;
        entries = builtins.attrNames (builtins.readDir patchDir);
        # The SGLang 0.5.14-pinned AITER revision already carries the
        # non-GFX9 permlanex16 reduction fallback from our 0002 patch.
        # Applying the older patch would both fail and risk replacing the
        # newer upstream implementation.
        patches = builtins.filter (
          n:
          lib.hasSuffix ".patch" n
          && n != "0002-gfx1151-hip-reduce-rdna-fallbacks.patch"
        ) entries;
      in
      map (p: patchDir + "/${p}") patches
    );

  postPatch =
    lib.replaceStrings
      [
        ''"flydsl==0.0.1.dev95158637"''
        "$'prepare_packaging()\\n\\n\\nclass'"
        "$'if not os.path.exists(\"aiter_meta\"): prepare_packaging()\\n\\n\\nclass'"
      ]
      [
        ''"flydsl==0.2.0"''
        "$'    prepare_packaging()\\n    packages'"
        "$'    if not os.path.exists(\"aiter_meta\"): prepare_packaging()\\n    packages'"
      ]
      (old.postPatch or "")
    + ''
    # Unknown ROCm architectures must bypass the tuned one-stage table and
    # continue into AITER's generic two-stage CK selection instead of raising
    # KeyError. Keep this guard next to the downstream patch so an upstream
    # source change cannot silently drop the gfx1151 fallback.
    if grep -Fq 'fused_moe_1stage_dict[get_gfx()]' aiter/fused_moe.py; then
      echo "unsafe AITER fused-MoE architecture lookup survived patching" >&2
      exit 1
    fi
    grep -Fq 'fused_moe_1stage_dict.get(get_gfx(), {})' aiter/fused_moe.py

    # This AITER revision upstreamed the intent of local patch 0002. Assert
    # that the gfx11-safe implementation remains present when the pin moves.
    grep -Fq 'warp_permlanex16' csrc/include/hip_reduce.h
    grep -Fq '#if defined(__GFX9__)' csrc/include/hip_reduce.h
    grep -Fq 'local = reduce_op(warp_permlanex16(local), local);' csrc/include/hip_reduce.h

    # Generic quant JIT modules instantiate Opus FP8 helpers even for MXFP4.
    # gfx1151 cannot assemble the packed CDNA/RDNA4 conversion instructions.
    grep -Fq 'AITER_OPUS_RDNA3_NO_PK_FP8' csrc/include/aiter_opus_plus.h
    grep -Fq 'hip_fp8_impl::to_float8<4, 3, float, false, true>' csrc/include/aiter_opus_plus.h

    # Triton grouped kernels use this value to remap program IDs for cache
    # locality. gfx1151 is a single-XCD device, not an eight-XCD MI-series GPU.
    grep -Fq 'if get_arch() == "gfx1151":' aiter/ops/triton/utils/device_info.py

    # V620 is a supported TheRock deployment target. AITER must accept it at
    # import/JIT time even though tuned one-stage tables remain unavailable.
    grep -Fq '19: "gfx1030"' aiter/jit/utils/build_targets.py
    grep -Fq '"gfx1030": 72' aiter/jit/utils/build_targets.py
    grep -Fq '"gfx1030",' aiter/jit/core.py
  '';

  postInstall = (old.postInstall or "") + ''
    # AITER's JIT code still looks for the pre-ROCm-7 Composable Kernel
    # layout directly under 3rdparty/composable_kernel. TheRock sources use
    # the projects/composablekernel layout, so add compatibility links.
    for site in "$out"/lib/python*/site-packages; do
      ck="$site/aiter_meta/3rdparty/composable_kernel"
      ck_project="$ck/projects/composablekernel"
      if [[ -d "$ck_project" ]]; then
        ln -sfn "$ck_project/include" "$ck/include"
        ln -sfn "$ck_project/library" "$ck/library"
        ln -sfn "$ck_project/example" "$ck/example"
      fi
    done
  '';

  passthru = (old.passthru or { }) // {
    tests = lib.mapAttrs (
      _: drv:
      drv.overrideAttrs (oldDrv: {
        env = (oldDrv.env or { }) // {
          GPU_ARCHS = "gfx1151";
          PYTORCH_ROCM_ARCH = "gfx1151";
        };
      })
    ) (old.passthru.tests or { });
  };
})
