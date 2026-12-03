{
  apple-sdk_26,
  lib,
  callPackage,
  cctools,
  darwin,
  mlxPackage,
  mlxMetalPackage,
  python312,
  pyproject-build-systems,
  pyproject-nix,
  runCommand,
  runtimeShell,
  uv2nix,
  inkling ? false,
}:

let
  pname = if inkling then "vllm-metal-inkling" else "vllm-metal";
  workspaceRoot = if inkling then ./inkling else ./.;
  version =
    (builtins.fromTOML (builtins.readFile (workspaceRoot + "/pyproject.toml"))).project.version;
  lock = builtins.fromTOML (builtins.readFile (workspaceRoot + "/uv.lock"));
  lockedVersion = name: (lib.findFirst (package: package.name == name) null lock.package).version;

  workspace = uv2nix.lib.workspace.loadWorkspace {
    inherit workspaceRoot;
  };

  # Keep uv2nix's dependency metadata while replacing the binary wheels with
  # the source-built MLX outputs.  pyproject-nix follows the `dependencies`
  # passthru attribute recursively when constructing the virtual environment,
  # so inserting an ordinary Nixpkgs Python package directly would discard the
  # lock-file dependency graph.
  useSourcePackage =
    uvPackage: sourcePackage:
    uvPackage.overrideAttrs (_: {
      phases = [ "installPhase" ];
      installPhase = ''
        mkdir -p "$out"
        cp -a ${sourcePackage}/. "$out/"
      '';
    });

  pythonSet = (callPackage pyproject-nix.build.packages { python = python312; }).overrideScope (
    lib.composeManyExtensions [
      pyproject-build-systems.overlays.wheel
      # Keep the paired upstream Darwin wheels together to preserve their
      # tested Python/native ABI and avoid duplicating vLLM's native release
      # build.  MLX and MLX-Metal are still replaced below with JACCL-enabled
      # builds from pinned source.
      (workspace.mkPyprojectOverlay {
        sourcePreference = "wheel";
      })
      (final: prev: {
        # Git sources need explicit build backends in the offline wheel build.
        mlx-lm = prev.mlx-lm.overrideAttrs (old: {
          nativeBuildInputs =
            (old.nativeBuildInputs or [ ])
            ++ final.resolveBuildSystem {
              setuptools = [ ];
              setuptools-scm = [ ];
            };
          env = (old.env or { }) // {
            SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MLX_LM = lockedVersion "mlx-lm";
          };
        });

        mlx-vlm = prev.mlx-vlm.overrideAttrs (old: {
          nativeBuildInputs =
            (old.nativeBuildInputs or [ ])
            ++ final.resolveBuildSystem {
              setuptools = [ ];
              wheel = [ ];
            };
        });

        mlx = useSourcePackage prev.mlx mlxPackage;
        mlx-metal = useSourcePackage prev.mlx-metal mlxMetalPackage;

        vllm-metal = prev.vllm-metal.overrideAttrs (
          old:
          if inkling then
            let
              buildEnvironment = final.mkVirtualEnv "vllm-metal-inkling-native-build" {
                cmake = [ ];
                mlx = [ ];
                mlx-metal = [ ];
                nanobind = [ ];
                setuptools = [ ];
                torch = [ ];
              };
            in
            {
              # Compile #1390's shader ABI and the launchers from the same source.
              __noChroot = true;
              patches = (old.patches or [ ]) ++ [ ./inkling/images-dspark.patch ];
              buildInputs = (old.buildInputs or [ ]) ++ [ apple-sdk_26 ];
              nativeBuildInputs =
                (old.nativeBuildInputs or [ ])
                ++ final.resolveBuildSystem {
                  setuptools = [ ];
                  wheel = [ ];
                };
              preBuild = (old.preBuild or "") + ''
                # The MLX CMake helper records its build-time xcrun path. Resolve
                # xcrun for this build while retaining the installed headers and dylib.
                mlx_root="$PWD/mlx-extension-sdk"
                mlx_backend=${mlxMetalPackage}/${python312.sitePackages}/mlx
                mkdir -p "$mlx_root" "$TMPDIR/inkling-tools"
                cp -r "$mlx_backend/share" "$mlx_root/"
                ln -s "$mlx_backend/include" "$mlx_backend/lib" "$mlx_root/"
                chmod -R u+w "$mlx_root/share"
                sed -E -i 's@[^[:space:]]*/mlx-xcrun-wrapper/xcrun@xcrun@g' \
                  "$mlx_root/share/cmake/MLX/extension.cmake"

                cat > "$TMPDIR/inkling-tools/xcrun" <<'SH'
                #!${runtimeShell}
                if [ "$1" = -sdk ] && [ "$2" = macosx ] && [ "$3" = metal ]; then
                  for tool in /private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/usr/bin/metal; do
                    if [ -x "$tool" ]; then
                      shift 3
                      exec "$tool" "$@"
                    fi
                  done
                fi
                exec /usr/bin/xcrun "$@"
                SH
                chmod +x "$TMPDIR/inkling-tools/xcrun"
                export PATH="$TMPDIR/inkling-tools:${buildEnvironment}/bin:$PATH:/usr/bin:/bin"
                export CMAKE_ARGS="-DMLX_ROOT=$mlx_root -DCMAKE_OSX_SYSROOT=${apple-sdk_26.sdkroot}"
                export CMAKE_BUILD_PARALLEL_LEVEL="$NIX_BUILD_CORES"
                ${buildEnvironment}/bin/python -m vllm_metal.metal.build
              '';
              postFixup = (old.postFixup or "") + ''
                ln -s ${mlxMetalPackage}/${python312.sitePackages}/mlx/lib/libmlx.dylib \
                  "$out/${python312.sitePackages}/vllm_metal/metal/libmlx.dylib"
              '';
            }
          else
            {
              nativeBuildInputs = (old.nativeBuildInputs or [ ]) ++ [
                cctools
                darwin.sigtool
              ];
              # Upstream #1227 (ecd0d98): strided state views can exceed MLX's
              # 32-bit gather offsets even when the view has few elements.
              postInstall = (old.postInstall or "") + ''
                patch -d "$out/${python312.sitePackages}" -p1 < ${./patches/state-gather-int32-offsets.patch}
              '';
              postFixup = (old.postFixup or "") + ''
                for extension in "$out/${python312.sitePackages}/vllm_metal/metal/"_paged_ops*.so; do
                  # The release wheel records its CI runner's install name and an
                  # unqualified MLX dependency. Bind it to our exact source build.
                  # A sibling symlink keeps load commands short enough for the
                  # wheel's Mach-O header, which has no room for store paths.
                  ln -s ${mlxMetalPackage}/${python312.sitePackages}/mlx/lib/libmlx.dylib \
                    "$(dirname "$extension")/libmlx.dylib"
                  install_name_tool -id "@rpath/$(basename "$extension")" \
                    -change @rpath/libmlx.dylib @loader_path/libmlx.dylib \
                    "$extension"
                  codesign -f -s - "$extension"
                done
              '';
            }
        );

        # vllm and mlx-vlm depend on the headless and GUI OpenCV wheels,
        # respectively. Keep the headless cv2 implementation and only retain
        # the GUI wheel's distribution metadata for dependency resolution.
        opencv-python = prev.opencv-python.overrideAttrs (old: {
          postInstall = (old.postInstall or "") + ''
            rm -r "$out/${python312.sitePackages}/cv2"
          '';
        });
      })
    ]
  );
in
assert lib.assertMsg
  (mlxPackage.version == lockedVersion "mlx" && mlxMetalPackage.version == lockedVersion "mlx-metal")
  "vllm-metal: update the MLX source and paired release wheels together; their native ABIs must match";
assert lib.assertMsg (
  lockedVersion "vllm-metal" == version && lib.removeSuffix "+cpu" (lockedVersion "vllm") == version
) "vllm-metal: the project and both locked vLLM package versions must match";
(pythonSet.mkVirtualEnv "${pname}-${version}" workspace.deps.default).overrideAttrs (
  final: old: {
    passthru =
      (old.passthru or { })
      // lib.optionalAttrs inkling {
        testEnvironment = pythonSet.mkVirtualEnv "${pname}-regressions" workspace.deps.groups;
      }
      // {
        tests = (old.passthru.tests or { }) // {
          imports = runCommand "${pname}-imports" { nativeBuildInputs = [ final.finalPackage ]; } ''
            mkdir "$out"
            export HOME="$TMPDIR/home"
            mkdir -p "$HOME"
            export HF_HUB_OFFLINE=1
            python -c 'import mlx.core, mlx_lm, ray, vllm, vllm_metal' > "$out/imports"
            vllm --help > "$out/vllm-help"
          '';
          metal =
            runCommand "${pname}-metal-smoke"
              {
                nativeBuildInputs = [ final.finalPackage ];
                requiredSystemFeatures = [ "metal" ];
                __noChroot = true;
              }
              ''
                export HOME="$TMPDIR/home"
                mkdir -p "$HOME"
                export HF_HUB_OFFLINE=1
                export VLLM_METAL_BUILD_FROM_SOURCE=0
                python ${./smoke.py} > "$out"
              '';
          server =
            runCommand "${pname}-serve-smoke"
              {
                nativeBuildInputs = [ final.finalPackage ];
                requiredSystemFeatures = [ "metal" ];
                __noChroot = true;
              }
              ''
                export HOME="$TMPDIR/home"
                mkdir -p "$HOME"
                export HF_HUB_OFFLINE=1
                export VLLM_METAL_BUILD_FROM_SOURCE=0
                python ${./serve-smoke.py} > "$out"
              '';
        };
      };

    meta = (old.meta or { }) // {
      description = "vLLM hardware plugin for Apple Silicon";
      homepage = "https://github.com/vllm-project/vllm-metal";
      changelog = "https://github.com/vllm-project/vllm-metal/releases/tag/v${version}";
      license = lib.licenses.asl20;
      maintainers = with lib.maintainers; [ georgewhewell ];
      mainProgram = "vllm";
      platforms = [ "aarch64-darwin" ];
      sourceProvenance = with lib.sourceTypes; [
        fromSource
        binaryNativeCode
      ];
    };
  }
)
