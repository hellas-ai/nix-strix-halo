{
  lib,
  stdenvNoCC,
  stdenv,
  binutils,
  fetchurl,
  patchelf,
  libdrm,
  numactl,
  rdma-core,
  target,
  version,
  url ? "https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-${target}-${version}.tar.gz",
  hash,
  # Further per-family SDK tarballs (fetchurl results) whose files absent from
  # the primary tarball are merged in. TheRock 10.x keeps device code in
  # per-arch .kpack files and rocblas/miopen data files with arch-specific
  # names, so this adds those archs without touching the primary's files.
  extraDeviceSrcs ? [ ],
  # Replacement HIP runtime (a CLR build, e.g. clr-kpack-per-device) whose
  # libamdhip64.so.7 is installed in place of the stock one.
  hipRuntime ? null,
}:

let
  extractInPlace = hipRuntime == null && extraDeviceSrcs != [ ];
  # AMD clang 24 (TheRock >= 10.2) defaults to -frtlib-add-rpath for HIP links and
  # bakes $out/lib, lib/llvm/lib and the clang resource dir into every .so's RUNPATH.
  # Earlier SDKs did not; consumers link libamdhip64.so.7 by soname only so the
  # process keeps torch's single HIP runtime. Restore that default (callers can
  # still pass -frtlib-add-rpath after it).
  rtlibRpathFlag = lib.optionalString (lib.versionAtLeast version "10.2") "-fno-rtlib-add-rpath";
in
stdenvNoCC.mkDerivation (
{
  pname = "therock-rocm-sdk-${target}";
  inherit version;

  src = fetchurl {
    inherit url hash;
  };

  nativeBuildInputs = [
    binutils
    patchelf
  ];

  propagatedBuildInputs = [
    libdrm
    numactl
    rdma-core
  ];

  dontConfigure = true;
  dontBuild = true;
  dontPatchELF = true;
  dontStrip = true;
  # TheRock binary SDK ships both lib and lib64 content. Nix's generic
  # move-lib64 hook cannot merge this split layout and leaves lib64 non-empty.
  dontMoveLib64 = true;

  # A composed SDK (several device tarballs, stock CLR) extracts straight into
  # $out: unpack-then-copy needs twice the ~11 GiB tree on the build host.
  unpackPhase =
    if extractInPlace then
      ''
        runHook preUnpack
        runHook postUnpack
      ''
    else
      ''
        runHook preUnpack
        tar -xzf "$src"
        runHook postUnpack
      '';

  installPhase = ''
        runHook preInstall

        mkdir -p "$out"
        shopt -s dotglob nullglob

        ${if extractInPlace then ''
          extract_flat() {
            local tarball="$1"; shift
            local first
            first="$( (tar -tzf "$tarball" 2>/dev/null || true) | head -n 1)"
            case "$first" in
              ./bin/*|./lib/*|./include/*|./share/*|./|bin/*|lib/*) tar -xzf "$tarball" -C "$out" "$@" ;;
              *) echo "unexpected TheRock tarball layout: $first" >&2; exit 1 ;;
            esac
          }
          extract_flat "$src"
          ${lib.concatMapStringsSep "\n" (extra: ''
            # Only files the primary tarball lacks (per-arch kpacks, arch-named data).
            extract_flat ${extra} --skip-old-files
          '') extraDeviceSrcs}
        '' else ''
        if [ -d install ]; then
          cp -R install/* "$out/"
        else
          entries=(*/)
          if [ "''${#entries[@]}" -eq 1 ] && [ -d "''${entries[0]}install" ]; then
            cp -R "''${entries[0]}install/"* "$out/"
          else
            cp -R ./* "$out/"
          fi
        fi

        ${lib.optionalString (extraDeviceSrcs != [ ]) (
          lib.concatMapStringsSep "\n" (extra: ''
            extra_dir="$(mktemp -d)"
            tar -xzf ${extra} -C "$extra_dir"
            if [ -d "$extra_dir/install" ]; then extra_dir="$extra_dir/install"; fi
            chmod -R u+w "$extra_dir"
            cp -a --no-clobber --reflink=auto "$extra_dir"/. "$out"/
            rm -rf "$extra_dir"
          '') extraDeviceSrcs
          + "\n"
        )}''}chmod -R u+w "$out"
        find "$out" -type f -name "*.so*" -exec chmod 755 {} \; 2>/dev/null || true
        find "$out/bin" "$out/llvm/bin" -type f -exec chmod 755 {} \; 2>/dev/null || true

        # TheRock binary SDKs are built as relocatable Linux tarballs, not Nix
        # derivations. Make the shipped ELF binaries/libraries usable in pure Nix
        # build sandboxes so CMake probes such as FindHIP can execute hipconfig.
        gcc_runtime=${lib.escapeShellArg "${stdenv.cc.cc.lib}/lib"}
        libdrm_runtime=${lib.escapeShellArg "${lib.getLib libdrm}/lib"}
        numa_runtime=${lib.escapeShellArg "${lib.getLib numactl}/lib"}
        rdma_runtime=${lib.escapeShellArg "${lib.getLib rdma-core}/lib"}
        dynamic_linker=${lib.escapeShellArg stdenv.cc.bintools.dynamicLinker}
        runtime_paths=(
          "$gcc_runtime"
          "$libdrm_runtime"
          "$numa_runtime"
          "$rdma_runtime"
        )

        patch_elf() {
          local elf="$1"

          # Some TheRock libraries put their program-header table in a late
          # split-load segment. patchelf 0.15 moves that table to the start of
          # the file and produces an invalid PT_PHDR virtual address. Their
          # upstream $ORIGIN runpaths are already self-contained, so preserve
          # those unusual files byte-for-byte.
          if ! program_headers_offset=$(
            readelf --file-header "$elf" 2>/dev/null \
              | sed -n 's/^[[:space:]]*Start of program headers:[[:space:]]*\([0-9][0-9]*\).*/\1/p'
          ); then
            program_headers_offset=
          fi
          if [ -n "$program_headers_offset" ] && [ "$program_headers_offset" -gt 4096 ]; then
            return
          fi

          if old_rpath=$(patchelf --print-rpath "$elf" 2>/dev/null); then
            new_rpath="$old_rpath"
            for runtime_path in "''${runtime_paths[@]}"; do
              case ":$new_rpath:" in
                *":$runtime_path:"*) ;;
                *) new_rpath="''${new_rpath:+$new_rpath:}$runtime_path" ;;
              esac
            done
            patchelf --set-rpath "$new_rpath" "$elf" 2>/dev/null || true
          fi

          if patchelf --print-interpreter "$elf" >/dev/null 2>&1; then
            patchelf --set-interpreter "$dynamic_linker" "$elf" 2>/dev/null || true
          fi
        }

        for dir in "$out/bin" "$out/llvm/bin" "$out/lib/llvm/bin"; do
          [ -d "$dir" ] || continue
          for tool in \
            hipcc hipconfig hipcc_cmake_linker_helper \
            rocminfo rocm_agent_enumerator rocm-smi amd-smi \
            amdclang amdclang++ clang clang++ clang-offload-bundler \
            lld ld.lld llvm-config llvm-ar llvm-ranlib llvm-link llvm-objcopy \
            rccl-UnitTests rcclras rocshmem_info rocshmem_functional_tests; do
            [ -f "$dir/$tool" ] || continue
            patch_elf "$dir/$tool"
          done
        done

        # TheRock 10.2's clang drives HIP compiles through the new offload driver,
        # which spawns llvm-offload-binary / clang-linker-wrapper (and friends)
        # from the same directory; leaving them on the FHS loader fails with
        # "posix_spawn failed: No such file or directory".
        for dir in "$out/lib/llvm/bin"; do
          [ -d "$dir" ] || continue
          while IFS= read -r -d "" elf; do
            if [ "$(head -c 4 "$elf" | od -An -c | tr -d ' ')" = '177ELF' ] \
              && [ "$(patchelf --print-interpreter "$elf" 2>/dev/null)" = /lib64/ld-linux-x86-64.so.2 ]; then
              patch_elf "$elf"
            fi
          done < <(find "$dir" -maxdepth 1 -type f -print0)
        done

        for dir in \
          "$out/lib" \
          "$out/lib/rocm_sysdeps/lib" \
          "$out/lib/host-math/lib" \
          "$out/llvm/lib" \
          "$out/lib/llvm/lib" \
          "$out/share/amd_smi/amdsmi"; do
          [ -d "$dir" ] || continue
          while IFS= read -r -d "" elf; do
            patch_elf "$elf"
          done < <(find "$dir" -maxdepth 1 -type f \( -name "*.so" -o -name "*.so.*" \) -print0)
        done

        # GCC's Nix wrapper enables the x86 TLS dialect globally.  Clang's HIP
        # driver forwards that option to amdgcn too, where it is invalid.
        cc_cflags_before="$(sed -E 's/(^|[[:space:]])-mtls-dialect=[^[:space:]]+//g' ${stdenv.cc}/nix-support/cc-cflags-before)"
        cc_cflags="$(cat ${stdenv.cc}/nix-support/cc-cflags)"
        libc_cflags="$(cat ${stdenv.cc}/nix-support/libc-cflags)"
        libc_crt1_cflags="$(cat ${stdenv.cc}/nix-support/libc-crt1-cflags)"
        libc_ldflags="$(cat ${stdenv.cc}/nix-support/libc-ldflags)"
        cc_ldflags="$(cat ${stdenv.cc}/nix-support/cc-ldflags)"
        libc="$(cat ${stdenv.cc}/nix-support/orig-libc)"
        dynamic_linker="$(cat ${stdenv.cc}/nix-support/dynamic-linker)"

        cat > "$out/bin/therock-hip-clang++" <<EOF
        #!/bin/sh
        exec "$out/lib/llvm/bin/clang++" \\
          --gcc-toolchain=${stdenv.cc.cc} \\
          --rocm-path="$out" \\
          $cc_cflags_before \\
          $cc_cflags \\
          $libc_cflags \\
          $libc_crt1_cflags \\
          ${rtlibRpathFlag} \\
          "\$@" \\
          -L$libc/lib \\
          -Wl,--dynamic-linker=$dynamic_linker \\
          -Wl,-rpath,${stdenv.cc.cc.lib}/lib \\
          -Wl,-rpath,$libc/lib \\
          $libc_ldflags \\
          $cc_ldflags
    EOF
        sed -i 's/^    //' "$out/bin/therock-hip-clang++"
        chmod 755 "$out/bin/therock-hip-clang++"

        # TheRock's CMake HIP helper normally re-enters hipcc, which then invokes
        # the raw bundled clang++ during link steps. That loses Nix's libc/libstdc++
        # search paths and fails to link extension modules in pure builds. Keep the
        # CMake contract (first argv is HIP_CLANG_PATH), but route the actual link
        # through the Nix-aware compiler wrapper above.
        cat > "$out/bin/hipcc_cmake_linker_helper" <<EOF
        #!/bin/sh
        [ "\$#" -gt 0 ] && shift
        exec "$out/bin/therock-hip-clang++" "\$@"
    EOF
        sed -i 's/^    //' "$out/bin/hipcc_cmake_linker_helper"
        chmod 755 "$out/bin/hipcc_cmake_linker_helper"

        runHook postInstall
  '';

  passthru = {
    inherit target;
  };

  meta = {
    description = "TheRock ROCm SDK binary tarball for ${target}";
    homepage = "https://github.com/ROCm/TheRock";
    license = lib.licenses.mit;
    maintainers = with lib.maintainers; [ georgewhewell ];
    platforms = [ "x86_64-linux" ];
  };
}
// lib.optionalAttrs (hipRuntime == null && extraDeviceSrcs != [ ]) {
  # The stdenv env dump lands in $out via `cp -R ./*` and would keep the
  # extra device tarballs in the closure.
  postInstall = ''
    rm -f "$out/env-vars"
  '';
}
// lib.optionalAttrs (hipRuntime != null) {
  postInstall = ''
    # The stdenv env dump lands in $out via `cp -R ./*` and would keep the
    # build-only inputs (HIP runtime build, extra tarballs) in the closure.
    rm -f "$out/env-vars"
    hip_real="$(readlink -f "$out/lib/libamdhip64.so.7")"
    rm -f "$hip_real"
    cp "$(readlink -f ${hipRuntime}/lib/libamdhip64.so.7)" "$hip_real"
    chmod 755 "$hip_real"
    strip --strip-debug "$hip_real"
    patchelf --set-rpath "\$ORIGIN/rocm_sysdeps/lib:\$ORIGIN/llvm/lib:\$ORIGIN:$(IFS=:; echo "''${runtime_paths[*]}")" "$hip_real"
  '';
})
