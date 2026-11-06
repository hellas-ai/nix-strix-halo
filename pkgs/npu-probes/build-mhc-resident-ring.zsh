#!/usr/bin/env zsh
set -euo pipefail

repo_root=${0:A:h:h:h}
build_dir=${1:-$repo_root/.npu-probe-build/mhc-resident-ring}
if [[ $build_dir == /tmp || $build_dir == /tmp/* ]]; then
  print -u2 'never write probe artifacts under /tmp'
  exit 2
fi
mkdir -p "$build_dir"

toolchain=$(nix build --no-link --print-out-paths "$repo_root#npu-toolchain")
xrt_root=$(nix build --no-link --print-out-paths "$repo_root#xrt-amdxdna")
gcc_root=$(nix eval --raw nixpkgs#gcc.outPath)
uuid_dev=$(nix build --no-link --print-out-paths 'nixpkgs#util-linux^dev')
uuid_lib=$(nix build --no-link --print-out-paths 'nixpkgs#util-linux^lib')

"$toolchain/bin/python3" \
  "$repo_root/pkgs/npu-probes/mhc_resident_ring.py" \
  --emit-dir "$build_dir"

"$gcc_root/bin/g++" \
  -std=c++20 -O3 -Wall -Wextra -Werror -Wno-error=ignored-qualifiers \
  -I"$xrt_root/include" -I"$uuid_dev/include" \
  "$repo_root/pkgs/npu-probes/mhc_resident_ring_xrt.cpp" \
  -L"$xrt_root/lib" -L"$uuid_lib/lib" \
  -Wl,-rpath,"$xrt_root/lib" -Wl,-rpath,"$uuid_lib/lib" \
  -lxrt_coreutil -luuid -pthread \
  -o "$build_dir/mhc_resident_ring_xrt"

print "$build_dir"
