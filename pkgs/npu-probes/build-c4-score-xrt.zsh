#!/usr/bin/env zsh
set -euo pipefail

repo_root=${0:A:h:h:h}
build_dir=${1:-$repo_root/.npu-probe-build}

if [[ $build_dir == /tmp || $build_dir == /tmp/* ]]; then
  print -u2 'never write probe artifacts under /tmp'
  exit 2
fi

mkdir -p "$build_dir"
xrt_root=$(nix build --no-link --print-out-paths "$repo_root#xrt-amdxdna")
gcc_root=$(nix eval --raw nixpkgs#gcc.outPath)
uuid_dev=$(nix build --no-link --print-out-paths 'nixpkgs#util-linux^dev')
uuid_lib=$(nix build --no-link --print-out-paths 'nixpkgs#util-linux^lib')

"$gcc_root/bin/g++" \
  -std=c++20 -O2 -Wall -Wextra -Werror -Wno-error=ignored-qualifiers \
  -I"$xrt_root/include" -I"$uuid_dev/include" \
  "$repo_root/pkgs/npu-probes/c4_score_xrt.cpp" \
  -L"$xrt_root/lib" -L"$uuid_lib/lib" \
  -Wl,-rpath,"$xrt_root/lib" -Wl,-rpath,"$uuid_lib/lib" \
  -lxrt_coreutil -luuid -ldl \
  -o "$build_dir/c4_score_xrt"

print "$build_dir/c4_score_xrt"
