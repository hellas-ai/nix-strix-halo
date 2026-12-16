# rocprofv3 (launch mode) for the TheRock SDK that the worker's torch already runs on.
#
# The SDK ships rocprofv3 as a `#!/usr/bin/env python3` script that LD_PRELOADs
# lib/rocprofiler-sdk/librocprofiler-sdk-tool.so into the launched command. The SDK
# fixup only adds the Nix runtime paths to the top-level lib/*.so, so that tool's
# RUNPATH cannot resolve libstdc++, and the first program in the chain (the bash
# makeWrapper of sglang-python) dies with "libstdc++.so.6: cannot open shared object
# file" before Python starts.
#
# This wrapper pins the interpreter and appends gcc's lib dir to the search path that
# rocprofv3 hands to the profiled process (the worker wrapper already puts the same
# directory on LD_LIBRARY_PATH, so the worker's own resolution is unchanged). It runs
# the SDK's own script, so ROCM_DIR, the tool and librocprofiler-sdk all resolve to
# that one SDK tree: a second tree would make rocprofiler-register load two SDK copies.
# Rebuilding the SDK with patched subdirectory RUNPATHs would change the SDK store path
# and with it every consumer (wheels, worker, kernel bundles).
{
  lib,
  runCommandLocal,
  makeWrapper,
  python3,
  stdenv,
  rocmSdk,
}:
runCommandLocal
  "therock-rocprofv3-${lib.removePrefix "therock-rocm-sdk-" rocmSdk.pname}-${rocmSdk.version}"
  {
    nativeBuildInputs = [ makeWrapper ];
    passthru = { inherit rocmSdk; };
    meta.mainProgram = "rocprofv3";
  }
  ''
    for tool in rocprofv3 rocprofv3-avail; do
      test -f ${rocmSdk}/bin/$tool
      makeWrapper ${python3.interpreter} $out/bin/$tool \
        --add-flags ${rocmSdk}/bin/$tool \
        --suffix LD_LIBRARY_PATH : ${lib.getLib stdenv.cc.cc}/lib
    done
  ''
