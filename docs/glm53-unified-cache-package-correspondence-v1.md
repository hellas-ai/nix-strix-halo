The new incremental auditor binds a prospective 0064 package to the exact 5m3 package. It leaves the historical 0063 auditor and receipt unchanged. Their source and receipt hashes are pinned, and the baseline's complete 12,083-file inventory must reproduce the historical candidate manifest (`e1543115c08c1f8ece76331aaeff9d5597989d59712e20f0b7663ac4a107bca5` is the receipt SHA).

The only permitted source/data delta is `srt/mem_cache/unified_radix_cache.py`: no addition or deletion, equal file type/mode, exact baseline/candidate hashes, and a zero-fuzz, zero-offset replay of 0064 reproducing the candidate bytes. All 2,088 numerical source files and the trace, sampler and forced-reference pins remain unchanged. All 7,445 bytecode artifacts are compared after only recursive `co_filename` build-root normalization; changed code constants or literal paths are refused. Every cache must remain checked with unchanged validation flags; unedited sources must retain the same source-match validity. This rejects an unchecked stale-cache change even when its marshaled code is identical. The edited candidate's checked cache must be invalidated. The auditor never imports or executes the installed package.

All five shared libraries are checked. The four Rust host libraries require full byte identity. MSAR may be fully byte-identical or differ only under the pinned historical verifier's generated HIP identifier/linker-metadata proof, with host and gfx1151 instructions/read-only data equal, valid symbol hashes, equal canonical relocation identity and no unexplained bytes. The receipt reports byte identity per library instead of extending the code/data proof to whole-ELF identity. Twelve runtime wrappers and the serve entrypoint may change only the embedded runtime path. Both Python interpreters, the Bash interpreter, the immutable PM4 bootstrap/node script and both PM4 runtime libraries are pinned and must match.

The source profile binds the versioned installed CPU test SHA `1a747d7360762b940086c88050b63bd66d45d315afa646b2854460328b0cd148`, integrated by root as `8b6352bcbc3a7ee516596a38d1392dbcbc8cdcc2`; wiring is root commit `7a795c0e0043b22e5e4be99388010b85a673f7a8`. This source-profile commit does not build or run a new package. Its [CPU policy receipt](../lib/bench/results/glm53-unified-cache-package-correspondence-cpu-v2.json) covers 19 groups using local source and sealed ELF files, with package/GPU/network imports forbidden and child commands limited to GNU patch and an optimized-mode refusal probe. It also reads the actual new MSAR/interpreter/PM4 artifacts as partial fixtures, with exact host/gfx1151 code/data and dependency correspondence. This is not the complete candidate package audit.

After root supplies immutable build outputs, the read-only invocation uses the existing interpreter directly, without a new-package entrypoint:

```sh
PYTHONDONTWRITEBYTECODE=1 \
  /nix/store/wj1f56qky4pmjc7l0r6b6l7whnnw7hp6-python3-3.13.15/bin/python3.13 -B \
  lib/bench/glm53-unified-cache-package-correspondence-v1.py \
  --candidate-runtime /nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20 \
  --candidate-serve /nix/store/h3a3jwwr71z9ii7m2lwyy55mj7cd59b6-glm53-serve \
  --out /fresh/path/glm53-unified-cache-package-correspondence-v1.json
```

An existing output is refused. For standalone source copies, explicitly pass `--historical-auditor`, `--historical-receipt`, `--patch` and `--installed-cpu-test`; each is hash-pinned. A successful artifact result is `PASS_COMPLETE_INCREMENTAL_SOURCE_CORRESPONDENCE`, not a numerical, trace-completeness or sampled-law PASS. The installed CPU build gate and any later live control/restoration require their own receipts. Old frozen bundles, failed collections and numerical thresholds are unchanged.
