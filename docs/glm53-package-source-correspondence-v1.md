# Complete GLM package source correspondence

[The local receipt](../lib/bench/results/glm53-package-source-correspondence-v1.json) compares the complete installed SGLang inventory from `zm7d3v2...` with `5m3ik9zg...`. Of 4,633 candidate source/data files, exactly one module was added and eight Python files changed, with no deletions. Applying the reviewed 0063 patch to the baseline with `--fuzz=0` reproduces every changed byte. All other source/data files, including 2,088 files under kernel/model/layer/sampling/speculative directories and the MSCCL++ HIP source, are unchanged. The receipt records the complete manifest digests and every changed file's individual hashes.

Generated artifacts are accounted for separately. All 7,445 cached Python code objects match after normalizing only `co_filename` runtime paths; one bytecode header has a different build timestamp. Every edited candidate source has a checked cache that mismatches its source hash, so normal CPython validation rejects that cache. Baseline cache status is recorded independently.

The rebuilt MSCCL++ ELF is **not byte-identical**. Host and gfx1151 `.text` and `.rodata` bytes are identical. Generated HIP CUID labels differ, with corresponding symbol ordering, hash-table and relocation metadata changes. The auditor checks normalized symbol identities, relocation destinations, both hash-table formats, bundle boundaries, unchanged instruction/data sections and absence of unexplained bytes. This establishes artifact correspondence without GPU execution qualification.

All twelve runtime entrypoint files and the single launcher entrypoint match after substituting only the runtime store path. Launcher configuration, node-script pin, PM4 bootstrap and other dependency paths remain identical; their source hashes are recorded. [Eleven CPU check groups](../lib/bench/results/glm53-package-source-correspondence-negatives-v1.json) include deliberately changed host/device instructions, padding, relocation identities, corrupt symbol hashes, unexpected wrapper options/files and optimized-Python refusal.

Reproduce with a fresh output path; the auditor refuses to overwrite receipts:

```sh
ROCP_TOOL_LIBRARIES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' \
OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  /nix/store/5m3ik9zgcdfks27k2zzpjbs7nx7pdrcb-sglang-rocm-gfx1151-0.5.20/bin/sglang-python \
  lib/bench/glm53-package-source-correspondence.py \
  --baseline-runtime /nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20 \
  --candidate-runtime /nix/store/5m3ik9zgcdfks27k2zzpjbs7nx7pdrcb-sglang-rocm-gfx1151-0.5.20 \
  --baseline-serve /nix/store/fz2x8xncsh9gd9mfsld4j8mfil5p8ff1-glm53-serve \
  --candidate-serve /nix/store/i03zhxwxvbdd45g3hmvpdmy61q1wkh2s-glm53-serve \
  --patch pkgs/sglang/glm53/patches/0063-glm53-prefill-geometry-trace.patch \
  --out /tmp/glm53-package-source-correspondence-fresh.json
```

No fleet, network, GPU, model or service action occurred. Source correspondence does not establish numerical repeatability, trace completeness, sampler equivalence under execution or a sampled-law PASS. The new runtime remains undeployed.
