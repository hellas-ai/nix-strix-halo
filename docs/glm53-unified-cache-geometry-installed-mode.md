The versioned 0064 CPU test, `test-unified-cache-geometry-lifecycle-v2.py`, has an explicit `--installed` mode for a later Nix package gate. Its `--source` is the installed candidate source tree. The test executes the candidate method bodies from that tree and reverses the patch only in a temporary copy to recover the old missing-donor counterexample. It never patches the installed input.

Both modes enforce the exact baseline and candidate UnifiedRadixCache hashes (`92744ae4876479c3bf7838cb6c55888d2416629f9ea1b3b37a8d0c5288a3214b` and `4f2ea48f6db04b835b3e0994f5f7aebd05d49841cca744a74798d7ea2876fe76`). The trace, sampler and forced-reference hashes must remain unchanged. Patch application uses zero fuzz and refuses offsets in either direction. Every copied fixture source other than UnifiedRadixCache must remain byte-identical. Negative checks reject the baseline as an installed candidate and the candidate as a pre-patch baseline.

Receipt version 2 records `source_mode`, `input_source`, both source inventories and the direct installed-source binding. The original test file, lifecycle receipt v2 and source review v1 remain byte-identical historical proof of commit `dde1a65e`; their bytes have not changed. The new [baseline-mode receipt](../lib/bench/results/glm53-unified-cache-geometry-lifecycle-cpu-v3.json) repeats those fixtures, and the [installed-mode receipt](../lib/bench/results/glm53-unified-cache-geometry-installed-mode-cpu-v1.json) checks a temporary candidate built by applying the immutable patch to the pinned 5m3 source. That temporary fixture is not a rebuilt Nix package. Both retain `PASS_CPU_SOURCE_ENTRYPOINTS_NATIVE_UNTESTED`, GPU initialization false and no model qualification.

The new test also passes from a standalone temporary file with an explicit patch path and produces no bytecode cache. Replaying the unchanged historical source auditor reproduces its saved receipt byte-for-byte (`e11e907b8b605f1138232a7e8b2e0f7b1bb7806cf16e8b607f945af6f8edbbed`). The versioned test source SHA is `1a747d7360762b940086c88050b63bd66d45d315afa646b2854460328b0cd148`.

Proposed wiring in `pkgs/sglang/glm53/default.nix` is to append 0064 immediately after 0063 in `runtimePatches`, preserve every existing gate, and add this after the geometry CPU check:

```nix
ROCP_TOOL_LIBRARIES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" \
  OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  "$out/bin/sglang-python" ${./tests/test-unified-cache-geometry-lifecycle-v2.py} \
  --source "$out/${sitePackages}/sglang" \
  --patch ${./patches/0064-glm53-unified-cache-geometry-lifecycle.patch} \
  --installed
```

The explicit immutable patch argument is required when Nix copies the test to a standalone store path. This commit does not change Nix wiring or build a runtime. Root review, a local package build, an installed-output CPU receipt and complete incremental source/binary correspondence against 5m3 remain prerequisites to any new frozen arm. The historical 0063 correspondence auditor and receipts remain unchanged. No saved failed collection, numerical threshold, runtime flag, launcher or model source is modified by this test-mode change.
