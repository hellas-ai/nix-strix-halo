# GLM prefill geometry package: local CPU qualification

The default-off 0063 trace is packaged with an installed-source CPU gate. The local build passed all existing package checks, the 13 geometry groups and the launcher wheel check. The new receipt is [glm53-prefill-geometry-package-v1.json](../lib/bench/results/glm53-prefill-geometry-package-v1.json); the earlier source-only receipt stays unchanged.

Runtime: `/nix/store/5m3ik9zgcdfks27k2zzpjbs7nx7pdrcb-sglang-rocm-gfx1151-0.5.20`. Launcher: `/nix/store/i03zhxwxvbdd45g3hmvpdmy61q1wkh2s-glm53-serve`.

The package was built at source commit `5d9511f1` on reviewed root baseline `58fc3647`, with remote builders and substitution disabled:

```sh
nix build .#sglang-glm53-rocm .#glm53-serve --no-link --print-out-paths \
  --offline --builders '' --option substitute false -L
```

The test accepts `--checker` explicitly so Nix can supply an immutable store file. Repository execution retains automatic checker discovery. GPU initialization and device selection are forbidden during the test, and it verifies the guards before executing actual source methods. An existing adaptive cache fixture also loads the actual disabled trace module into its extracted-method namespace.

The complete 15-file installed-source inventory matches the reviewed source proof. Sampler, sampling metadata and forced-reference source bytes remain unchanged. Independent replay against the earlier runtime uses the exact installed gate inputs:

```sh
ROCP_TOOL_LIBRARIES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' \
OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  /nix/store/5m3ik9zgcdfks27k2zzpjbs7nx7pdrcb-sglang-rocm-gfx1151-0.5.20/bin/sglang-python \
  /nix/store/s05xjkgs576lc3w39kw8js34801lrfvw-test-prefill-geometry-trace.py \
  --source /nix/store/5m3ik9zgcdfks27k2zzpjbs7nx7pdrcb-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang \
  --baseline-source /nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang \
  --checker /nix/store/p1b3a8yxixkvpf0fxj0lq4bxii09x3j5-glm53-prefill-geometry-trace-check.py
```

This is package and CPU source qualification. No deployment, fleet calls, model requests, state-content attestation, numerical control or sampled-law qualification occurred. All-rank runtime tracing and the restoring serial control remain pending root review and execution.

Root independently executed the exact installed thirteen-group CPU gate, then reproduced the [complete source/artifact correspondence](glm53-package-source-correspondence-v1.md) receipt byte-for-byte and passed all eleven artifact mutation groups. The [root package review](../lib/bench/results/glm53-prefill-geometry-package-root-review-v1.json) binds those results and the unchanged checker. The [installed CPU receipt](../lib/bench/results/glm53-prefill-geometry-package-root-cpu-v1.json) retains its historical pending inventory label; the later review records completion. The new package remains undeployed, and no live quality or sampling-law result follows from this review.
