This directory versions the reviewed parent-v2 implementation and its CPU controls. `parent-arm.py` and `test-parent.py` are byte-identical to the corresponding files in the campaign's immutable `codex/native-parent-frozen-v3`; `guards.py` and `owned-process.py` retain the actual guard and ownership implementations extracted during preparation. The committed `results/manifest.json`, `package-source-proof.json`, `source-deltas.json`, and `cpu-receipt.json` bind those files to the exact reviewed bundle and CPU evidence.

The final parent-v2 implementation is frozen at `codex/native-parent-frozen-v3`. The earlier `native-parent-frozen-v2` remains unchanged and must not be used live: its original command-only native CPU mock lacked the stdout interface required by the private collector's new log reader. The replacement adapts that actual mock and makes reader errors propagate to the collector's cleanup checks. Neither bundle has performed cluster work.

This arm explicitly uses `GLM_PM4=0`: native HIP graphs with the full SDK registration preload. Its eventual traces can attribute kernels under that PM4-off control and measure profiler overhead; they cannot by themselves establish GPU utilization or critical-path attribution for a PM4-on winner. The matched 64-token C1/C4 payload and qualified kernels/indexer/adaptive policy help comparison, but the submission backend remains different.

The original nativev10 plan SHA is `fb7f51f3c05b098487b1aad86f68015308a4f45b812273480f3abf2150da543a`, and its original 12-source inventory SHA is `93d38f66e9aad7353f1249819e2b1d21b0a38dac6a3aeb079128b79aa689d032`. The private wrapper attests these inputs, freezes all 12 sources and the exact prompt bytes, and records two explicit local source deltas: owner stdout/stderr is hashed before persistence, and the native CPU mock checks that hashing. Remote installed sources are unchanged. Source deltas and their exact before/after hashes are committed in `results/source-deltas.json`; unified diffs remain at the campaign paths `codex/native-parent-v3-profile_native_capture.py.diff` and `codex/native-parent-v3-profile_native_cpu_check.py.diff`.

Manifest SHA: `0bc897d2b4fffa1779cfaf7e12d9026af1dc55a0b7364e5fbb70fb2b4d4f44b2`.
Frozen parent SHA: `d662478eed1225454125ab118248c5fcac0014a9388747e151e8558197b29ac4`.
Private 12-source inventory SHA: `e2a8cfa5db802155a6aade64a668d4ab172e9d8c79ca37f6579f98765e9c9b65`.

The private bundle contains its own arm/rank/bootstrap, stdlib readiness/idle/snapshot guards, and numeric ownership functions. Runtime `96558…` and serve `db3…` come from the v10 plan. Install copies precisely its runtime/serve/SDK closures to all four hosts before the private installer runs; the entire stage is bounded 180s. Startup remains 720s, collection 300s, removal 360s, and restoration readiness 600s. Adaptive 1 and indexer 1 remain explicit. No optional cache helper is declared or executed.

The caller must retain an inherited exclusive `cluster.lock` descriptor throughout the wrapper. A caller flag alone is insufficient. The wrapper rejects unheld, shared, and foreign leases before candidate mutation. Every local child blocks behind a pipe gate until its numeric owner receipt is fsynced. Linux WNOWAIT retains the group leader until owned descendants—including adopted escaped-session forks—have been signaled, killed if needed, and reaped. Unknown child output becomes line hashes. Remote profiler cleanup retains only numeric process identity and command hashes.

After partial install, startup, or collection failure, remote cleanup and removal are attempted before independent exact42 readiness, four-node active-service/boot/dropin snapshots, and all four authoritative idle keys. Failure in removal or any one final snapshot does not skip the remaining checks. Experimental 99 dropins must be absent, benign dropin hashes must match, and all four boot IDs must match. Parent-result remains failing when the candidate or any restoration check fails.

Package proof records the actual runtime deriver and byte-identical 0039/0060 patches at Git `6071…`, plus actual installed-source hashes from both packaged CPU receipts. It deliberately makes no claim that a Git label by itself proves the entire build. Model numerical equivalence, actual native graph traces, and PM4 retention remain UNASSESSED by this CPU handoff.

Parent CPU suite: 15 tests PASS, including real inherited/foreign flock controls, successful fork survivor cleanup, gated redaction, timeout/nonzero cleanup, exact plan-driven copies, and independent restoration after partial failures. The full existing native CPU suite also passes with no thread exceptions on the private source. Its SDK help/configuration, target-UID SQLite/JSON writer, actual setproctitle, mocked streaming usage/load, and strict synthetic graph controls remain CPU-only evidence.

For root review/CPU checks only:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/native-parent-frozen-v3/src/test-parent.py
PYTHONDONTWRITEBYTECODE=1 python3 /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/native-parent-frozen-v3/native/src/profile_native_cpu_check.py
```

The repository CPU entry point is `python3 lib/bench/glm53-native-profile-parent/test-parent.py`. It exercises the committed parent against its pinned campaign inputs, including the original nativev10 bundle, reviewed corrected-cache-v4 source bundle, local runtime `96558…`, packaged 0039/0060 CPU receipts, Git `6071…` source. These dependencies are intentional campaign pins. The separate native suite also needs the pinned local SDK help/configuration tools. It performs no cluster SSH/API/GPU/service actions. The owned-process fork/flock cases are real local CPU controls; streaming and native graph records remain mock/source controls.

`parent-arm.py prepare --out NEW_DIRECTORY` performs only local source/derivation checks and freezes a new bundle. It rejects altered reference plan, source inventory, environment, installed-package source, or derivation patch bytes. Existing bundles are never overwritten. The separate `run` action performs the authorized service arm and requires an actual inherited exclusive lease. Do not use the committed script to edit the immutable reviewed bundle.

When root explicitly owns the cluster arm and has acquired the inherited lease, invoke the frozen parent directly without a nested flock:

```sh
/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/native-parent-frozen-v3/src/parent-arm.py run --campaign-lock-held --bundle /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/native-parent-frozen-v3 --label codex-native-graph-control-adaptive-v10
```

This creates a private copy under the run, rebinds every executed helper/input/output path to that copy, attests the rewritten execution-plan SHA, and preserves the original input plan/inventory SHA. No mutable `G/codex` helper is executed during the arm.
