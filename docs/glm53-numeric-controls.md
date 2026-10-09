# Prospective GLM plain numeric controls

These two offline-prepared bundles diagnose the failed plain decode-to-prefill
control. They do not qualify NEXTN or its sampled distribution. The original
anchor selection remains frozen; neither control runs its known-failing law
phase, selects a replacement anchor, or draws a new sample family.

Both use exact runtime pin
`/nix/store/96558ww9zkpjw9igr00m6lhabva6xjj2-sglang-rocm-gfx1151-0.5.20`,
with launcher
`/nix/store/db3l1zh8pdaja9plnlxbrchxa9pzyxhj-glm53-serve`.
The base bundle is `quality-arm-v3`, SHA256
`be21445110acaeafa64241ac994606d053e37b19d663d7388a250f5cf5eadabc`.

| Frozen bundle under campaign `codex/` | Only experimental change | Bundle JSON SHA256 |
|---|---|---|
| `numeric-control-pm4-off-v2` | `GLM_PM4=1` → `0`; shadow threshold stays16 | `42caa9c243ee643472ec85ba9eb1b5976a06f918e9eda9de4bff5febf9bd289b` |
| `numeric-control-shadow-off-v2` | `SGLANG_GLM53_BF16_SHADOW_MIN_M=16` → `0`; PM4 stays1 | `e8b54c39dc212652731fdd910956eebd1b2e5227218dbd0b8b5970adac228b6f` |

The runtime uses the BF16 shadow only at the configured minimum matrix row
count. Threshold0 disables it. Changing PM4 and the shadow together would not
identify which affected a difference, so these are separate service arms.
Both retain adaptive0, indexer0, cadence1, chunk1024, total capacity196608,
context131072, maxrunning4, memory fraction.83, and normal overlap enabled
(`disable_overlap_schedule=false`, `enable_mixed_chunk=false`).

Both new guards have the same administrative corrections. Their arm's G points
to its private frozen guards directory, so ExecStart uses the private rank.
The rank pins the Nix bootstrap already prepended by the packaged launcher and
clears inherited PM4 variables before the pinned launcher selects its runtime.
The checker confirms private ExecStart/source hashes, PM4 runtime mappings,
and the allowlisted configuration. A second readback after all six phases
requires identical scheduler PIDs, birth ticks, environment checks and source
mappings on all four nodes; a worker restart invalidates the run even with
unchanged boot IDs. It records WAR flag presence, boolean
value, default and effective-on-HIP value inferred from the pinned source;
it does not inject a WAR setting. Historical WAR environment was not assessed,
so this records tracked settings, not an exhaustive environment match.

Frozen initial score IDs SHA256:
`571a88a61294d468f3f20024733fe90474e4a1814fe1470cbf501095c8fb1ea0`.
Frozen initial full-vocabulary IDs SHA256:
`3cd8203f31a2f688e2240ebc98abfb80de21fa70050666096c9aa78b3f5f9408`.
Original generated-score trace SHA256:
`4383ba7aa80b5ed4bc96bb9d5867cfdbf905d8c144b82e73b479386663a4c1ab`.
Original generated-full trace SHA256:
`fb1c7edefaf4f1a2202993165257d3986dad64657422905564cfdf537848e3ac`.
The two original traces are copied byte-for-byte into each bundle's `baseline/`.

The six fixed phases use the frozen standard-library helper:

1. Collect score fixtures with explicit unscored prefix warming:320 outputs,
   310 after the first prefill output; groups1,1,4,4.
2. Collect full fixtures:24 output vocabulary vectors; groups1,1,4.
3. Replay that arm's exact generated score IDs, serial geometry.
4. Replay that arm's exact generated full IDs, serial geometry, positions1,3,
   exactly12 full-vocabulary points.
5. Replay `baseline/scores.json`, serial geometry, into
   `plain/baseline-scores-replay.json`.
6. Replay `baseline/full.json`, serial geometry, positions1,3, budget12, into
   `plain/baseline-full-replay.json`.

Each phase has a300-second hard limit; the six phases share a1800-second
numeric-stage deadline. Startup has720seconds, removal360seconds, production
chat600seconds, and every idle wait30seconds. Child process groups are cleaned
on success, failure, timeout and TERM while the inherited exclusive lease stays
owned by the parent. Removal, exact chat42, four-counter strict idle and
unchanged boot IDs are all attempted inside that lease. A fresh output
directory is required; previous evidence is not overwritten.

Parent-only commands, with FD9 already holding campaign `cluster.lock`:

```sh
python3 -B /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/numeric-control-pm4-off-v2/src/lib/bench/glm53-numeric-control-arm.py run --bundle /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/numeric-control-pm4-off-v2 --out /mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-plain-pm4-off-control-v2 --lock-fd 9
python3 -B /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/numeric-control-shadow-off-v2/src/lib/bench/glm53-numeric-control-arm.py run --bundle /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/numeric-control-shadow-off-v2 --out /mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-plain-shadow-off-control-v2 --lock-fd 9
```

The root [outer parent](../lib/bench/glm53-numeric-control-parent.py) also
hash-checks these immutable bundles and the reviewed snapshot helpers. It owns
the exclusive lock, invokes the frozen driver in the same process, and then
attempts every node snapshot independently. Boot IDs and the complete benign
drop-in path/hash lists must match; every service must be active with99absent,
strict idle must pass, and the extra owned cleanup receipts must be zero.
Service PIDs may change during the authorized restart. Its commands are:

```sh
python3 -B lib/bench/glm53-numeric-control-parent.py --variant pm4-off
python3 -B lib/bench/glm53-numeric-control-parent.py --variant shadow-off
```

No live run was made by the preparing agent. The parent first confirms all
nodes are healthy, production is idle and its exclusive lease is held.

The own-trace control keeps the original calibration formula:
`max(.002, 2*control_max_abs_delta+1e-5)` must be at most`.02`, and
`max(.0005, 2*abs(control_mean_nll_delta)+1e-5)` must be at most`.005`.
If either score or full control exceeds either cap, the receipt is
`INCONCLUSIVE_CONTROL`, with a nonzero exit code after restoration. A pass is
`PASS_NUMERIC_CONTROL`; it does not assert a target sampling law. Full-vector
TV, cutoff and greedy diagnostics require separate review. The original-trace
comparisons use common generated prefixes across configurations and are
reported independently; their differences are not relabeled candidate quality.

The unrun v1 bundles remain immutable. Version2 adds only the final scheduler identity and tracked-configuration guard; the six numeric phases, input IDs and one-setting experimental differences stay unchanged.

Root executed PM4-off v2 on 2026-10-09. All six numerical phases completed
and the scheduler identity/configuration readbacks matched, but strix-4
rebooted during production restoration. The run ended `FAIL_RESTORATION` with
`restored=false`; its numerical results are unqualified diagnostics. The
[failed-arm receipt](../lib/bench/results/glm53-pm4-off-restoration-failure-2026-10-09.json)
preserves own-control INCONCLUSIVE results and the restoration evidence.
Independent later recovery cannot retroqualify this arm. A repeat needs a new
run directory and the full unchanged gates.

Root executed shadow-off v2 on 2026-10-10 Zurich time. Score and full-vector
collection completed, then the score replay's initial `/server_info` request
ended with `ConnectionResetError`. The arm closed `FAIL_RESTORATION` with
`restored=false`; the independent outer checks also failed final health and
strict idle. Its [failure receipt](../lib/bench/results/glm53-shadow-off-restoration-failure-2026-10-10.json)
verifies the completed archive inventory. No shadow-off numerical comparison is
qualified. [External reboot evidence](glm53-reboot-interference.md) correlates
explicit commands from another Claude session with all three fleet outages.
Later production recovery cannot validate either failed control.
