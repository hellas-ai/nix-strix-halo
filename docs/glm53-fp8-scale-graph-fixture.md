# FP8 scale-gather captured-event control

The separate v1 fixture completed successfully on GPU, with all 47 declared numerical comparisons passing and 32 captured graphs validated. Its 17 sealed source/receipt files and manifest remain unchanged at `/mnt/Home/src/nixos-config/artifacts/glm53-campaign/prefill/codex/fp8-scale-graph-fixture-v1`. The manifest SHA256 is `f591d8e106b7140fd80303577a67ed4f157b56500d267412e98d4c0902c4f628`. [The preparation receipt](../lib/bench/results/glm53-fp8-scale-graph-fixture-v1-preparation.json) preserves the original 35 CPU checks; [the completed archive](../lib/bench/results/glm53-fp8-scale-graph-v1-gpu.json) binds all 131 saved files, the independent audit and the root verification.

The [native v5 run](glm53-fp8-scale-native-fixture.md) found routing-dependent eager-launch intervals. Those intervals can contain host enqueue gaps. This control captures explicit `external=True` start and end events around the component launches. The completed run passed the source-supported runtime checks. Before replay, the fixture queries the actual HIP graph and requires two EventRecord nodes with the retained event handles, zero/one/four kernel nodes, and exactly the linear start→kernels→end dependencies. Missing or extra nodes, disconnected chains, wrong handles and unsupported API statuses reject the timing lane. The later archive checks those saved receipts; it does not query live GPU graphs again.

Every replay completes and passes both event queries before its elapsed time is read. No subsequent replay can overwrite those event timestamps before the read. Events are initialized before capture and retained alongside the explicitly instantiated graph. A separate check replaces each captured job's output with NaNs and requires replay to overwrite it with the exact expected result. Stale prior-window timestamps, nonfinite values, nonpositive work intervals and an absent zero/one/four workload response also reject support. Rejection records a bounded, locally constructed reason; generic exception contents are omitted from that field.

The original v5 numerical helper, plan, baseline and candidate bytes are unchanged. Its 47 comparisons still require exact non-NaN BF16/FP32 bits and identical NaN positions; NaN payload differences are reported. This preserves 37 scale-edge cases, eight projections and two graph replays with changed inputs/scales, plus wrong-index rejection and canaries. No arithmetic flags, installed package patches, launch defaults or numerical tolerances change.

The timing geometry remains M=1/2/4/8, N=1024, K=4096, top-k=8 and 64 synthetic experts. Each routing/cache group records 16 alternating AB/BA pairs, four AA pairs and four empty-event controls. Empty-event and four-launch measurements remain raw; there is no automatic subtraction. Captured elapsed still includes graph/event/device scheduling and is not isolated kernel busy time. The 256MiB pressure lane does not establish a physical DRAM boundary. This fixture makes no full-model quality, serving-throughput, official288-expert route-frequency or roofline claim.

The parent retains the reviewed preexisting EX-lock proof, seven-key authoritative idle gates, four service PID/birth/boot/drop-in identities, independent final checks and exact untrimmed `42` health response. It verifies the exact manifest inventory, stages only sealed files, and ignores unsealed generated caches. The detached guardian explicitly sets `PYTHONDONTWRITEBYTECODE=1` before fixture exec, preserves the fsynced preexec ownership gate, adopts escaped children, reserves the leader through cleanup and requires zero owned descendants. The fixture/guardian/SSH deadlines remain 600/630/660 seconds; measured Torch allocated and reserved peaks must each remain below 1GiB. Other CLI and hardware activity is allowed, so paired noise and identity checks remain necessary.

The root agent launched the parent after production restoration using the pinned Python below and a gate that verified the exact sealed namespace and source hashes before exec. The equivalent direct parent invocation is shown here. Any future control requires a fresh label/output directory and root-owned execution:

```sh
PYTHONDONTWRITEBYTECODE=1 flock -n -x /mnt/Home/src/nixos-config/artifacts/glm53-campaign/cluster.lock /nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 -B /mnt/Home/src/nixos-config/artifacts/glm53-campaign/prefill/codex/fp8-scale-graph-fixture-v1/parent-arm.py --campaign-lock-held --label codex-fp8-scale-graph-v1
```

Exit3 means captured-event support rejected and requires reviewing `gpu.json`; it is not a timing PASS. Empty controls and paired control noise must accompany any later component comparison. Prior frozen bundles and completed native v5 evidence remain unchanged.

The fixture in `codex-fp8-scale-graph-v1` completed at 2026-10-09 23:59:21 UTC. The parent exited 0 with no failures, 19 local owner/cleanup pairs, remote zero cleanup and the same four service identities/drop-ins. Strict idle and exact `42` checks passed. All 47 cases matched non-NaN bits and NaN positions/payloads, including 789 NaN outputs. Torch peak allocated/reserved bytes were 537757696/564133888, below the declared 1GiB caps. Seven additional saved-byte archive tests reject malformed coverage, topology receipts, medians, source namespaces, cleanup and identities; they do not execute GPU code. Root independently ran all seven tests and reproduced the audit byte-for-byte at `/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/fp8-scale-graph-archive-root-v1.json`, SHA256 `c24160d5d2bafffc169d41af87810da26541b845556f095aca076a212e3503f1`, before integrating the archive.

Median paired **candidate−original** captured intervals in microseconds are:

| M | Routing | Warm | 256MiB pressure |
|---|---|---:|---:|
| 1 | distinct8 | −21.58 | −4.90 |
| 1 | shared8 | −21.70 | −2.46 |
| 2 | distinct16 | −3.78 | −4.92 |
| 2 | shared8 | −42.70 | −26.10 |
| 4 | distinct32 | +4.20 | −1.30 |
| 4 | shared8 | −85.04 | −71.34 |
| 8 | distinct64 | +9.00 | +15.06 |
| 8 | shared8 | −169.91 | −153.33 |

Shared8 M4 warm medians were 515.02→429.97us, with all16 candidate pairs faster and an AA median delta0.22us (range−0.36..1.24us). Distinct32 M4 has no clear gain: its warm/pressure paired differences are comparable to AA noise, whose median deltas were5.34/6.64us. Distinct64 M8 was slower in11/16 pairs in each lane. M1's two routing patterns use identical expert IDs, so they are repeated measurements of the same routing geometry. Raw empty intervals were about2.8us and were never subtracted. These results retain the component/routing scope; they do not qualify an installed optimization, full-model improvement or physical roofline.
