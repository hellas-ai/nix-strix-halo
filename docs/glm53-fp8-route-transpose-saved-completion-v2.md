# Completed route-axis transpose component

The transpose passed all 95 reported native equality comparisons, but the timings do not support a general promotion. The completed `codex-fp8-route-transpose-restored-v2` run is preserved separately from `restored-v1`, whose exit126 remains a failure.

Both lanes use BLOCK_N2, KG16 and gather OFF. The candidate changes only the route/N program-ID axes and transposes their launch grid. The source contract preserves the complete arithmetic, decoder, pointers, masks, BF16 stores and ascending group order. Saved dispatch records confirm the matching grids, W4/S1 and shared128 for K4096. These records count host submissions/capture-time calls, not executions during every graph replay.

All 95 comparison identities and negative controls pass the actual frozen helper's equality gate: zero changed non-NaN bits, identical NaN positions and payloads, valid canaries, invalid-row zeroing, and changed-input/scale replay checks. Output arrays were not saved; this archive verifies the reported comparisons and their source bindings rather than comparing arrays again.

Each timing group retains 16 alternating AB/BA pairs, four AA pairs and four empty-event controls. Below, positive values mean the candidate is slower. These are medians of candidate-minus-baseline paired elapsed times, in microseconds; empty controls are not subtracted.

| Rows | Routing | Warm delta, µs | 256MiB flush delta, µs |
| ---: | --- | ---: | ---: |
| 1 | uniform64 | +0.101 | +12.660 |
| 2 | uniform64 | −8.180 | +14.239 |
| 4 | uniform64 | −0.460 | +18.220 |
| 8 | uniform64 | +21.140 | +24.499 |
| 1 | shared8 | −0.061 | +15.780 |
| 2 | shared8 | −0.601 | −38.779 |
| 4 | shared8 | −1.361 | −49.999 |
| 8 | shared8 | −3.100 | −47.399 |

The eight graph-control groups preserve the retained event/kernel/event chain metadata, zero/one/four kernel response, sentinel overwrites and exact output checks. HIP external-event elapsed time includes graph/device scheduling. The synthetic shared8/uniform64 patterns do not establish the real OMP expert union, physical traffic, or whole-model speed.

The 126-line saved auditor validates all 23 fixture files plus manifest across the frozen, staged and returned copies; exact GPU/parent/remote result hashes; pinned HIP/Torch API sources; the source-axis contract; all comparison identities; all 16 paired timing groups; and graph controls. It checks 19 local owner/cleanup counterparts, the remote guardian/fixture identities and zero cleanup, contiguous 124 progress records, unchanged four PID/birth/boot/dropin snapshots, exact production `42` with stop, and seven idle zeros before and after.

The parent-local startup lock report records an inherited exclusive open description and is retained as such. This historical archive does not provide a separately bound outer wrapper proof for continuous caller lease retention and closure, so the auditor leaves that wider claim unassessed. It runs no fixture, initializes no device/library, and opens no child, HTTP request or lease.

```sh
/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 -B lib/bench/glm53-fp8-route-transpose-saved-v2.py --out /tmp/fresh-route-transpose-saved.json
```

The [saved receipt](../lib/bench/results/glm53-fp8-route-transpose-saved-v2.json), SHA256 `d13f1d390aa7354c0d652436539e9a8b6c1e1ffd711708c32a6a0fae9a099961`, binds manifest `b954155bd0d77764614c968b5d1a0c8ffc1206544d39a10baf0a09370da61e3f` and the unchanged archives. Model quality, physical roofline and general runtime promotion remain unassessed.
