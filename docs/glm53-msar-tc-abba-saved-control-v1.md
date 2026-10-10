# Completed baseline MSAR traffic-class control

TC106 produced the intended priority-3 marking, but this healthy small-message control established no consistent latency benefit over TC0. It does not establish that PFC can safely be removed under congestion.

The restored `codex-msar-tc-abba-v1` run used four fresh process/communicator phases, TC0/106/106/0, with two identical baseline two-shot handles. Both handles were balanced over the same two logical proxy cores. The otherwise inactive second proxy is shared fixture overhead; this is not the production one-proxy configuration. The shape profile binds GLM-5.3 hidden4096 and C1–4 BF16/FP32, rather than the older supplemental hidden6144 fixture.

The table reports the median of eight same-host/core effects, TC106 minus TC0, in microseconds. Each class/core median has four observations: two phases times two identical handles. The synchronized ranks and core groups are correlated; they are not eight independent trials.

| Shape | Bytes | HIP event p50 effect, µs |
| --- | ---: | ---: |
| BF16 C1 | 8192 | −0.01025 |
| BF16 C2 | 16384 | +0.06000 |
| BF16 C3 | 24576 | +0.02975 |
| BF16 C4 | 32768 | +0.04975 |
| FP32 C1 | 16384 | +0.05025 |
| FP32 C2 | 32768 | +0.15000 |
| FP32 C3 | 49152 | +0.15025 |
| FP32 C4 | 65536 | +0.12000 |

All per-core event effects fall between −0.22000 and +0.22050 µs. BF16 C1 medians across the core medians were 24.06175→24.03150 µs; C4 was 37.60400→37.68375 µs. A difference between pooled medians is a separate statistic from the median of matched effects. The saved receipt retains event p99, eager and captured-graph summaries separately, plus same-handle paired-window contrasts; these measure different costs.

Every policy bracket observed PFC priority3 enabled, DSCP26→priority3, and global RX/TX pause off, with unchanged tool identities and policy. In TC0 phases, each host's RX priority0 rose by 8.472–8.511 decimal GB. In TC106 phases, RX priority3 rose by 8.3766–8.3768 GB. RX discards on both observed priorities were zero in every bracket. Snapshots surround the native phase before the production health chat. Shared physical-port/background traffic limits attribution, and endpoint snapshots cannot exclude transient changes during a phase. The QP environment getter alone is not packet-class proof.

The independent saved auditor validates the complete 11-file frozen inventory plus manifest, compile/header/library/producer pins, all 16 remote reports and strict 80-row streams, 260 correctness calls per report, stable core placement, 16 exact pre-execution library-hash/IB prerequisite acknowledgements, and all 32 exact Owned policy-query outputs. It rechecks 188 parent children and one outer child, remote owner/cleanup bijections, continuous EX evidence and closure, unchanged four PID/birth/boot/dropin snapshots, exact `42`/stop, and seven idle zeros. This saved audit runs no native executable, initializes no device or library, and opens no child, HTTP request or lease. Source archives and the prior failed controls remain unchanged.

Reproduce locally using a fresh output path:

```sh
/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 -B lib/bench/glm53-msar-tc-abba-saved-v1.py --audit --out /tmp/msar-tc-abba-saved-replay.json
```

The fixed input manifest is `d25e153365963bc1c7539fb463354953a107f279e64f56624ff3c42786d21ecd`; terminal parent receipt is `9bbd2a496a6b031920c50c652bc5c11ed70d3b0b03100969401997ef0994682d`. The archive receipt is [glm53-msar-tc-abba-saved-v1.json](../lib/bench/results/glm53-msar-tc-abba-saved-v1.json), SHA256 `5646c2fe721bc8994e6b41b232b5c948016d3090afe212650bc1dcf5a22808ec`. Seven focused CPU control groups reject affinity misalignment, duplicate timings, missing/core-drift comparisons, and nonfinite/bool/negative metrics. Their receipt is [glm53-msar-tc-abba-saved-cpu-v1.json](../lib/bench/results/glm53-msar-tc-abba-saved-cpu-v1.json), SHA256 `f24802ca4a145445766f78600ebc88c3e26a9fbee04e1a19932d1a16c27d452f`.

This is native fixture evidence. Model quality, whole-model speed, congestion behavior and physical roofline remain unassessed.
