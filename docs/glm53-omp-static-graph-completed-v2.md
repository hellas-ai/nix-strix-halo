# Completed static OMPv2 session

The static OMPv2 collection and production restoration completed successfully.
The parent returned exit 0 with all six checks true; the outer returned
`COMPLETE_STATIC_OMP_GRAPH_SESSION`. Before/after snapshots retain all four
boot IDs and empty runtime drop-in inventories. Restoration produced untrimmed
`42` with `finish_reason="stop"`, followed by all seven idle counters as integer
zero. Production main PIDs changed during the planned service restart.

The exclusive-lease receipts agree on the inherited FD/device/inode and lease
ID through aggregate cleanup. The outer reports FD closure after cleanup.
All 23 parent owner/cleanup pairs and the outer child cleanup report PASS with
zero remaining owned descendants. Original parent child receipts contain
PID/birth/PGID/session and a fsynced exec gate; they have no per-child boot field.
The archive preserves that scope. It does not claim fleet exclusivity.

The pinned ixij / jf8 lane used static prefill, reference mode OFF, geometry and
cache-depth diagnostics OFF, cadence 4, graph buckets 1/2/3/4 and sampled graph
timing every 32 replays with eight slots. The workload was the fixed 115K prompt,
three agents and four main turns, with the original append/cap arguments.

| Request | Prompt tokens | Output tokens | First productive SSE (s) | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Main turn 0 | 115002 | 13 | 227.424 | 24.106 |
| Main turn 1 | 115062 | 36 | 1.513 | 23.823 |
| Main turn 2 | 117947 | 859 | 10.367 | 9.562 |
| Agent 0 | 7587 | 512 | 22.478 | 8.189 |
| Agent 1 | 7587 | 512 | 36.807 | 10.267 |
| Agent 2 | 7587 | 512 | 49.092 | 13.307 |
| Main turn 3 | 121652 | 917 | 10.563 | 21.760 |

All seven requests completed without protocol errors. The first main request
ended with `tool_calls`, the agents reached their length cap, and the other main
requests ended with `stop`. These are request outcomes, not semantic quality
checks. The session emitted 3,361 output tokens in 383.517 seconds overall,
including prefill and waiting; that overall rate is 8.7636 tokens/s.

The archive contains every one of the **228** numeric graph samples, **3,348**
token-progress entries, productive-SSE timestamps, full per-rank distributions,
stable scheduler identities and node-local time brackets. It binds 119 run files,
12 outer files, frozen inputs/dependencies and installed source pins. Model
response prose is omitted. The separate
[saved graph analysis](glm53-omp-static-graph-saved-analysis-v1.md) describes the
approximately 42 ms C1 and 76 ms C4 spans and limited C2/C3 sample counts.

The sampled C4 geometry has one long and three short contexts; the old four
equal 14K byte example does not apply. No eager EXTEND/prefill coverage, per-RID
graph phase inference, additive host/rank timing, physical DRAM, retained-PM4,
numerical-equivalence or model-quality claim is made.

Archive: [`glm53-omp-static-graph-session-v2.json`](../lib/bench/results/glm53-omp-static-graph-session-v2.json),
SHA256 `47a1a765cad193238b597c9553096e6199e2aea4d16fdbbb00a33451cf02f4dc`.
Original session SHA256 is `56fb701b9e12d4408de96517a41ae7307cb3c250a6feb61a4783d73a7d9ac0fd`;
parent-result SHA256 is `bbb54479adf309db7456c5f7141507be7d3ca19dfe5628597de342c21f77d80b`.
