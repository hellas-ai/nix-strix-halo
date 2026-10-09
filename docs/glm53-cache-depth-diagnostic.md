# Opt-in cache-depth geometry

Patch 0060 adds a process-static diagnostic. It is OFF unless
`SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC=1`. Add the patch separately to the GLM
runtime patch list; it does not depend on 0039 and changes no cache policy or
kernel arithmetic. This branch leaves it unwired for parent review.

Each Mamba preparation emits `GLM53_CACHE_DEPTH` before clone, allocation or
donation. Unified finished/unfinished paths emit another record before the
actual insertion, or at the zero-depth unfinished decision that skips it.
The records contain a full SHA-256 digest of `Req.rid`, a host monotonic
timestamp, constant stage name, prefix length, extend start/end, branching
depth, raw tracked depth, effective cache depth, available raw-token count at
that stage, raw key-token count, aligned key floor, page size, bigram flag and
finished flag. Existing journal prefixes identify the rank.

Before Mamba preparation, `key_floor_basis="mamba_effective_bound"` denotes a
prediction from that component's bound. Other components may impose a smaller
bound later. Before insertion or skip, `key_floor_basis="actual_aligned_key"`
denotes the actual unified decision. The available raw-token count can shrink
between stages after finished-request truncation. `raw_key_token_count` is
the count at key construction, before page alignment.

The default path does not call the diagnostic function. The function also
returns before any request/cache access, hashing, clock read or logging when
OFF. It reads only host Python metadata and tensor shape lengths when ON;
there is no tensor value read, `.item()`, `.tolist()`, GPU synchronization,
profiler activity callback, prompt/token/state dump, or environment/launch
dump. The instrumented run establishes geometry and chronology only. It
supplies no performance claim.

[The CPU check](../lib/bench/glm53-cache-depth-diagnostic-cpu.py) executes the
actual packaged module and cache method bodies, with finite synthetic CPU
pool handles. Its 13 cases test OFF/ON, baseline raw depth1600 versus corrected
depth1024, zero-depth finished/unfinished requests, branching depth1024,
guard-site placement and unchanged clone/allocation/donation/insertion
operations. The [receipt](../lib/bench/results/glm53-cache-depth-diagnostic-cpu.json)
includes source/patch/helper hashes and an offline digest-to-label map for the
frozen static-control requests. No real KDA values or live request geometry
were measured.

```sh
python_runtime/bin/sglang-python lib/bench/glm53-cache-depth-diagnostic-cpu.py \
  --runtime-root python_runtime --apply-candidate \
  --frozen-requests saved-cache-plan.json --out diagnostic-cpu.json
```

`--apply-candidate` patches copied source in a temporary directory. Omit it
when checking the installed package. `--frozen-requests` is optional and
accepts the saved plan's list of label/payload entries or response receipt's
request dictionary. It maps SHA-256 hashes to labels without storing raw RIDs
in the map. No network/API/service/GPU calls occur. For Nix package checking,
run with `--runtime-root "$out"` and omit the optional frozen request path.

The 0039 CPU fixture supplies an OFF diagnostic namespace when it executes
later packaged cache methods, preserving compatibility with this independent
patch. The live switch should be enabled only in the parent's separate
geometry qualification arm, with normal production restoration afterward.
