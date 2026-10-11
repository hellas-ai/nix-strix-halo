# Saved KDA capture reader

Use the [current KDA investigation guide](../glm53-kda-boundary-replay-v2-recipe/README.md)
for results and collection status. This existing stdlib reader supports both
historical V1 boundary packets and V2 packed-range packets. It imports no native
package and performs no network, GPU or service operations. Default invocation
reports an unbound local source plan.

```sh
python3 -B read.py --plan /immutable/bound-plan.json --plan-sha256 PLAN_SHA \
  --capture /completed/local/captures \
  --identities /independent/scheduler-identities.json --identities-sha256 ID_SHA \
  --out /fresh/saved-analysis.json
```

The explicit plan supplies installed producer/source pins and semantic input
bindings. The identity file must have schema
`GLM53_KDA_BOUNDARY_EXPECTED_PRODUCERS_V1`, exactly four ranks, and independently
observed PID/birth/boot for each scheduler. Producer headers cannot supply their
own expected identities. Parent identity equality, ownership, lease and
restoration checks remain separate requirements.

The fetched root contains exactly four host directories or `rank-0` through
`rank-3`. Each contains `samples.bin`, `samples.jsonl`, and the existing checked
fetcher's `fetch.json`. The reader verifies stable-copy sizes/hashes, complete
packet chronology, field extents, addressed storage, finite flags and GPU
indices. Malformed, missing, duplicate or truncated data refuses analysis.

| Format | Required observations | Analysis |
| --- | --- | --- |
| V1 | 42 packets/rank, seven semantic cases, 56,892,864 positive bytes; track/donor/CoW/initial joins | `GLM53_KDA_CACHE_BOUNDARY_SAVED_ANALYSIS_V1`: 26 required state/history correspondences per rank |
| V2 | 18 packets/rank, three selected ranges and all packed peers; pre/post state/history, GPU IDs/positions/query starts/slots | `GLM53_KDA_PACKED_RANGE_SAVED_ANALYSIS_V1`: split-state chain, every peer's addressed updates, split/whole operand/output and endpoint differences |

V2 independently checks each peer's RID, origin, phase, salt and permitted
input-slice digest. The second split's initial state/history are compared with
the first split's final state/history, including request identity, actual slot,
address and raw bytes. It retains whole/split losses, nonfinite values and
signed-zero differences. Numeric differences do not become a model-quality
PASS. Structural completeness and required chain equality have separate flags
and their own format-specific status.

The packed reader also requires A1→A2→B packet chronology, selected invocation
ordinals1/2/3, and matching CPU peer order/ranges/row geometry on all four ranks.
Rank-local pool slots, checkpoint depths, GPU addresses and streams stay separate
observations; their equality across ranks is not a collection requirement.

CPU checks run the actual producer writer with a frozen byte-tensor stand-in
and feed its packets to the actual reader. They cover complete closure and
corrupted identity, input, index, address, byte, completion and state-chain
cases. Synthetic addresses are CPU test evidence.

```sh
python3 -B test-reader.py --producer /path/to/pinned/v1/producer.py \
  --packed-producer /path/to/current/producer.py --packed-producer-sha256 SHA
```

The V1 fixture keeps its historical producer pin. The packed fixture requires
an explicit current producer hash; it does not relax the historical check.

Replay stays in the existing component. Bind trained convolution/gate bytes,
TP mapping and arithmetic sources separately; clone Q/K/V, state and history
before each lane because kernels can mutate them. V1 lacks original suffix-final
state and other packed-peer operands. V2 collects those missing fields for its
three selected forwards, once an actual capture has completed. Neither reader
format alone explains a logits difference or qualifies serving performance.
