This fresh source derivative corrects replay parent-v2's aggregate scan of process
0. The original completed run and its `owned_zero=false`/tool exit 1 remain
unchanged. This source is unexecuted on the fleet.

Only `aggregate()` changes. It binds the dedicated positive controller's actual
PID/birth/session, seeds known identities from the actual command-owner ledger,
scans the controller's real children, and removes the controller from both the
selected set and cleanup-known map. Cleanup uses a positive owned child identity;
it never targets the controller or process 0. An absent command cleanup receipt
still fails even if the final scoped scan proves no remaining child. Aggregate
anchor reservation is not asserted.

The supervisor changes only its parent hash; helper, guardian, component/native
and numerical/timing policies stay byte-identical to v2. The existing 10200-second
caller envelope remains. Root will separately adapt this unexecuted source to
component-v4 before any graph run; no graph baseline qualification is claimed.

Run `python3 -B lib/bench/experiments/glm53-moe-replay-parent-v3/test.py` locally.
Two focused groups prove the exact source delta and exercise the real Ops
exec-gated command/cleanup ledger plus actual proc selection in a dedicated CPU
session. A harmless escaped child is cleaned, its missing receipt retains FAIL,
and an unrelated sibling session remains alive with the same birth. The tests
never signal kernel, serving, foreign, or zero identities.
