This saved-only utility authenticates the completed 48-row projection component
against a hash-bound root terminal packet, its parent/remote/outer completion,
retained exclusive lease, owned-child closure, stable four-node identities,
untrimmed `42` + `stop`, and seven integer-zero idle counters. It reuses the
existing actual report validator. It does not independently audit every parent
SSH-query ledger; the root terminal/closure receipt owns that wider scope.

The original capture archive/plan/packet/field hashes are rechecked against the
pinned completed v4 receipt. Targeted layer-0 BF16 QKV and normalized input rows
are extracted for cold, seed and packed cases on all four ranks. This is a
targeted extraction relying on the prior full capture reader's archived proof,
not a fresh proof of every captured field or producer lifecycle.

Full 6144-channel QKV and Q/K/V comparisons preserve bits, NaN payload/sign,
signed-zero and finite absolute/L2 differences. BF16 representable-step counts
include subnormals and collapse signed zero; NaN/Inf pairs are excluded. These
are comparisons of stored values, not an oracle for arithmetic or model quality.
The remaining 272 raw fused output channels have no equivalent saved reference.
Repeated metrics are interned by content hash while all 48 row associations and
144 reference comparisons remain explicit.

Actual saved result: in every repetition on every rank, native M1024 row 1023
matches original cold QKV exactly; M1024 row 447 matches original seed QKV;
M448 row 447 matches original seed and packed QKV. All Q/K/V segments are exact
for those associations. Cold versus seed differs in 3/9/5/4 channels by rank.
This isolates row-placement behavior in the reconstructed component. Original
temporal GEMM inputs, model-loaded weights, selected BLAS solution and full
prefix cause remain unobserved. Other native inputs repeat the captured row.

Reproduce the authoritative comparison with stdlib Python only:

```sh
/nix/store/wj1f56qky4pmjc7l0r6b6l7whnnw7hp6-python3-3.13.15/bin/python3.13 -B lib/bench/experiments/bf16-projection-placement-binding-v1/compare-rows.py \
  --run /mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-bf16-projection-placement-v1 \
  --fixture /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/bf16-projection-placement-owned-fixture-v1 \
  --completion /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/bf16-projection-placement-root-terminal-packet-v1.json \
  --completion-sha256 36014e09a4580ec7b66a951bdf7c16baf314f0adff4c1db77aa3742620068a9c \
  --out /tmp/fresh-projection-comparison.json
```

`binding-audit.py --out /tmp/fresh-binding-evidence.json` reproduces the compact
local/source binding evidence and exact provider/wrapper paths. It distinguishes
historical four-host staging and resolution from present remote availability,
which this utility never queries. The new completed component's own process
Torch/HIP image metadata is saved separately; it does not attest model weights
or a BLAS algorithm. No model launcher is invoked by this numerical fixture.

`test-comparison.py` has five CPU groups: BF16 ordering/special values, actual
completion plus corrupt terminal/closure rejection, authenticated capture/input
mapping, fresh/protected output refusal, and complete lossless metric interning.
Existing fixtures and the ca7046d2 adapter remain unchanged. No native loading,
GPU, network, fleet or lease action is performed by these scripts.
