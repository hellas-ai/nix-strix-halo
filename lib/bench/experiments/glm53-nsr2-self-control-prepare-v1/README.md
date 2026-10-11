# NSR2 diagnostic staging and same-runtime bridge preparation

This source recipe binds the completed `ajv2` runtime build and `694w` launcher build. The proposal's stage receipt remains null. Default commands read local source and saved build files only. Root alone stages, prepares the fresh private bundle and runs the existing restoring bridge.

After root integrates these sources, use the following paths and commands. The stage command needs a dedicated process and an available campaign lock; the unchanged stage controller acquires and retains EX itself.

```sh
W=/mnt/Home/src/nix-strix-halo-glm53-roofline
G=/mnt/Home/src/nixos-config/artifacts/glm53-campaign
D="$W/lib/bench/experiments/glm53-nsr2-self-control-prepare-v1"
P=/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3

# Local-only plans, without a lease or child.
"$P" -B "$D/prepare.py"
"$P" -B "$D/stage.py"

# Root-owned future stage: closure copy and read-only source hashes only.
setsid --fork --wait "$P" -B "$D/stage.py" --run

# Root supplies the SHA of the actual completed stage result.
"$P" -B "$D/prepare.py" --prepare \
  --stage-receipt "$G/runs/codex-nsr2-diagnostic-runtime-stage-v1/result.json" \
  --stage-receipt-sha256 ACTUAL_COMPLETED_STAGE_RESULT_SHA256

# Local prepared-bundle plan, then root-owned restoring model control.
F="$G/codex/nsr2-normal-forced-bridge-v2"
"$P" -B "$F/src/lib/bench/bridge-outer.py"
setsid --fork --wait "$P" -B "$F/src/lib/bench/bridge-outer.py" --run
```

Root records and reviews the preparation command's bundle and external binding digests before the model run. The binding JSON lives beside the bundle (`nsr2-normal-forced-bridge-v2-bindings.json`), so its externally supplied manifest digest does not introduce a hash cycle. Both entrypoints change only their contract-file path; the source view also rebinds the fixed bundle path and default output label to v2. The existing bridge, reference, support, lease, health and restoration bodies remain intact. An already held EX descriptor can be supplied through the existing outer's `--lock-fd FD`; it is never upgraded from SH or explicitly unlocked.

Preparation copies the 59 manifest-listed historical files, preserves request IDs, warmups, grouping, ordinary sampling and all numerical rows, and rebinds the private guard path, runtime/launcher environment and actual package-source provenance. It generates no token fixture. The reference flag is1 throughout ordinary no-key NORMAL and prescribed A/B. Limits stay `.002/.0005`, with unchanged `.02/.005` caps: 320/24 outputs, 310/18 positive comparisons, 12 full-vector diagnostic points and every rank's 688 forced/656 DECODE records. Forced C4 score-group coverage stays mandatory. Ordinary C4 clock coverage is explicitly unassessed because NSR2 has no0038 hook.

The proposed control keeps the historical explicit `196608/.83/chunk1024/cadence1`, graph buckets1/2/3/4, overlap enabled and other sealed flags. Those are new matched live controls, not claims about current production defaults. The outer retains all-four before/after snapshots, benign drop-in equality, same boots, strict idle, exact42 restoration, and owner/cleanup closure. A numerical failure remains failure even if restoration succeeds. Flag-off equivalence, ordinary NSR2 versus a common pair-OFF runtime, sampling law, real C3 padding, model quality and performance remain unassessed and require their subsequent gates.

`test-source.py` runs five focused CPU groups with child, network, lease and bundle-writing operations forbidden. It checks actual build pins, actual stage-plan/finally reuse, entrypoint AST deltas, typed readback failures and null-stage refusals. It does not prepare or execute a private bundle.

The first local v1 preparation succeeded, but its outer dry check failed before a lease because `Path(__file__).parents[3]` resolved the bundle itself. Its complete bundle, external binding and failed dry-check evidence remain preserved. The corrected recipe uses `parents[4]`, and prepares a fresh v2 namespace. `test-entry-path-v2.py` executes both actual entrypoint bodies with fake handles and checks the two exact namespace-only source substitutions. No numerical or lifecycle gate changes accompany this fix.
