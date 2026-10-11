# Corrected replay v2 recipe

This folder prints a source-only recipe and can rebind the reviewed supervisor
**after root performs the actual local preparation**. It never prepares/copies
a fixture, imports a native framework, opens a lease or runs a parent. All failed
v1 files and receipts remain untouched.

No stale component hash occurs in the unchanged root `prepare.py`
(`706b8e39c57b2c2f599855f37d0946cbdcd97824161799ba30a96eb831cbebe3`).
It copies the current sibling `component.py`, constructs the bound component
plan, and derives the top-level plan, parent and manifest hashes. Root must first
integrate `4116e03b`; corrected component SHA is
`f3ff5a07dcf650a9d2a7766cbebc564bce784b9c7808bc2ac41ff44a8b949835`.
The source component plan remains
`bb232c96eb497203ebb92bee8b772d702011408b26ea320becc8c055a29bd5fe`.
`binding-source-proposal.json` is therefore unchanged: the same completed
capture, trained bytes, 9ff runtime, provider and HIP pins apply.

Root's actual local preparation command, after integrating the source fix:

```sh
/nix/store/wj1f56qky4pmjc7l0r6b6l7whnnw7hp6-python3-3.13.15/bin/python3.13 -B \
  /mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/experiments/glm53-kda-boundary-replay-owned-v1/prepare.py \
  --binding /mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/experiments/glm53-kda-boundary-replay-owned-v1/binding-source-proposal.json \
  --out /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/kda-boundary-replay-root-fixture-v2
```

Preparation must actually finish zero and `owned.verify` must pass. Root then
archives the real launch/terminal in the fresh
`G/codex/kda-boundary-replay-root-preparation-actual-v2.json`, preserving the
existing `{launch:{session_id,...},terminal:{exit_code,output,...}}` shape.
No new preparation session or output is predicted or fabricated here.

After root knows that receipt's SHA, this CPU-only command generates only the
fresh supervisor source:

```sh
python3 -B recipe.py --preparation-sha256 ACTUAL_NEW_RECEIPT_SHA \
  --out /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/kda-boundary-replay-supervisor-root-v2.py
```

It checks the actual prepared output/pins, the complete exact path inventory
derived from the pinned original manifest, and
corrected component. It changes exactly seven top-level constant values from
the reviewed supervisor (`24efdeceb8adbd8883917a39946de78e33df6f7cb1671c55ae80b298fc37d2a6`):
`FIXTURE`, `MANIFEST_SHA`, `PARENT_SHA`, `PLAN_SHA`, `LABEL`,
`ROOT_PREPARATION`, `ROOT_PREPARATION_SHA`. The sole function-body delta is
`verify_sources`' preparation-session literal **12080 → actual fresh session**.
Every other function, ownership/restoration/health body, native flag and timer
is AST-identical. No controller or native execution is added.

Fresh run label is `codex-kda-boundary-replay-v2`; supervisor run directory is
the label plus `-supervisor`. `HELPER_SHA` stays
`cc726fd7351627760bc1c058040d9077cfcf78ef00c561e7586e79a5ba991412`;
runtime-bound `GUARDIAN_SHA` stays
`06aed307aa8028c07543a6cfae09a122dd91dad285b4285b452128652c90a9e8`.
The generated manifest/parent/plan and preparation receipt/session are newly
measured pins, not reused v1 values. Historical source receipts retain their old
hashes; they are not relabeled as corrected-source qualification. The targeted
API fix receipt is `glm53-kda-boundary-replay-conv-api-fix-source-cpu-v1.json`.

Root previews and, separately, executes the existing parent using the supervisor's
required interpreter (its source checks executable identity):

```sh
/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 -B G/codex/kda-boundary-replay-supervisor-root-v2.py
# Root-only native execution, after review and serial fleet scheduling:
/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 -B G/codex/kda-boundary-replay-supervisor-root-v2.py --run
```

`G` is `/mnt/Home/src/nixos-config/artifacts/glm53-campaign`. Bounds remain
600s native,630s guardian,660s SSH,180s fetch and2100s outer parent. Counts remain
92 snapshots/rank (368 total),137,822,208 bytes/rank and551,288,832 total.
Arithmetic12-file pins and all clones/slot1/canaries are unchanged. None of the
fresh v2 native timing, arithmetic or quality outcomes is claimed here.

The original and actual v2 manifests both contain53 paths: capture12, closed8,
component3, trained20 and10 root files. The earlier emitter incorrectly guessed57;
that refusal generated no source and altered neither manifest. Validation now
requires the exact original path set rather than a guessed count; fresh file
bijection and all53 hashes remain mandatory.

`python3 -B test-recipe.py` runs three focused CPU groups: actual reviewed-source
pin-only rebinding/full AST restoration and dynamic preparation/current source
hash/default-unbound checks, plus the actual original/prepared-v2 inventory and
missing/extra/same-count-wrong-path controls. It creates no private fixture or supervisor file.
The adjacent frontend evidence remains the two targeted installed9ff groups in
`../glm53-kda-boundary-replay-v1/test-api-fix.py` (actual exit0/chunkfe05e8):
conv validation accepts the added matching index; Generic's complete Python
launch frontend needs no corresponding intermediate index; Extend forwarding
preserves its state index and return-intermediate contract. This is source/API
evidence, not native arithmetic qualification.
