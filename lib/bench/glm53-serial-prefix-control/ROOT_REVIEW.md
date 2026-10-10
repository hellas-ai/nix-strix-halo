Root independently reviewed the concrete adapter and replayed all 49 CPU
checks after integration. The [root CPU receipt](results/root-concrete-adapter-cpu-v2.json)
has SHA256 `21d9511c64eed26a9a7e40aa49b39b39139c4f7a06739f2585aa086aa209d172`.
Its policy, dependencies and executable source match the author receipt;
README preserves the historical core review, and test-output hashes vary
with elapsed times.

Root prepared the separate private `serial-prefix-control-arm-v1` bundle.
Its manifest SHA256 is `b46380ab659f07888631eaf94d8e15923ddaacdf9f2b6ce04e8bc2ec489a29c5`
and its plan SHA256 is `25b6ecc6e4997f735805ec7d092411fcfe6ed994c6518a36bb1a4d1c00ed5e9b`.
The [independent root freeze receipt](results/root-private-freeze-review-v1.json),
SHA256 `0c1ec31dc3bda672cecdabebd1de7f3db75fc759bb2c649e798639c192607e66`,
checks all 40 files, exact immutable helpers, the two permitted private guard
rewrites, extracted snapshot assignment, fixed historical input cohort,
runtime source/binary proof, and both interpreter hashes. Actual frozen
helper imports and all 16 generated configuration query compilations passed
with HTTP and process launch forbidden.

These receipts record local source preparation and CPU checks. They do not
qualify live execution, numerical behavior, model quality, C4, NEXTN,
sampling law, retained PM4 replay, state contents, or fleet exclusivity.

The first bounded live attempt is **INVALID_SERIAL_CONTROL**. Candidate
startup and all four scheduler environment checks succeeded, but the first
mapping callback failed before numerical collection. Node projection removed
the descriptive `scope` field; the local receiver projected the already
sanitized record again and required that field. The [root reproduction](results/serial-control-v1-mapping-failure-root-repro.json)
matches the saved 648-byte record hash exactly. Its SHA256 is
`cdcaf84d1dfcee03ebbad133ae6a8a91ecef274439c6621dfa2fe77b8693bcdd`.
The flags projection has the same two-hop contract issue. The v1 freeze and
failed run are preserved; they do not supply geometry or numerical data.

The [root final audit](results/serial-control-v1-root-final-audit.json), SHA256
`83c6e07a6368ef95c34bdb515709118f9662ef9a591f865c91cc80ef12a2c827`,
pins all 254 run files, 37 local owner/cleanup pairs and 13 remote query/cleanup
pairs. All certificates report PASS and zero descendants. Production
readiness and an independent chat both returned exactly `42` with stop;
initial/final seven-counter idle, all four active snapshots, unchanged boots
and benign drop-ins, and absence of99 passed. The run remains invalid despite
successful restoration. The separate
[independent frozen review](results/private-freeze-independent-review-v1.json)
has SHA256 `7c9a6a3cca386b1d95782e71b53a7411a29710d2d253722a2a6f8a1e9d0e76d4`.


The narrow transport fix is independently integrated and all63 source CPU
checks pass. The [root v3 CPU receipt](results/root-concrete-adapter-cpu-v3.json)
has SHA256 `854f58cb47e334a4bbe9b76aad93f5d8409c230aa9101794914f1bab2961cc65`.
Exact raw/sanitized mapping and flag schemas now survive both projections;
strict typed readbacks, source hashes, partial/unknown refusal and independent
query cleanup remain. The actual node/controller callbacks are exercised with
SSH intercepted. Both modules set the bytecode flag before importing wire.

Root separately prepared41 files in `serial-prefix-control-arm-v2`, manifest
`f85f2f6b0d83bf572131f64b8796ed10e95340ba00ba8f3c64899619145ee288`.
The plan is byte-identical to v1. The [root v2 freeze review](results/root-private-freeze-review-v2.json)
has SHA256 `242a0a66f03b96da8703630649a13d32cce003341bfe7ecb8496cc14b8a7186f`;
[actual frozen14 two-hop checks and16 query compilations](results/root-private-two-hop-v2.json)
have SHA256 `7c9a4cf8e20575d7112809db74029ef0949b75204bde693deed61fe9fc546b91`.
The [independent frozen review](results/private-freeze-independent-review-v2.json)
has SHA256 `ade779da16e7f33bc6dd89f95800b3d8714aee7f0b6d2d8917af5aca7a1d21d4`.
Runtime/package proof, interpreters, rank guard, fixed cohort, numerical gates
and sampling settings are unchanged. This source/freeze evidence does not
qualify the subsequently launched `codex-serial-prefix-control-v2` result.

The preserved v1 bundle acquired one unlisted wire bytecode cache during its
invalid attempt. The [pinned Python3.13 root cache audit](results/serial-v1-generated-cache-root-audit.json),
SHA256 `8ff2b73303d756cbc74045aa1455ceb93c8801ae19751cf1ff58640774d2e485`,
verifies its compiled code equals the listed wire source. All40 listed source
pins and the cache remain intact. This supplement explains the extra artifact;
it does not retroactively qualify the v1 inventory or numerical control.


The completed v2 attempt is also **INVALID_SERIAL_CONTROL**, with no numerical
or geometry collection. All16 configuration/mapping/flag/source queries pass
both transport projections. The next configuration step rejects the runtime's
structured `startup_time` dictionary because the adapter treats that field as
a string/scalar. The [root source-producer reproduction](results/serial-control-v2-startup-failure-root-repro.json),
SHA256 `c377dba711161cd2776e7c5a919ca7a1bb534c0ade3c4260053c151a9708294c`,
executes the pinned startup producer definitions and immutable snapshot
projection, then reproduces the exact saved144-byte failure envelope hash.
It uses synthetic positive durations and performs no live request.

The [root v2 final audit](results/serial-control-v2-root-final-audit.json), SHA256
`a8b96c45b0a2efc7006aa6557c8690256f3016d33c67406081bfd13fa0028532`,
pins408 saved files,59 local owner/cleanup pairs and24 remote query/cleanup
pairs, all PASS with zero descendants. Production readiness and independent
chat both return exact42 with stop; final seven-counter idle, all four active
snapshots, stable boots/benign drop-ins and99 absence pass. The private41-source
bundle retains its exact inventory with no generated cache. V2 remains
preserved and invalid despite successful restoration; the metadata contract
must be corrected and independently qualified in a fresh bundle.

The [independent v2 saved audit](results/serial-control-v2-vk-independent-final-audit.json),
SHA256 `e56f97a3428bd7e79e74dc1bf121038fee72a53e7681e6eff3e2d7758d9c8083`,
rechecks all408 saved files, the exact41-source freeze, all59 local cleanup
pairs and24 remote certificates, and all16 typed configuration frames. It
independently reproduces the startup schema failure from the installed pure
producer functions. Boots and drop-ins stayed stable; service PID/births
changed through the owned restart and restored production passed exact42,
stop and strict idle. This saved audit supplies no numerical qualification.

Root independently integrated the structured metadata fix and ran all75 source
CPU checks. The [root v4 source receipt](results/root-concrete-adapter-cpu-v4.json),
SHA256 `9c5e06615828f30ddabe75f4652bd3a38febe46ecc2d8352abad20f0c6e3447e`,
matches the author source, policy and dependency pins. Driver, geometry,
parent, node, wire and ownership bytes remain exact v2; transport's AST
outside `server_safe` and its math import is unchanged.

The separate fresh `serial-prefix-control-arm-v3` contains42 listed files,
manifest SHA256 `1d61ecc25d69ee5c81f2c329c0e8f87c944a54da7d0ec35d8bad3e6a06be7549`,
and the unchanged plan. Its [standalone root freeze audit](results/root-private-freeze-review-v3.json),
SHA256 `5c2d543e4f82fa9302eedb9b9cd924a5c12b9e2674fa04fb59c01b2f6f7f6189`,
checks all sources, immutable helpers, exact private guard rewrites and the
existing runtime/package/interpreter proofs. The [actual frozen26-test check](results/root-private-producer-v3.json),
SHA256 `a34e7f3ce9f3d5106a2c5ccb4f2ae9ffb31ef039dc92c9159684b8746e52eaea`,
runs14 node/controller two-hop tests and12 actual-producer groups, then runs
the actual configuration method twice with the new bundle binding and all32
query sources compiled. HTTP/SSH responses are modeled; both configurations
are equal and no bytecode cache is created. These remain source and CPU
preconditions, with no live numerical or geometry qualification.

The [independent v3 freeze review](results/private-freeze-independent-review-v3.json),
SHA256 `80bdf0321cf16285894246a973528648cce12e1d074eb17fb14f4fb2590b6d4b`,
rechecks the complete43-file inventory, all source and package bindings,
the same26 frozen tests and actual new-bundle configuration fixture. The only
v2 changes are the added producer test, metadata validator and its source
qualification/documentation, plus the private guard path. Both historical
bundles remain unchanged and invalid. No source-review launch blocker was
found; this receipt contains no live or numerical conclusion.

The independent [six-group producer/protocol audit](results/producer-contracts-vk-independent-v1.json),
SHA256 `fe880b499f64df9e5e08fac321d512b0dbc039f1f7e28303ba2db77ee582b316`,
executes the installed reset/generation endpoint and tokenizer conversion
bodies with modeled manager data. Actual adapter, immutable parser and driver
checks pass32 score rows and4 full154880-entry vectors, with reversed token
indices and malformed alignment/count controls. Actual archive-to-transfer,
both wire projections and the four-rank trace collector preserve canonical
JSONL; missing records or closing reset are rejected. Configuration equality
retains published startup/graph memory and excludes request usage fields.
The [exact v3 source binding](results/producer-contracts-vk-v3-source-binding-v1.json),
SHA256 `ee28a67d89e271a6c3968811a588a71753b9e0e5c8e1a1eb3cfe59686baef56e`,
verifies all42 frozen files and those tested consumer bytes. All HTTP, SSH
and journal inputs were mocked; no GPU scoring or numerical qualification
is supplied. The root launcher pins these protocol source hashes directly
alongside the three independent/frozen preconditions before its inherited
exclusive-lock execution of the fresh v3 attempt.

The completed v3 attempt is **INVALID_SERIAL_CONTROL** and did not restore
healthy production. All21 initial server fields and all16 node configuration,
mapping, flag and source frames pass. Four NORMAL warm score responses and
their reset are saved; the first measured request disconnects. There are no
measured rows, ordinary-ID seal, closing reset, complete trace cohort or
numerical assessment. The [root final audit](results/serial-control-v3-root-final-audit.json)
and [independent saved audit](results/serial-control-v3-vk-independent-final-audit.json)
pin the same441 files,60 local owner/cleanup pairs and24 remote query/cleanup
certificates, all reporting zero descendants. The
[independent root binding](results/serial-control-v3-vk-root-bound-final-audit.json)
preserves both original audits and checks the identical complete inventory.

Both snapshots show four active units, stable boots and unchanged benign
drop-ins, with the experimental99 drop-in absent. Readiness, independent
chat and final strict idle fail; active systemd units therefore do not supply
the missing health evidence. The
[historical source diagnosis](results/serial-control-v3-source-diagnosis-v1.json)
was written before the later journal investigation and retains its original
unassigned-cause status. Later bounded, redacted journal diagnostics observe
the geometry observer's `COW source lacks a tracked cache donation` assertion
at installed `complete:310` on all four original candidate schedulers, before
the intentional restore. Partial trace counts and tail projections do not
establish a valid complete trace cohort. This observer failure supplies no
model-state corruption, numerical-quality or performance conclusion.

Production recovery is a separate root-owned run with synchronized restart,
exact untrimmed42/stop, independent chat and strict idle checks. Its result
must be audited separately; the immutable failed control is never promoted
by later recovery or by source-only observer tests.
