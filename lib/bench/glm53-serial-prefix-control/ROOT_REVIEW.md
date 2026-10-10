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
