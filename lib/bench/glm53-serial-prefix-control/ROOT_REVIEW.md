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
