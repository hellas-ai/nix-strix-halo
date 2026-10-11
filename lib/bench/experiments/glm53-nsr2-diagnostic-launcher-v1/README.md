# NSR2 diagnostic launcher sources

Use the [current NSR2 production and bridge guide](../glm53-nsr2-forced-reference-v2/README.md) for status, completed build/stage evidence, the bridge outcome and acceptance gates. This directory retains the exact runtime/launcher recipes and historical CPU receipts.

`launcher.nix` reuses the reviewed `pkgs/sglang/glm53/serve.nix` builder with the exact diagnostic runtime. It pins the original wheel site, PM4 bootstrap, HIP/HSA, interpreters and shell tools. `launcher-source.py` requires the complete executable body to match immutable ordinary NSR2 `y217`, replacing only the runtime path. Historical `l32` differs in its empty tool PATH; source evidence keeps the distinction. Original MSAR and xfcs libraries are unchanged.

The first root launcher build (58888, exit 1) failed because historical proof paths existed only as JSON strings. The corrected recipe consumes ten explicit `builtins.storePath` proof roots in `proofInputs`; the successful actual launcher receipt records the resulting derivation inputs and all 35 pins. [results/proof-inputs-v2.json](results/proof-inputs-v2.json) preserves the narrow dependency correction. The old failed-build evidence and earlier preparation receipts are retained.

`stage.py` preserves the reviewed stage controller's durable ownership, retained EX, four-node PID/birth/boot/drop-in equality, strict idle, bounded closure copy, final checks and cleanup body. Only the NSR2 binding schema/status and plan digest differ. The stage makes no service changes or model requests. Source recipes still refuse null bindings and existing output namespaces; they are not instructions to repeat an already completed stage.

The PM4 bootstrap loads the original HSA/HIP before Torch and appends `-pm4` to the diagnostic package cache identity. Nix `sitecustomize` consumes and removes empty `NIX_PYTHONPATH`. A model control must still read back actual scheduler module origin, allowed flags and mapped library identities on all four ranks; a successful source or stage gate does not establish those live facts.
