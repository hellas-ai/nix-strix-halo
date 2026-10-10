# MoE observer import-resolution CPU diagnosis

The installed `vib` launcher selects `9dw/bin/sglang`. All three shell wrapper
levels stay in `9dw`; none changes `PYTHONPATH` or `NIX_PYTHONPATH`. Both Python
leaves contain two identical 166-directory `site.addsitedir` preambles. Their
only directory containing SGLang is the experimental `9dw` package. The PM4
bootstrap adds the same pinned Torch wheel directory, which contains no SGLang.
With no inherited `NIX_PYTHONPATH`, explicit stdlib `PathFinder` resolution
selects `9dw` for SGLang, GLM5-next, the operand helper and both patched MoE
modules. All 22 installed source hashes match the saved build receipt.

Both GLM5-next bytecode caches contain the earlier baseline, but have checked
hash headers (flags 3) whose hashes mismatch the installed observer source.
The actual pinned Python 3.13 `SourceFileLoader.get_code()` recompiles that
source and returns code containing the operand-helper reference. No resulting
code is executed. These caches do not bypass the observer on this wrapper's
normal interpreter path.

`glm_rank.sh` clears `PYTHONPATH` but leaves `NIX_PYTHONPATH`. Nix sitecustomize
processes the latter before the Python leaf's appended package directories.
A concrete CPU counterexample with the old h6 site on that variable selects
the old model and has no operand helper. The saved expected environment does
not attest this variable in the scheduler. This is a conditional precedence
limit, not evidence that the failed run used the old package and not a reason
to patch the launcher. The independent source finding about dynamic
ForwardBatch fields being dropped by EagerRunner is a separate investigation.

Reproduce with a fresh output path:

```sh
env -u PYTHONPATH -u NIX_PYTHONPATH \
  /nix/store/wj1f56qky4pmjc7l0r6b6l7whnnw7hp6-python3-3.13.15/bin/python3.13 \
  -S -B lib/bench/glm53-moe-observer-import-resolution.py --out /tmp/fresh-resolution.json
```

The receipt pins the actual launcher, wrappers, node/rank scripts, both PM4
bootstrap sources, Nix site rules, multiprocessing path transfer and build
evidence. Package paths are checked without executing initializers or `.pth`
imports. Temporary namespace-package stubs contain only discovered `__path__`
values and are removed after resolution. No Torch/Triton/HIP/native library,
model function, network, fleet, lease or service operation executes.

Future startup attestation, if needed, should record typed same-process
PID/birth/boot, actual module realpaths and hashes, callback-code origin/hash,
helper enabled/plan-present booleans and bounded selected-context/callback
entry counts. Unknown environment content should stay hash-only. This audit
does not establish the failed serving process's actual imported modules or
explain the empty capture namespace.
