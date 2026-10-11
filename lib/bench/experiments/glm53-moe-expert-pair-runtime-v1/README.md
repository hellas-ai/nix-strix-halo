Separate, default-OFF **unpromoted** runtime opt-in for paired gate-up at M4.
No package build, GPU/library load, staging, deployment, native numerical result
or model-performance result is part of this source deliverable. Native pairing
may fail qualification or lose time. Production packages and fleet configuration
are unchanged.

Root subsequently built this exact separate runtime and launcher in actual
session96437, exit0. The receipt is
`lib/bench/results/glm53-moe-expert-pair-nix-build-actual-v1.json`
(SHA256 `b4441e9b0a6675f525361633442f831cde59bbc13f973c2400a95632204960e8`).
The installed six-group dispatch check passes and all four installed module
hashes match the declared patch. Runtime output is
`/nix/store/17qbwws63fs63nh1xxg7q7zr85nl8pcv-sglang-rocm-gfx1151-moe-operands-expert-pair-0.5.20`;
launcher is `/nix/store/a0p9b9r17n83qxgwz5i8s7afi3a6fr4a-glm53-serve`.
These are built artifacts only; default OFF, full-model quality, padded-row
coverage and common-baseline compatibility remain unqualified. No activation
or new fleet observation follows from the build.

The patch is generated against pinned0wm installed source. `pair-kernel.py` and
`launch.py` from prototype71958dcf remain byte-identical in the added installed
modules (SHA620705b6… and8b24da6f…). The flag
`SGLANG_GLM53_MOE_EXPERT_PAIR` accepts exactly`0` or`1`, default`0`; invalid
values refuse. The pure CPU dispatch module is imported with the fused kernel,
but the candidate JIT module and Torch allocator are reached only after the
eligible guard. The default-OFF route call is original.

The opt-in requires the already-selected gfx1151 FP8 route branch, plus
**M4/N1024/K4096/KG16/BN2/TOP_K8/MUL_ROUTEfalse/SKIP_ZERO_ROUTEtrue**, exact
prototype storage/dtype/stride/device checks and MoE observer disabled. All M1 (plain C1),
other M, down, routed-weight multiplication, skip-zero-FALSE and unsupported
storage paths retain the original call. An earlier grouped-up selection still
takes precedence, so actual model dispatch hits must be observed rather than
inferred from the flag alone. No global transpose or grouped/down promotion is
included.
The guard sees physical M, so three real plain requests padded toM4 are eligible;
M4 is not evidence of four real simultaneous requests. An EAGLE one-request
verify with four physical tokens could also match storage, but no EAGLE model
scope is qualified or inferred active here.

Each eligible invocation creates a fresh `(32,2)` int32 CUDA tensor, **256B**,
checks its storage base does not alias any input/output, then invokes the exact
prototype API. GPU metadata grid1 precedes paired projection grid512×32 on the
caller's current stream, W4/S1 for both. No CPU route values, `.item()`, transfer
or synchronization are read. PyTorch's stream-aware allocator and captured
private pool govern temporary lifetime; `record_stream` retains its stream
usage on release. The runtime's eager allocation/metadata overhead and retained
full-model graph behavior remain part of later model qualification. Component
measurements using resident preallocated workspace do not measure that eager
allocator overhead.

The explicit Nix experiment extends the existing declared-packet MoE observer
package and appends this patch **after** its complete base/observer CPU checks.
Its observer must remain OFF in both model arms. The final installed-source
check validates the new four-file hashes and actual dispatch AST without
importing Torch/Triton/native libraries. The package has no unconditional runtime
flag export; both OFF/ON arms use the exact same derivation and differ only in
the pair flag. Its original base default flags are preserved.

Root can build the runtime/launcher after integrating the files. This expression
uses root's existing gfx1151 package set and observer wiring; our isolated branch
does not duplicate that historical package wiring:

```sh
nix build --no-link --impure --expr '
  let f = builtins.getFlake "/mnt/Home/src/nix-strix-halo-glm53-roofline";
      experiment = import /mnt/Home/src/nix-strix-halo-glm53-roofline/pkgs/sglang/glm53/expert-pair-build.nix {
        pkgs = f.legacyPackages.x86_64-linux.gfx1151;
      };
  in experiment.serve'
```

`experiment.runtime` is the corresponding explicit runtime output. This build
entry overrides only the launcher dependency, preserving its existing startup
and PM4 knobs. It neither replaces the default flake package nor activates a
unit. Root must bind actual resulting paths/hashes before any owned arm. The
wrapper/tests retain all companion assets by using `${directory}/test-dispatch.py`
in Nix, not an individually coerced test file.

Common A/B configuration must keep
`SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN` and
`SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN` unset/empty, and set
`SGLANG_GLM53_MOE_SKIP_ZERO_ROUTES=1` in **both** arms. A uses pair0, B pair1;
all other flags, contexts, pool, scheduler, sampling and cache construction are
identical. The original restored nsr2 kernel lacks skip-zero behavior. Pair
equality/padding tests against skip-TRUE are not evidence of skip-FALSE
production equivalence. Independently qualify the common experimental baseline
against production using existing numerical limits and OMP controls first.

Root's actual selected API metadata is now available at
`G/codex/moe-observer-build-v2/restored-production-config-readback-root-v1.json`,
SHA439b3bc29e6f550d650c1566cc67162b3a26e2f455e89aec3376719162415692.
It reports READY, speculative algorithm/steps/topk/draft-width null, pool/context
131072, memory.75, chunk1024, maxrequests4, interval0, graph buckets1/2/4 with
padding enabled, fcfs/overlap, TP4/DP1 and page64. The initial nested-schema
read failure remains in that receipt. This binds actual selected metadata only,
not retained graph handles, compiled dispatches, process identity or loaded
model equivalence. C1→M1/8 routes; C4→M4/32; three real requests pad toM4/32
physical slots, of which24 belong to real requests.

Long C4 sealed prompts114998+3×7583=**137747** already exceed the current131072
pool before outputs. The existing long capture used196608/.83. A long model
A/B needs that jointly declared and qualified envelope in both arms, or a
smaller honestly matched workload. Changing the pool in only one arm is not a
candidate comparison. Follow the preserved
`glm53-moe-production-transfer-v1/acceptance-plan.json` ordinary-sampling,
equal-context/concurrency/token-count and quality criteria; this current API
receipt closes its selected-config gap only, not its other missing bindings.
No whole-phase, physical-DRAM or hardware-roofline claim follows.

Focused source-only commands:

```sh
python3 -B lib/bench/experiments/glm53-moe-expert-pair-runtime-v1/generate.py
python3 -B lib/bench/experiments/glm53-moe-expert-pair-runtime-v1/test-dispatch.py
nix-instantiate --parse pkgs/sglang/glm53/expert-pair.nix >/dev/null
nix-instantiate --parse pkgs/sglang/glm53/expert-pair-build.nix >/dev/null
```

The six CPU groups apply the patch with zero fuzz/offset, reverse precisely the
new import/call guard to the original whole-module AST hash, execute the actual
patched and original route guards/calls with metadata-only tensors, and test
default/invalid flags, fallback equality, exact grids/scalars/order, strided
scales and fresh/nonalias workspace refusal. The historical original route
branch is a small pinned CPU asset, so the installed Nix test needs no undeclared
old0wm store path. Floating-point kernels are not executed by these controls.
