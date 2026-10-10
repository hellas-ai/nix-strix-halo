This source-only derivative extends the completed BF16 layout component to
the target input projection `W[6416,4096]` at M=32/128/512/1024. It compares
the original row-contiguous weight with `w.t().contiguous().t()` using the same
ixij runtime, Torch BLAS calls, numerical reports, captured event placement,
owned parent and guardian. Nothing here is frozen, staged or run on the fleet.

The saved small-M run is
`G/runs/codex-bf16-layout-v1/gpu.json`, SHA
`21b8431b3ce49b6239ff5597a98ad20188a13b891c0c9e33eade184963226700`.
One-call median intervals for this shape were 281.584→233.767 us at M1,
268.885→236.007 us at M4, and 270.245→237.567 us at M16 with warm weights.
The pressure controls had similar gains. Both F.linear and preallocated
torch.mm-out agreed within each layout. Cross-layout output bits differed;
this is an experimental BLAS layout change, without arithmetic-identity or
full-model-quality qualification. The output projection `[4096,2048]` became
slower in that run and is excluded from this derivative and the model flag.

All 12 native cases precede the 16 timing groups: one shape × four row counts
× random/cancellation/signedzero-nonfinite patterns; then warm/256-MiB
pressure × one/four calls. The numerical functions and case bodies are
unchanged, including cloned F.linear outputs before following calls, exact
input/weight identities, output pointer/canary checks and reported bit/error
differences against FP32 Torch mm. The reference shares the Torch backend.
Captured timing retains complete-call graph/event overhead, AB/BA pairs,
AA drift and raw empty controls; no empty subtraction or pure-kernel claim.
The existing graph validator may refuse a larger-M BLAS topology; that is
unsupported timing, never a performance PASS.

The guardian is byte-identical to the small-M source. Parent function bodies
differ only in the bundle schema inside `verify_manifest`; its bundle path
changes and helper/plan hashes remain deliberately UNSEALED. Native/capture
execution still requires root review and the actual inherited exclusive
campaign lease. Existing 600/630/660-second bounds and strict <1-GiB
allocated/reserved checks are unchanged. The two BF16 weights use
105,119,744 bytes; the temporary FP32 reference weight uses another
105,119,744 bytes. M1024 also adds larger input/output/reference buffers.
The saved small-M allocator peak was 534,441,984 allocated and 538,968,064
reserved bytes; larger-M actual memory remains unmeasured and must pass the
same native bound.

M1024 covers a prospective 1024-token static prefill ceiling, without
attesting the deployed scheduler's current ceiling. The model layout hook
affects every M. Rows above 1024, adaptive prefill chunk/packed-batch behavior,
and model numerical quality require separate qualification.

Default CPU/source check, with no Torch import or GPU selection:

```sh
python3 -B lib/bench/experiments/bf16-layout-prefill/component.py
```

Only root may later prepare/seal/run this derivative. The original completed
fixture and its saved results are unchanged.
