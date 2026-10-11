# Current NSR2 cold prefill arm

Runnable source proposal; unbound and not executed. `parent.py` derives directly
from completed OMP parent `0f8e5e…`; `supervisor.py` derives from its root outer
`508697…`. No new controller or runtime instrumentation is added. Both default
to local plan; root bindings refuse before lease, children or HTTP.

The only workload is the existing helper's original initial OMP chat request:
about115K rendered prompt tokens, T1/top-p .95/low reasoning, output reserve1024.
It retains actual prompt/cache counts and TTFT, host prefill window and all-four
model-event sums separately. It does not collect historical DECODE journals,
alter arithmetic flags, qualify model numerics or measure a physical roofline.

The candidate uses current NSR2/y217 defaults, pool/context131072, .75 memory,
page64, chunk1024, cadence0, four request capacity and decode graphs[1,2,4].
Only `SGLANG_ENABLE_METRICS_DEVICE_TIMER=1` plus the metrics/all-schedulers/cache
report CLI flags are added. That explicit environment name enters the unchanged
`glm_arm.sh` construction of `GLM_KEEP_ENV`. Historical ixij kernel/diagnostic
opt-ins and PM4 bootstrap overrides are omitted; y217 selects its own defaults.

Before and after the request, the existing pinned cgroup/scheduler query records
actual unit and scheduler PID/birth/boot and fixed metric/runtime environment.
Its only extra guard checks that the main launcher did not inherit a shared
Prometheus directory. The scheduler's local private `/tmp/tmp*` directory must
belong to the serving user1000 with mode0700; its hash/device/inode/owner must
remain unchanged. No raw environment is persisted. The query keeps its
historical `GLM53_MOE_CANDIDATE_IDENTITY_V2` schema name; no MoE operands are read.
If `/proc` does not expose the required environment, the attempt fails rather
than inferring it from labels. There are three native metric sets (before,
after and after-repeat), queried on each node through existing `run_owned`.

The original parent `run`, `snapshot`, `chat42`, interrupt handler and complete
removal/restoration finally branch remain unchanged, apart from removing the
old graph harvest and adding a result scope label. Exact42/stop, original boots
and empty drop-ins, seven zero loads and actual owned cleanup are required.
The outer keeps its complete finally cleanup/retained EX/FD-close AST and reads
the saved exact42/stop and all seven zero integer counters independently before
accepting completion. Production PIDs may change due to the declared restart;
candidate PID/birth/boot/directory must be stable during measurement.

Bounds:720s startup,900 request,360 removal,600 readiness =2580. The derivative
has eight production queries at12s, eight candidate identity queries at15s,
twelve metric queries at10s, and three primary owned commands. Thus31 owned
commands, up to31×19s cleanup grace,50s idle allowance and19s outer cleanup give
3574s, leaving626s within4200 for local setup/checks. The outer deadline is the
hard bound; filesystem latency is not claimed universally bounded. No retries
of the workload or mutation are introduced. Existing bounded restoration
readiness polling is preserved.

Focused local checks:

```sh
python3 -B lib/bench/experiments/glm53-prefill-measurement-parent-v1/test.py
python3 -B lib/bench/experiments/glm53-prefill-measurement-parent-v1/supervisor.py
```

Three groups pass: null refusal before ownership, actual original restoration
and outer-cleanup AST equality, and the assembled execute setup prefix with
real copied helper/source assets. Only inherited lock/binding are mocked in
that temporary CPU setup. It does not produce native or passing health data.

After review, root prepares two fresh source copies by replacing only binding
constants. This local-only preparation is not performed by the agent. Supply
the actual successful existing-runtime scope file and its independently checked
hash; a hash alone is not a claim about that file's semantics. No new runtime
build/stage is implied:

```python
from pathlib import Path
import hashlib
src=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/experiments/glm53-prefill-measurement-parent-v1')
dst=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/prefill-current-nsr2-source-v1')
scope=Path('ROOT_ACTUAL_SUCCESSFUL_RUNTIME_SCOPE_FILE')
scope_sha='ROOT_ACTUAL_SCOPE_SHA256'
assert hashlib.sha256(scope.read_bytes()).hexdigest()==scope_sha
assert not any(p.is_symlink() for p in (dst,*dst.parents))
dst.mkdir()  # never reuse an output directory
text=(src/'parent.py').read_text()
needle='RUNTIME = SERVE = STAGE = STAGE_SHA = None'
assert text.count(needle)==1
values={'RUNTIME':'/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20',
        'SERVE':'/nix/store/y217sbfy6293ji4z1zc898186dlfd3v9-glm53-serve',
        'STAGE':str(scope.resolve()),'STAGE_SHA':scope_sha}
text=text.replace(needle,'\n'.join(k+' = '+repr(v) for k,v in values.items()))
(dst/'parent.py').write_text(text)
pin=hashlib.sha256((dst/'parent.py').read_bytes()).hexdigest()
outer=(src/'supervisor.py').read_text()
needle='PARENT_SHA = None  # root binds the exact fresh parent source after scope bindings'
assert outer.count(needle)==1
(dst/'supervisor.py').write_text(outer.replace(needle,'PARENT_SHA = '+repr(pin)))
print(pin)
```

Root dry-plan then the single root-owned run (the labels are fresh by default;
if occupied, change the same `LABEL` constant in both fresh copies before
computing the parent pin):

```sh
/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 -B /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/prefill-current-nsr2-source-v1/supervisor.py
/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 -B /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/prefill-current-nsr2-source-v1/supervisor.py --run
```

The reviewed existing outer acquires EX and passes that same open descriptor to
the parent, retaining it through health/restoration/owned cleanup. The helper
gets only constant bindings in its fresh per-run copy; all function/class ASTs
remain identical. Missing exporters, incomplete counters or uncertain scope
fail the measurement without suppressing independent restoration.

Fresh bound copies now exist at `G/codex/prefill-current-nsr2-source-v1`.
Their pinned-Python local plan completed successfully; no live arm was run.
The stage result `cfc49703…` verified the ordinary y217 launcher on all four
nodes. Its copied closure directly references NSR2 and y217, and y217 directly
references NSR2. The diagnostic ajv2 runtime is not selected. This establishes
closure availability, with loaded-module and numerical qualification still
unassessed. The exact binding, AST correspondence, dry-plan hashes and runnable
argv are saved in
`results/glm53-current-nsr2-prefill-source-binding-v1.json`.
