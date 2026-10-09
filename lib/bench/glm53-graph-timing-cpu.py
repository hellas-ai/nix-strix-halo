#!/usr/bin/env python3
"""CPU-only tests of the actual opt-in timing module shipped by patch0038."""
import ast
import argparse
import copy
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
PATCH = ROOT / "pkgs/sglang/glm53/patches/0038-glm53-sampled-graph-timing.patch"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--runtime-root", type=Path, help="Check the actual installed module and graph runner under this Nix runtime")
args = parser.parse_args()
runner_source = None
if args.runtime_root is not None:
    directories = list(args.runtime_root.glob("lib/python*/site-packages/sglang/srt/model_executor/runner"))
    assert len(directories) == 1, directories
    source_path = directories[0] / "glm53_graph_timing.py"
    source = source_path.read_text()
    runner_source = (directories[0] / "decode_cuda_graph_runner.py").read_text()
else:
    source_path = PATCH
    text = PATCH.read_text()
    section = text.split("+++ b/sglang/srt/model_executor/runner/glm53_graph_timing.py\n", 1)[1].split("--- a/", 1)[0]
    source = "".join(line[1:] + "\n" for line in section.splitlines() if line.startswith("+") and not line.startswith("+++"))
module = ModuleType("actual_graph_timing")
exec(compile(source, str(source_path), "exec"), module.__dict__)


class FakeEvent:
    def __init__(self, *, enable_timing):
        assert enable_timing
        self.records = []
        self.complete = False
        self.query_calls = 0
        self.elapsed_calls = 0

    def record(self, stream):
        self.records.append(stream)
        self.complete = False

    def query(self):
        self.query_calls += 1
        return self.complete

    def elapsed_time(self, other):
        assert other.complete, "Must query completion before elapsed_time"
        self.elapsed_calls += 1
        return 7.5

    def synchronize(self):
        raise AssertionError("The hook must never synchronize")


class FakeDevice:
    def __init__(self):
        self.events = []
        self.stream = object()

    def Event(self, **kwargs):
        event = FakeEvent(**kwargs)
        self.events.append(event)
        return event

    def current_stream(self):
        return self.stream

    def is_current_stream_capturing(self):
        return False


class FakeLengths:
    ndim = 1

    def __init__(self, values, device="cpu"):
        self.values = values
        self.device = SimpleNamespace(type=device)

    def tolist(self):
        assert self.device.type == "cpu", "Device metadata must never be read back"
        return list(self.values)


class ForbiddenRunner:
    def __getattribute__(self, name):
        raise AssertionError("Default OFF touched runner/device: " + name)


old = os.environ.pop("SGLANG_GLM53_GRAPH_TIMING", None)
assert module.make_graph_timing(ForbiddenRunner()) is None
if old is not None:
    os.environ["SGLANG_GLM53_GRAPH_TIMING"] = old


def constructor_fields(path, class_name, fields, instance, namespace):
    """Execute actual constructor assignments, omitting model/GPU initialization."""
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    init = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    assignments = []
    for field in fields:
        matches = [node for node in init.body if isinstance(node, ast.Assign)
            and any(ast.unparse(target) == "self." + field for target in node.targets)]
        assert len(matches) == 1, (path, field)
        assignments.append(copy.deepcopy(matches[0]))
    fixture = ast.Module(body=assignments, type_ignores=[])
    exec(compile(ast.fix_missing_locations(fixture), str(path), "exec"), dict(namespace, self=instance))


# Exercise the enabled factory; the physical GPU probe tests event timestamps,
# but its direct SampledGraphTiming construction cannot catch runner layout errors.
backend_module_name = "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend"
saved_modules = {name: sys.modules.get(name) for name in ("torch", backend_module_name)}
saved_env = {key: os.environ.get(key) for key in
    ("SGLANG_GLM53_GRAPH_TIMING", "SGLANG_GLM53_GRAPH_TIMING_EVERY", "SGLANG_GLM53_GRAPH_TIMING_SLOTS")}
class FullCudaGraphBackend:
    pass
fake_torch = ModuleType("torch")
fake_torch.version = SimpleNamespace(hip="cpu-layout-fixture")
fake_backend = ModuleType(backend_module_name)
fake_backend.FullCudaGraphBackend = FullCudaGraphBackend
factory_device = FakeDevice()
fake_torch.get_device_module = lambda device: factory_device
sys.modules["torch"] = fake_torch
sys.modules[backend_module_name] = fake_backend
os.environ.update(SGLANG_GLM53_GRAPH_TIMING="1", SGLANG_GLM53_GRAPH_TIMING_EVERY="2", SGLANG_GLM53_GRAPH_TIMING_SLOTS="1")
try:
    model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="glm5_next_text"))
    for rank in range(4):
        for draft in (False, True):
            model_runner = SimpleNamespace()
            graph_runner = SimpleNamespace()
            if args.runtime_root is not None:
                srt = directories[0].parents[1]
                # ParallelState is a stdlib-only dataclass: use its real constructor.
                parallel = ModuleType("actual_parallel_state")
                sys.modules[parallel.__name__] = parallel
                exec(compile((srt / "distributed/parallel_state_wrapper.py").read_text(),
                    "actual_parallel_state", "exec"), parallel.__dict__)
                ps = parallel.ParallelState.trivial(tp_rank=rank, tp_size=4)
                constructor_fields(srt / "model_executor/model_runner.py", "ModelRunner",
                    ("ps", "model_config", "is_draft_worker", "device"), model_runner,
                    {"ps": ps, "model_config": model_config, "is_draft_worker": draft,
                     "get_device": lambda: SimpleNamespace(device="cuda")})
                constructor_fields(directories[0] / "base_runner.py", "BaseRunner",
                    ("model_runner", "device", "device_module", "enable_pdmux"), graph_runner,
                    {"model_runner": model_runner, "torch": fake_torch,
                     "get_disagg": lambda: SimpleNamespace(enable_pdmux=False)})
                constructor_fields(directories[0] / "decode_cuda_graph_runner.py", "DecodeCudaGraphRunner",
                    ("enable_two_batch_overlap", "backend"), graph_runner,
                    {"get_exec": lambda: SimpleNamespace(overlap=SimpleNamespace(enable_two_batch_overlap=False)),
                     "resolve_decode_backend": lambda runner: FullCudaGraphBackend()})
                config_tree = ast.parse((srt / "configs/model_config.py").read_text())
                assert any(isinstance(node, ast.Assign) and any(ast.unparse(target) == "self.hf_config"
                    for target in node.targets) for node in ast.walk(config_tree))
                assert not hasattr(model_runner, "tp_rank"), "The actual constructor stores rank in ps"
            else:
                model_runner = SimpleNamespace(ps=SimpleNamespace(tp_rank=rank),
                    model_config=model_config, is_draft_worker=draft)
                graph_runner = SimpleNamespace(model_runner=model_runner, backend=FullCudaGraphBackend(),
                    enable_two_batch_overlap=False, enable_pdmux=False, device_module=factory_device)
            factory_timer = module.make_graph_timing(graph_runner)
            assert factory_timer.rank == rank and factory_timer.worker == ("draft" if draft else "target")
            assert factory_timer.every == 2 and len(factory_timer.ring) == 1
    for field in ("enable_two_batch_overlap", "enable_pdmux"):
        setattr(graph_runner, field, True)
        assert module.make_graph_timing(graph_runner) is None
        setattr(graph_runner, field, False)
    print("0038 enabled factory: actual ModelRunner/ParallelState/BaseRunner/Decode constructors, TP0..3 target/draft: PASS")
finally:
    for name, value in saved_modules.items():
        if value is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = value
    sys.modules.pop("actual_parallel_state", None)
    for key, value in saved_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value

device = FakeDevice()
rows = []
clock_value = [1000000]
def clock():
    clock_value[0] += 100000
    return clock_value[0]

timer = module.SampledGraphTiming(device, every=2, slots=1, rank=3, worker="target", emit=rows.append, clock=clock)
assert len(device.events) == 2 and all(len(event.records) == 1 for event in device.events), "Handles must be realized outside capture"
metadata_calls = []
def metadata():
    metadata_calls.append(timer.step)
    return {"raw_batch_size": 3, "live_context_lengths": [14000, 14100, 14200], "attention_variant": "sparse16k"}

assert timer.begin(metadata, clock()) is None
slot = timer.begin(metadata, clock())
assert slot and metadata_calls == [2]
timer.end(slot)
timer.host_done(slot)
records_after_sample = [len(event.records) for event in device.events]
assert timer.begin(metadata, clock()) is None
assert timer.begin(metadata, clock()) is None
assert timer.dropped == 1 and metadata_calls == [2]
assert [len(event.records) for event in device.events] == records_after_sample, "Busy events were overwritten"
assert not rows and device.events[0].elapsed_calls == 0
device.events[1].complete = True
assert timer.begin(metadata, clock()) is None
assert len(rows) == 1 and rows[0]["sampled_step"] == 2 and rows[0]["collected_on_step"] == 5
assert rows[0]["rank"] == 3 and rows[0]["attention_variant"] == "sparse16k"
assert rows[0]["graph_gpu_elapsed_ms"] == 7.5 and rows[0]["host_runner_submit_ms"] >= rows[0]["host_graph_submit_ms"]
assert timer.ring[0]["state"] == "free"
slot = timer.begin(metadata, clock())
assert slot and metadata_calls == [2, 6], "Completed events must be safely reusable"

key = SimpleNamespace(size=4, stream_idx=None, variant_label=None, attention_variant="sparse16k")
fb = SimpleNamespace(batch_size=3, seq_lens_cpu=FakeLengths([14000, 14003, 14005, 999999]), forward_mode=SimpleNamespace(name="DECODE"))
meta = module.batch_metadata(fb, key, 3, 1, False)
assert meta["raw_batch_size"] == 3 and meta["captured_num_tokens"] == 4
assert meta["live_context_lengths"] == [14000, 14003, 14005] and meta["live_context_max"] == 14005
fb.seq_lens_cpu = FakeLengths([14000], "cuda")
assert module.batch_metadata(fb, key, 3, 1, False)["live_context_lengths"] is None
key.size = 20
meta = module.batch_metadata(fb, key, 17, 5, True)
assert meta["capture_size_unit"] == "tokens" and meta["captured_num_tokens"] == 20 and meta["raw_num_tokens"] == 17

# Ensure the shipped diagnostic contains no hidden synchronization/profiler or
# stream dependency operations. GPU probe separately checks physical event/PM4 behavior.
tree = ast.parse(source)
for node in ast.walk(tree):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        assert node.func.attr not in ("synchronize", "wait_event", "wait_stream", "cpu", "item", "profile")
if runner_source is not None:
    runner_tree = ast.parse(runner_source)
    runner = next(node for node in runner_tree.body if isinstance(node, ast.ClassDef) and node.name == "DecodeCudaGraphRunner")
    init = next(node for node in runner.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    execute = next(node for node in runner.body if isinstance(node, ast.FunctionDef) and node.name == "execute")
    # Default OFF must skip both import and factory/event construction. A
    # constructor change from another campaign patch must not bypass this guard.
    guards = [node for node in ast.walk(init) if isinstance(node, ast.If)
        and ast.unparse(node.test) == "os.environ.get('SGLANG_GLM53_GRAPH_TIMING', '0') == '1'"]
    assert len(guards) == 1
    factory_calls = [node for node in ast.walk(guards[0]) if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name) and node.func.id == "make_graph_timing"]
    assert len(factory_calls) == 1
    all_factory_calls = [node for node in ast.walk(init) if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name) and node.func.id == "make_graph_timing"]
    assert all_factory_calls == factory_calls
    off_assignments = [node for node in ast.walk(init) if isinstance(node, ast.Assign)
        and any(ast.unparse(target) == "self._glm53_graph_timing" for target in node.targets)
        and isinstance(node.value, ast.Constant) and node.value.value is None]
    assert len(off_assignments) == 1 and off_assignments[0].lineno < guards[0].lineno
    captures = [node for node in ast.walk(init) if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "self.capture"]
    assert len(captures) == 1 and captures[0].lineno < guards[0].lineno, "Events must be created after model capture"
    calls = {}
    parents = {}
    for parent in ast.walk(execute):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
        if isinstance(parent, ast.Call):
            calls.setdefault(ast.unparse(parent.func), []).append(parent)
    expected = ("graph_timing.begin", "self.backend.replay", "graph_timing.end", "graph_timing.host_done")
    assert all(len(calls.get(name, [])) == 1 for name in expected)
    lines = [calls[name][0].lineno for name in expected]
    assert lines == sorted(lines), "Markers must bracket the actual packaged backend.replay in source order"
    for name in (expected[0], expected[2], expected[3]):
        parent = calls[name][0]
        while parent in parents:
            parent = parents[parent]
            if isinstance(parent, ast.If) and ast.unparse(parent.test) == "graph_timing is not None":
                break
        else:
            raise AssertionError("Installed hook call bypasses default-OFF guard: " + name)
    print("0038 actual packaged runner: default-OFF guard, handles after capture, markers around backend.replay: PASS")
else:
    assert "graph_timing.begin(" in text and "graph_timing.end(timing_slot)" in text and "graph_timing.host_done(timing_slot)" in text
print("0038 default OFF, precreated handles, sampled busy ring/drop/drain/reuse, CPU-only context metadata: PASS")
