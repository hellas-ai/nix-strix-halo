"""Default-off, prospective captured stream intervals; never kernel busy time.

No torch/HIP import or allocation occurs when disabled. Decorators return the
original callable exactly. A single target runner owns the immutable native
allocation for its entire graph lifetime. All slots require a completed event
after the forward-stream snapshot before host reads or reuse.
"""
import contextlib
import contextvars
import ctypes
import functools
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import time

ENABLED = os.environ.get("SGLANG_GLM53_PHASE_CLOCK", "0") == "1"
_active = contextvars.ContextVar("glm53_phase_clock", default=None)
_owner = None
logger = logging.getLogger(__name__)
MARKERS = 4096
SLOTS = 4
COHORT = os.environ.get("SGLANG_GLM53_PHASE_CLOCK_COHORT", "whole")
# Fixed upper bounds per complete forward. Branches need not all occur.
COHORT_LIMITS = {
    "whole": {"full_forward": 1},
    "kda": {"full_forward": 1, "kda_input_projections": 1, "kda_core_total": 1,
        "kda_conv": 1, "kda_recurrence": 1, "kda_fused_conv_state": 1,
        "kda_checkpoint_copy": 1, "kda_norm_gate": 1, "kda_output_projection": 2},
    "dsa": {"full_forward": 1, "mla_prepare": 1, "mla_core_total": 1,
        "dsa_indexer_total": 1, "dsa_logits_and_topk": 1,
        "dsa_topk_transform": 1, "sparse_attention": 1},
    "moe": {"full_forward": 1, "moe_total_joined": 1, "moe_router": 1,
        "moe_topk": 1, "routed_gate_up": 1, "routed_down": 1,
        "routed_activation": 1, "routed_combine": 1, "shared_expert": 1},
}
COHORT_LAYER = {"whole": -1, "kda": 24, "dsa": 23, "moe": 24}
NATIVE_SHA256 = "8aa9d28ce32b0d764512ec0db8ca7ef60f7b7b00b895ebcb719b095b11347d55"


HIP_SYMBOLS = {
    "helper": ("hipGetDevice", "hipMalloc", "hipHostMalloc", "hipMemset", "hipDeviceGetAttribute",
        "hipFree", "hipHostFree", "__hipPushCallConfiguration", "__hipPopCallConfiguration",
        "hipLaunchKernel", "hipGetLastError", "hipMemsetAsync", "hipMemcpyAsync",
        "__hipRegisterFatBinary", "__hipRegisterFunction", "__hipUnregisterFatBinary"),
    "torch_allocation": ("hipMalloc", "hipHostMalloc", "hipFree", "hipHostFree", "hipMemsetAsync", "hipMemcpyAsync"),
    "torch_graph_events": ("hipStreamBeginCapture", "hipStreamEndCapture", "hipGraphInstantiate",
        "hipGraphLaunch", "hipEventCreateWithFlags", "hipEventRecord", "hipEventRecordWithFlags",
        "hipEventQuery", "hipEventElapsedTime"),
}


def _process_identity():
    pid = os.getpid()
    fields = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
    birth = int(fields[19])
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if birth < 1 or not re.fullmatch("[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", boot):
        raise RuntimeError("GLM53_PHASE_CLOCK_PROCESS_IDENTITY")
    return dict(pid=pid, birth=birth, boot=boot)


def _HIP_mappings():
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        values = line.split()
        if not values or not values[-1].startswith("/"):
            continue
        path = Path(values[-1])
        if re.fullmatch(r"libamdhip64\.so(?:\.[0-9]+)*", path.name):
            paths.add(path.resolve(strict=True))
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}


def resolved_HIP_identity(torch, native, expected_path, expected_sha256, rank):
    # CPU loader inspection of already loaded libraries; no HIP API is invoked.
    if not re.fullmatch("[0-9a-f]{64}", expected_sha256) or not Path(expected_path).is_absolute():
        raise RuntimeError("GLM53_PHASE_CLOCK_EXPECTED_HIP_PIN")
    expected = Path(expected_path).resolve(strict=True)
    if hashlib.sha256(expected.read_bytes()).hexdigest() != expected_sha256:
        raise RuntimeError("GLM53_PHASE_CLOCK_EXPECTED_HIP_PIN")
    process = _process_identity()
    before = _HIP_mappings()
    if before != {str(expected): expected_sha256}:
        raise RuntimeError("GLM53_PHASE_CLOCK_MAPPED_HIP_INVENTORY")
    class Info(ctypes.Structure):
        _fields_ = [("filename", ctypes.c_char_p), ("base", ctypes.c_void_p),
                    ("symbol", ctypes.c_char_p), ("address", ctypes.c_void_p)]
    dl = ctypes.CDLL(None)
    dl.dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(Info)]
    dl.dladdr.restype = ctypes.c_int
    # RTLD_NOLOAD proves this is the existing Torch handle, not another load.
    torch_elf = ctypes.CDLL(torch._C.__file__, mode=os.RTLD_LOCAL | os.RTLD_NOLOAD)
    libraries = {"helper": native.lib, "torch_allocation": torch_elf, "torch_graph_events": torch_elf}
    rows = []
    for scope, names in HIP_SYMBOLS.items():
        for name in names:
            address = ctypes.cast(getattr(libraries[scope], name), ctypes.c_void_p).value
            info = Info()
            if not address or dl.dladdr(address, ctypes.byref(info)) != 1 or not info.filename:
                raise RuntimeError("GLM53_PHASE_CLOCK_HIP_SYMBOL_UNAVAILABLE")
            path = Path(os.fsdecode(info.filename)).resolve(strict=True)
            if path != expected or hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
                raise RuntimeError("GLM53_PHASE_CLOCK_HIP_SYMBOL_PROVIDER")
            rows.append(dict(scope=scope, symbol=name, address=address, ELF_base=info.base))
    bases = {row["ELF_base"] for row in rows}
    if len(bases) != 1 or None in bases or not next(iter(bases)):
        raise RuntimeError("GLM53_PHASE_CLOCK_HIP_SYMBOL_BASE")
    if _HIP_mappings() != before or _process_identity() != process:
        raise RuntimeError("GLM53_PHASE_CLOCK_HIP_OR_PROCESS_CHANGED")
    return dict(process, record="hip_identity", schema="GLM53_PHASE_CLOCK_HIP_IDENTITY_V1",
        rank=rank, clock_cohort=COHORT, status="ONE_RESOLVED_HIP_ELF",
        provider_path=str(expected), provider_sha256=expected_sha256, ELF_base=next(iter(bases)),
        api_symbols=rows, narrow_HIP_mappings=before, clock_khz=native.khz_value,
        host_identity_monotonic_ns=time.monotonic_ns(),
        retained_PM4_backend="UNASSESSED", clock_rate_qualification="QUERIED_RATE_ONLY_NOT_CALIBRATED")


def identity_output_path(row, template):
    # A startup parent cannot predict the later scheduler PID. Only these two
    # fixed filename substitutions are allowed; the directory stays literal.
    path = Path(template)
    if (not path.is_absolute() or ".." in path.parts or
        path.name != "identity-rank{rank}-pid{pid}.json" or
        "{" in str(path.parent) or "}" in str(path.parent)):
        raise RuntimeError("GLM53_PHASE_CLOCK_IDENTITY_OUTPUT_TEMPLATE")
    return str(path.parent / ("identity-rank%d-pid%d.json" % (row["rank"], row["pid"])))


def persist_identity(row, destination):
    # Parent supplies a fresh target-UID-owned private directory. This routine
    # makes no directory and changes no permissions. Every ancestor is nofollow.
    path = Path(destination)
    if (not path.is_absolute() or ".." in path.parts or
        path.name != "identity-rank%d-pid%d.json" % (row["rank"], row["pid"])):
        raise RuntimeError("GLM53_PHASE_CLOCK_IDENTITY_OUTPUT_PATH")
    directory = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.parent.parts[1:]:
            next_directory = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = next_directory
        stat = os.fstat(directory)
        if stat.st_uid != os.geteuid() or stat.st_mode & 0o077:
            raise RuntimeError("GLM53_PHASE_CLOCK_IDENTITY_OUTPUT_NOT_PRIVATE")
        data = (json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
        if len(data) > 65536:
            raise RuntimeError("GLM53_PHASE_CLOCK_IDENTITY_OUTPUT_BOUND")
        fd = os.open(path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "wb", closefd=False) as stream:
                stream.write(data)
                stream.flush()
                os.fsync(fd)
        finally:
            os.close(fd)
        os.fsync(directory)
        return hashlib.sha256(data).hexdigest()
    finally:
        os.close(directory)


def capture_key_metadata(key):
    return dict(captured_key_size=int(key.size), attention_variant=key.attention_variant,
                lora_variant=key.variant_label, stream_index=key.stream_idx)



class Native:
    def __init__(self, path):
        with open(path, "rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != NATIVE_SHA256:
                raise RuntimeError("GLM53_PHASE_CLOCK_NATIVE_ELF_PIN")
        self.lib = ctypes.CDLL(path)
        signatures = {
            "create": ([ctypes.c_uint32, ctypes.c_uint32], ctypes.c_void_p),
            "stamp": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32], ctypes.c_int),
            "select": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32], ctypes.c_int),
            "snapshot": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32], ctypes.c_int),
            "host": ([ctypes.c_void_p, ctypes.c_uint32], ctypes.POINTER(ctypes.c_uint64)),
            "khz": ([ctypes.c_void_p], ctypes.c_int),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(self.lib, "glm53_clock_" + name)
            fn.argtypes, fn.restype = args, result
            setattr(self, name, fn)
        self.handle = self.create(MARKERS, SLOTS)
        if not self.handle:
            raise RuntimeError("GLM53_PHASE_CLOCK_CREATE")
        self.khz_value = self.khz(self.handle)
        if self.khz_value <= 0:
            raise RuntimeError("GLM53_PHASE_CLOCK_RATE")

    def checked(self, operation, stream, index):
        if getattr(self, operation)(self.handle, stream.cuda_stream, index):
            raise RuntimeError("GLM53_PHASE_CLOCK_" + operation.upper())

    def read(self, slot):
        return list(self.host(self.handle, slot)[:MARKERS])


class PhaseClock:
    def __init__(self, device, native, *, target, rank, config, every=64, emit=None):
        if every < 1 or device.is_current_stream_capturing():
            raise ValueError("GLM53_PHASE_CLOCK_INITIALIZATION")
        self.device, self.native, self.target = device, native, target
        self.rank, self.every, self.step, self.dropped = rank, every, 0, 0
        self.replay_stream = None
        self.hidden = int(config.hidden_size)
        self.layers = int(config.num_hidden_layers)
        self.pairs, self.captures, self.capturing = {}, {}, None
        if COHORT not in COHORT_LIMITS:
            raise ValueError("GLM53_PHASE_CLOCK_COHORT")
        self.cohort, self.selected_layer = COHORT, COHORT_LAYER[COHORT]
        self.limits = COHORT_LIMITS[COHORT]
        self.max_intervals = sum(self.limits.values())
        self.max_registry_pairs = 4 * self.max_intervals
        self.linear_roles = {}
        self.module_flags = {}
        for layer in target.model.layers:
            if getattr(layer, "layer_id", None) == self.selected_layer:
                self.module_flags = dict(is_linear_attn=bool(layer.is_linear_attn),
                    is_nextn=bool(layer.is_nextn),
                    do_fuse_qkvbfg=bool(getattr(layer.self_attn, "do_fuse_qkvbfg", False)),
                    num_fused_shared_experts=int(getattr(layer.mlp, "num_fused_shared_experts", 0)),
                    moe_alt_stream=getattr(layer.mlp, "alt_stream", None) is not None,
                    skip_topk=bool(getattr(layer.self_attn, "skip_topk", False)),
                    has_indexer=getattr(layer.self_attn, "indexer", None) is not None,
                    use_dsa_indexer_fusion=bool(getattr(getattr(layer.self_attn, "indexer", None),
                                                     "use_dsa_indexer_fusion", False)))
                if self.cohort == "kda":
                    self.linear_roles[id(layer.self_attn.o_proj)] = "kda_output_projection"
        self.emit = emit or (lambda row: logger.info("GLM53_PHASE_CLOCK %s", json.dumps(row, sort_keys=True)))
        self.slots = []
        # Lazy HIP handles become real before any graph capture.
        stream = device.current_stream()
        for index in range(SLOTS):
            event = device.Event(enable_timing=False)
            event.record(stream)
            self.slots.append({"index": index, "event": event, "state": "free"})
        native.checked("stamp", stream, 0)  # materialize the native kernel; control is zero

    @contextlib.contextmanager
    def capture(self, key):
        if self.capturing is not None:
            raise RuntimeError("GLM53_PHASE_CLOCK_NESTED_CAPTURE")
        observed = {}
        self.capturing = observed
        try:
            yield
            if not observed:
                raise RuntimeError("GLM53_PHASE_CLOCK_EMPTY_CAPTURE")
            full = [tag for tag in observed if tag[0] == "full_forward"]
            if len(full) != 1 or len(observed) > self.max_intervals:
                raise RuntimeError("GLM53_PHASE_CLOCK_COHORT_CAPTURE_INVENTORY")
            self.captures[key] = tuple((tag, observed[tag]) for tag in sorted(observed))
            self.emit(dict(record="capture_inventory", clock_cohort=self.cohort,
                rank=self.rank, pid=os.getpid(), selected_layer=self.selected_layer,
                capture_key=capture_key_metadata(key),
                captured_intervals=len(observed), marker_nodes=2*len(observed),
                cohort_max_marker_nodes=2*self.max_intervals,
                cumulative_registry_pairs=len(self.pairs), module_flags=self.module_flags,
                phases=[dict(phase=tag[0],layer=tag[1],ordinal=tag[2],stream_handle=tag[3])
                        for tag in sorted(observed)]))
        finally:
            self.capturing = None

    def marker_pair(self, phase, layer, ordinal, stream, geometry=None):
        key = (phase, layer, ordinal, int(stream.cuda_stream))
        if key not in self.pairs:
            if len(self.pairs) >= self.max_registry_pairs:
                raise RuntimeError("GLM53_PHASE_CLOCK_COHORT_REGISTRY_CAPACITY")
            index = 2 * len(self.pairs)
            if index + 1 >= MARKERS:
                raise RuntimeError("GLM53_PHASE_CLOCK_MARKER_CAPACITY")
            self.pairs[key] = index
        index = self.pairs[key]
        if self.capturing is not None and self.device.is_current_stream_capturing():
            self.capturing[key] = geometry or {}
        return index

    def poll(self):
        for slot in self.slots:
            if slot["state"] != "pending" or not slot["event"].query():
                continue
            ticks = self.native.read(slot["index"])
            intervals, invalid = [], []
            for key, geometry in slot["keys"]:
                start = self.pairs[key]
                a, b = ticks[start:start + 2]
                phase, layer, ordinal, stream = key
                if not a or not b or b < a:
                    invalid.append({"phase": phase, "layer": layer, "ordinal": ordinal,
                                    "reason": "MISSING_OR_REVERSED_ENDPOINT"})
                    continue
                intervals.append({"phase": phase, "layer": layer, "ordinal": ordinal,
                    "stream_handle": stream, "start_tick": a, "end_tick": b,
                    "elapsed_us": (b - a) * 1000.0 / self.native.khz_value,
                    "operand_geometry": geometry})
            row = dict(slot["metadata"], record="sample_part", status="INVALID_PARTIAL" if invalid else "COMPLETE",
                invalid_count=len(invalid), clock_khz=self.native.khz_value,
                marker_nodes=2 * len(slot["keys"]), sample_slot=slot["index"],
                sampled_step=slot["step"], collected_on_step=self.step,
                dropped_busy_slots=self.dropped, hidden_size=self.hidden, num_hidden_layers=self.layers,
                clock_cohort=self.cohort, selected_layer=self.selected_layer,
                cohort_max_marker_nodes=2*self.max_intervals,
                clock_rate_qualification="QUERIED_RATE_ONLY_NOT_CALIBRATED",
                scope="per-source-call raw queried-rate stream intervals, nested/overlapping; no busy-time sum")
            # Keep each numeric journal record bounded; all parts are required.
            parts = max(1, (max(len(intervals), len(invalid)) + 31) // 32)
            for part in range(parts):
                self.emit(dict(row, part=part, parts=parts, interval_count=len(intervals),
                    intervals=intervals[part * 32:(part + 1) * 32],
                    invalid=invalid[part * 32:(part + 1) * 32]))
            slot["state"] = "free"

    def begin(self, key, metadata_factory):
        stream = self.device.current_stream()
        if self.replay_stream is not None and stream != self.replay_stream:
            raise RuntimeError("GLM53_PHASE_CLOCK_REPLAY_STREAM_CHANGED")
        self.replay_stream = stream
        self.step += 1
        self.poll()
        if self.step % self.every:
            return None
        if self.device.is_current_stream_capturing() or key not in self.captures:
            raise RuntimeError("GLM53_PHASE_CLOCK_REPLAY_KEY")
        slot = next((s for s in self.slots if s["state"] == "free"), None)
        if slot is None:
            self.dropped += 1
            self.emit({"record": "sample_dropped", "status": "INVALID_BUSY_SLOTS",
                "sampled_step": self.step, "rank": self.rank, "pid": os.getpid(),
                "host_select_monotonic_ns": time.monotonic_ns(), "dropped_busy_slots": self.dropped})
            return None
        slot.update(state="recording", stream=stream, keys=self.captures[key], step=self.step,
            metadata=dict(metadata_factory(), rank=self.rank, pid=os.getpid(),
                host_select_monotonic_ns=time.monotonic_ns(), sample_every=self.every,
                diagnostic="target_decode_graph_phase_clock", clock_cohort=self.cohort,
                selected_layer=self.selected_layer, module_flags=self.module_flags))
        self.native.checked("select", stream, slot["index"])
        self.emit(dict(slot["metadata"], record="sample_armed", sample_slot=slot["index"],
            sampled_step=self.step, expected_intervals=len(slot["keys"]), marker_nodes=2 * len(slot["keys"])))
        return slot

    def end(self, slot):
        if slot is None:
            return
        if self.device.current_stream() != slot["stream"]:
            raise RuntimeError("GLM53_PHASE_CLOCK_STREAM_CHANGED")
        self.native.checked("snapshot", slot["stream"], slot["index"])
        slot["metadata"]["host_snapshot_submit_monotonic_ns"] = time.monotonic_ns()
        slot["event"].record(slot["stream"])
        slot["state"] = "pending"


def phase(name):
    """A decorator that does nothing at all in the default configuration."""
    def decorate(fn):
        if not ENABLED:
            return fn
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            ctx = _active.get()
            if ctx is None:
                return fn(*args, **kwargs)
            clock, layer, counts = ctx
            # Exclusion precedes geometry, ordinals, registry and device calls.
            if name == "full_forward":
                selected = layer == -1
            elif name == "dense_compute":
                module = args[1] if len(args) > 1 else kwargs.get("layer")
                selected = layer == clock.selected_layer and id(module) in clock.linear_roles
            elif name == "routed_gemm":
                selected = clock.cohort == "moe" and layer == clock.selected_layer
            else:
                selected = name in clock.limits and layer == clock.selected_layer
            if not selected:
                return fn(*args, **kwargs)
            # Warmup calls do not reserve tags or add marker launches. Only
            # the actual captured path contributes to each shape's inventory.
            if not clock.device.is_current_stream_capturing():
                return fn(*args, **kwargs)
            label = name
            geometry = {}
            if name == "dense_compute":
                position = 1
                layer_object = args[position] if len(args) > position else kwargs.get("layer")
                label = clock.linear_roles.get(id(layer_object), name)
                weight = getattr(layer_object, "weight", None)
                x = args[position + 1] if len(args) > position + 1 else kwargs.get("x", kwargs.get("input_"))
                geometry["source_entry"] = fn.__qualname__
                if weight is not None:
                    geometry.update(weight_shape=[int(s) for s in weight.shape], weight_dtype=str(weight.dtype))
                if x is not None and hasattr(x, "shape"):
                    geometry.update(input_shape=[int(s) for s in x.shape], input_dtype=str(x.dtype))
            if name == "routed_gemm":
                # Exact installed invoke_fused_moe_kernel argument index12.
                down = kwargs.get("mul_routed_weight", args[12] if len(args) > 12 else None)
                if type(down) is not bool:
                    raise RuntimeError("GLM53_PHASE_CLOCK_ROUTED_ROLE")
                label = "routed_down" if down else "routed_gate_up"
                weight = kwargs.get("B", args[1] if len(args) > 1 else None)
                if weight is not None:
                    geometry.update(weight_shape=[int(s) for s in weight.shape], weight_dtype=str(weight.dtype))
            count_key = (layer, label)
            ordinal = counts.get(count_key, 0)
            if label not in clock.limits or ordinal >= clock.limits[label]:
                raise RuntimeError("GLM53_PHASE_CLOCK_COHORT_PHASE_CAPACITY")
            counts[count_key] = ordinal + 1
            stream = clock.device.current_stream()
            index = clock.marker_pair(label, layer, ordinal, stream, geometry)
            clock.native.checked("stamp", stream, index)
            try:
                return fn(*args, **kwargs)
            finally:
                if clock.device.current_stream() != stream:
                    raise RuntimeError("GLM53_PHASE_CLOCK_CALL_STREAM_CHANGED")
                clock.native.checked("stamp", stream, index + 1)
        return wrapped
    return decorate


def target_forward(fn):
    if not ENABLED:
        return fn
    measured = phase("full_forward")(fn)
    @functools.wraps(fn)
    def wrapped(self, *args, **kwargs):
        if _owner is None or self is not _owner.target or _owner.capturing is None:
            return fn(self, *args, **kwargs)
        token = _active.set((_owner, -1, {}))
        try:
            return measured(self, *args, **kwargs)
        finally:
            _active.reset(token)
    return wrapped


def layer_forward(fn):
    if not ENABLED:
        return fn
    @functools.wraps(fn)
    def wrapped(self, *args, **kwargs):
        ctx = _active.get()
        if (ctx is None or self.is_nextn or ctx[0].cohort == "whole"
            or self.layer_id != ctx[0].selected_layer):
            return fn(self, *args, **kwargs)
        token = _active.set((ctx[0], int(self.layer_id), ctx[2]))
        try:
            return fn(self, *args, **kwargs)
        finally:
            _active.reset(token)
    return wrapped


def make_phase_clock(runner):
    global _owner
    if not ENABLED:
        return None
    if COHORT not in COHORT_LIMITS:
        raise ValueError("GLM53_PHASE_CLOCK_COHORT")
    import torch
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend
    mr = runner.model_runner
    config = mr.model_config.hf_config
    config = getattr(config, "text_config", None) or config
    if (torch.version.hip is None or getattr(config, "model_type", None) != "glm5_next_text"
        or mr.is_draft_worker or not mr.spec_algorithm.is_none() or mr.ps.pp_size != 1 or mr.ps.tp_size != 4
        or int(config.hidden_size) != 4096 or int(config.num_hidden_layers) != 45 or int(config.hc_mult) != 4
        or sorted(runner.capture_bs) != [1,2,3,4] or runner.captured_req_width != 1
        or not runner.capture_forward_mode.is_decode()
        or not isinstance(runner.backend, FullCudaGraphBackend)
        or runner.enable_two_batch_overlap or runner.enable_pdmux
        or getattr(mr.server_args, "enable_torch_compile", False)
        or type(mr.model).__name__ != "Glm5NextForConditionalGeneration"):
        raise RuntimeError("GLM53_PHASE_CLOCK_UNSUPPORTED_RUNNER")
    layers = mr.model.model.layers
    if (len(layers) != 45 or layers[24].layer_id != 24 or not layers[24].is_linear_attn
        or layers[24].is_nextn or layers[23].layer_id != 23 or layers[23].is_linear_attn or layers[23].is_nextn
        or type(layers[24].mlp).__name__ != "DeepseekV2MoE"
        or layers[24].self_attn.local_num_heads != 16 or layers[24].self_attn.head_dim != 128
        or layers[24].self_attn.conv_size != 4):
        raise RuntimeError("GLM53_PHASE_CLOCK_TARGET_LAYER_LAYOUT")
    if _owner is not None:
        raise RuntimeError("GLM53_PHASE_CLOCK_DUPLICATE_TARGET")
    # No expected provider/output defaults: an unbound enabled arm refuses.
    expected_HIP = os.environ["SGLANG_GLM53_PHASE_CLOCK_HIP_ELF"]
    expected_HIP_sha256 = os.environ["SGLANG_GLM53_PHASE_CLOCK_HIP_ELF_SHA256"]
    identity_output_template = os.environ["SGLANG_GLM53_PHASE_CLOCK_IDENTITY_OUTPUT"]
    native = Native(os.environ["SGLANG_GLM53_PHASE_CLOCK_LIBRARY"])
    identity = resolved_HIP_identity(torch, native, expected_HIP, expected_HIP_sha256, mr.ps.tp_rank)
    identity_output = identity_output_path(identity, identity_output_template)
    clock = PhaseClock(runner.device_module, native, target=mr.model,
        rank=mr.ps.tp_rank, config=config,
        every=int(os.environ.get("SGLANG_GLM53_PHASE_CLOCK_EVERY", "64")))
    digest = persist_identity(identity, identity_output)
    original_emit = clock.emit
    def emit(row):
        original_emit(dict(row, birth=identity["birth"], boot=identity["boot"], startup_identity_sha256=digest))
    clock.emit = emit
    clock.emit(identity)
    _owner = clock
    return _owner
