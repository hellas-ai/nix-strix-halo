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
import json
import logging
import os
import time

ENABLED = os.environ.get("SGLANG_GLM53_PHASE_CLOCK", "0") == "1"
_active = contextvars.ContextVar("glm53_phase_clock", default=None)
_owner = None
logger = logging.getLogger(__name__)
MARKERS = 4096
SLOTS = 4


class Native:
    def __init__(self, path):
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
        self.linear_roles = {}
        for layer in target.model.layers:
            for name in ("qkv_proj", "b_proj", "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj",
                         "fused_qkvbfg_a_proj", "fused_fg_b_proj", "q_a_proj", "q_b_proj",
                         "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"):
                module = getattr(layer.self_attn, name, None)
                if module is None:
                    continue
                if layer.is_linear_attn:
                    label = "kda_output_projection" if name == "o_proj" else "kda_projection_leaf"
                else:
                    label = "mla_output_projection" if name == "o_proj" else "mla_projection_leaf"
                self.linear_roles[id(module)] = label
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
            self.captures[key] = tuple((tag, observed[tag]) for tag in sorted(observed))
        finally:
            self.capturing = None

    def marker_pair(self, phase, layer, ordinal, stream, geometry=None):
        key = (phase, layer, ordinal, int(stream.cuda_stream))
        if key not in self.pairs:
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
                scope="per-source-call stream intervals, nested/overlapping; no busy-time sum")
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
                diagnostic="target_decode_graph_phase_clock"))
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
            # Warmup calls do not reserve tags or add marker launches. Only
            # the actual captured path contributes to each shape's inventory.
            if not clock.device.is_current_stream_capturing():
                return fn(*args, **kwargs)
            label = name
            geometry = {}
            if name in ("dense_projection", "dense_compute"):
                position = 1 if name == "dense_compute" else 0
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
            if name.startswith("collective_"):
                position = 2 if name in ("collective_reduce_scatter_tensor", "collective_all_gather_into_tensor") else 1
                tensor = args[position] if len(args) > position else kwargs.get("input_", kwargs.get("input"))
                if args[0].world_size == 1 or (tensor is not None and getattr(tensor, "is_cpu", False)):
                    return fn(*args, **kwargs)
                geometry["group_world_size"] = int(args[0].world_size)
                if tensor is not None and hasattr(tensor, "numel"):
                    geometry.update(captured_input_shape=[int(s) for s in tensor.shape],
                        captured_input_dtype=str(tensor.dtype), captured_input_bytes=int(tensor.numel() * tensor.element_size()))
            count_key = (layer, label)
            ordinal = counts.get(count_key, 0)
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
        if ctx is None or self.is_nextn:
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
    import torch
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend
    mr = runner.model_runner
    config = mr.model_config.hf_config
    config = getattr(config, "text_config", None) or config
    if (torch.version.hip is None or getattr(config, "model_type", None) != "glm5_next_text"
        or mr.is_draft_worker or not mr.spec_algorithm.is_none() or mr.ps.pp_size != 1
        or not isinstance(runner.backend, FullCudaGraphBackend)
        or runner.enable_two_batch_overlap or runner.enable_pdmux
        or getattr(mr.server_args, "enable_torch_compile", False)
        or type(mr.model).__name__ != "Glm5NextForConditionalGeneration"):
        raise RuntimeError("GLM53_PHASE_CLOCK_UNSUPPORTED_RUNNER")
    if _owner is not None:
        raise RuntimeError("GLM53_PHASE_CLOCK_DUPLICATE_TARGET")
    _owner = PhaseClock(runner.device_module,
        Native(os.environ["SGLANG_GLM53_PHASE_CLOCK_LIBRARY"]), target=mr.model,
        rank=mr.ps.tp_rank, config=config,
        every=int(os.environ.get("SGLANG_GLM53_PHASE_CLOCK_EVERY", "64")))
    return _owner
