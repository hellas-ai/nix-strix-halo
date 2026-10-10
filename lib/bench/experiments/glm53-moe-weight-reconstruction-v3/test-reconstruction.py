#!/usr/bin/env python3
"""Execute pinned installed loader bodies with CPU storage surrogates only."""
import argparse
import ast
import builtins
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import types

sys.dont_write_bytecode = True
_import = builtins.__import__
def cpu_only_import(name, *args, **kwargs):
    if name.split(".")[0] in {"torch", "triton", "hip", "pyhip", "pycuda"}:
        raise AssertionError("NATIVE_GPU_IMPORT_FORBIDDEN")
    return _import(name, *args, **kwargs)
builtins.__import__ = cpu_only_import
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("reconstruction", HERE / "reconstruct.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def fail(*a, **kw):
    raise AssertionError("FORBIDDEN_GPU_OR_UNSELECTED_TRANSFORM")


def method(path, name, namespace, cls=None):
    tree = ast.parse(path.read_text())
    parent = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls) if cls else tree
    fn = copy.deepcopy(next(n for n in parent.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name))
    fn.decorator_list = []
    fn.returns = None
    for n in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
        n.annotation = None
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), str(path), "exec"), namespace)
    return namespace[name]


class Buffer:
    """Lazy row labels; models actual narrow/copy layout, never allocates GPU."""
    def __init__(self, shape, label=None, dtype=None):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.label = label or (lambda indexes: None)
        self.copies = []
        self.data = self
    def dim(self):
        return len(self.shape)
    def narrow(self, dim, start, length):
        if dim < 0:
            dim += self.dim()
        assert 0 <= start <= start + length <= self.shape[dim]
        shape = list(self.shape)
        shape[dim] = length
        b = Buffer(shape, lambda indexes: self.label(tuple(v + start if i == dim else v for i, v in enumerate(indexes))), self.dtype)
        b.copies = self.copies
        b.target_start = start
        return b
    def copy_(self, source):
        assert self.shape == source.shape
        self.copies.append((getattr(self, "target_start", 0), self.shape, source.label))
        return self
    def __getitem__(self, expert):
        return Buffer(self.shape[1:], lambda indexes: self.label((expert,) + tuple(indexes)), self.dtype)


def source_checks(plan):
    root = R.source_root(plan["runtime"])
    assert R.source_pins(plan["runtime"]) == plan["source_pins"]
    torch = types.SimpleNamespace()
    for dtype in ("uint32", "float8_e4m3fn", "int8", "float32", "uint8", "bfloat16"):
        setattr(torch, dtype, dtype)
    torch.nn = types.SimpleNamespace(Parameter=lambda data, requires_grad=False: data)
    torch.empty = lambda *shape, dtype=None: Buffer(shape, dtype=dtype)
    torch.ones = torch.empty
    torch.cuda = types.SimpleNamespace(get_device_properties=fail, init=fail, set_device=fail)
    ns = {"torch": torch, "_is_hip": True, "_use_aiter": False, "_use_hip_int4": False,
          "get_parallel": lambda: types.SimpleNamespace(tp_size=4),
          "get_moe_padding_size": lambda x: 0,
          "set_weight_attrs": lambda param, attrs: [setattr(param, k, v) for k, v in attrs.items()]}
    sizes = method(root / "srt/layers/moe/utils.py", "get_moe_weight_sizes", ns)
    assert sizes(512, True, False, False) == (1024, 512, False)
    ns["get_moe_weight_sizes"] = sizes
    # Only the import named by the actual extracted method is provided.
    scale_enum = types.SimpleNamespace(BLOCK=types.SimpleNamespace(value="block"))
    m = types.ModuleType("sglang.srt.layers.moe.fused_moe_triton")
    m.FusedMoeWeightScaleSupported = scale_enum
    sys.modules[m.__name__] = m
    create = method(root / "srt/layers/quantization/fp8.py", "create_fp8_moe_weight_", ns, "Fp8MoEMethod")
    layer = types.SimpleNamespace(moe_runner_config=types.SimpleNamespace(is_gated=True))
    layer.register_parameter = lambda name, value: setattr(layer, name, value)
    config = types.SimpleNamespace(weight_block_size=[128, 128], activation_scheme="dynamic", is_checkpoint_fp8_serialized=True)
    create(layer, 288, 4096, 512, True, config, False, True, False, "bfloat16")
    assert layer.w13_weight.shape == (288, 1024, 4096) and layer.w13_weight.dtype == "float8_e4m3fn"
    assert layer.w13_weight_scale_inv.shape == (288, 8, 32) and layer.w13_weight_scale_inv.dtype == "float32"
    assert layer.w13_weight_scale_inv.quant_method == "block" and not layer.w13_weight_scale_inv.format_ue8m0
    # Real gfx-selection function, with an explicit CPU architecture surrogate.
    arch = {"_is_hip": True, "torch": types.SimpleNamespace(cuda=types.SimpleNamespace(
        get_device_properties=lambda device: types.SimpleNamespace(gcnArchName="gfx1151")))}
    fnuz = method(root / "kernels/ops/quantization/fp8_kernel.py", "is_fp8_fnuz", arch)
    assert fnuz() is False
    arch["torch"].cuda.get_device_properties = lambda device: types.SimpleNamespace(gcnArchName="gfx942")
    assert fnuz() is True
    # Actual post-load ordinary block-FP8 path: execute the entire method.
    dm = types.ModuleType("sglang.srt.layers.deep_gemm_wrapper")
    lm = types.ModuleType("sglang.srt.layers")
    lm.deep_gemm_wrapper = dm
    sys.modules[lm.__name__] = lm
    util = types.ModuleType("sglang.srt.model_loader.utils")
    util.should_deepgemm_weight_requant_ue8m0 = fail
    sys.modules[util.__name__] = util
    no_requant = method(root / "srt/layers/quantization/fp8_utils.py", "requant_block_scale_ue8m0_for_deepgemm",
        {"requant_weight_ue8m0_inplace": fail})
    calls = []
    def requant(*a, **kw):
        calls.append((a, kw))
        assert no_requant(*a, **kw) is False
    pns = {"_is_hip": True, "_use_aiter": False, "_is_fp8_fnuz": False, "_is_cpu": False,
          "_is_npu": False, "torch": torch, "requant_block_scale_ue8m0_for_deepgemm": requant,
          "get_moe_runner_backend": lambda: types.SimpleNamespace(is_triton=lambda: True),
          "get_moe_a2a_backend": lambda: types.SimpleNamespace(is_megamoe=lambda: False),
          "get_platform": fail}
    post = method(root / "srt/layers/quantization/fp8.py", "process_weights_after_loading_block_quant", pns, "Fp8MoEMethod")
    instance = types.SimpleNamespace(is_fp4_expert=False, use_mxfp8=False, convert_mxfp8_to_block=False, quant_config=config,
                                    is_deepgemm_moe_runner_backend_enabled=lambda: False)
    originals = (layer.w13_weight, layer.w13_weight_scale_inv, layer.w2_weight, layer.w2_weight_scale_inv)
    post(instance, layer)
    assert len(calls) == 2 and originals == (layer.w13_weight, layer.w13_weight_scale_inv, layer.w2_weight, layer.w2_weight_scale_inv)
    for args, kw in calls:
        assert args[2] == [128, 128] and kw["use_deepgemm_runner"] is False
    # Actual loading and mapping methods, including _weight_loader_impl.
    backend = types.SimpleNamespace(is_flashinfer_trtllm=lambda: False, is_flashinfer_trtllm_routed=lambda: False)
    Fp8MoEMethod = type("Fp8MoEMethod", (), {})
    ens = {"torch": torch, "_is_cpu": False, "_is_hip": True,
        "envs": types.SimpleNamespace(SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=types.SimpleNamespace(get=lambda: False)),
        "get_moe_runner_backend": lambda: backend, "Fp8MoEMethod": Fp8MoEMethod,
        "UnquantizedFusedMoEMethod": type("UnquantizedFusedMoEMethod", (), {}),
        "ModelOptNvFp4FusedMoEMethod": type("ModelOptNvFp4FusedMoEMethod", (), {}),
        "CompressedTensorsMxInt4MoE": type("CompressedTensorsMxInt4MoE", (), {}),
        "FusedMoeWeightScaleSupported": [types.SimpleNamespace(value="channel"), types.SimpleNamespace(value="group"), scale_enum.BLOCK]}
    ens["FusedMoeWeightScaleSupported"] = type("ScaleEnum", (), {"CHANNEL": types.SimpleNamespace(value="channel"), "GROUP": types.SimpleNamespace(value="group"), "BLOCK": scale_enum.BLOCK,
        "__iter__": lambda self: iter((self.CHANNEL, self.GROUP, self.BLOCK))})()
    maybe_copy = method(root / "srt/layers/moe/fused_moe_triton/layer.py", "_maybe_copy_weight_view_before_h2d", ens)
    sample = Buffer((512, 4096))
    assert maybe_copy(sample) is sample
    load = method(root / "srt/layers/moe/fused_moe_triton/layer.py", "_load_w13", ens, "FusedMoE")
    group_load = method(root / "srt/layers/moe/fused_moe_triton/layer.py", "_load_model_weight_or_group_weight_scale", ens, "FusedMoE")
    impl = method(root / "srt/layers/moe/fused_moe_triton/layer.py", "_weight_loader_impl", ens, "FusedMoE")
    map_expert = method(root / "srt/layers/moe/fused_moe_triton/layer.py", "_map_global_expert_id_to_local_expert_id", ens, "FusedMoE")
    # Actual runtime publishes trivial metadata even with EPLB off. Exercise
    # the non-None outer branch and actual physical-to-local loader method.
    ens["KTEPWrapperMethod"] = type("KTEPWrapperMethod", (), {})
    ens["get_global_expert_location_metadata"] = lambda: types.SimpleNamespace(
        logical_to_all_physical=lambda layer, expert, require_global: [expert])
    physical = method(root / "srt/layers/moe/fused_moe_triton/layer.py", "_weight_loader_physical", ens, "FusedMoE")
    outer_load = method(root / "srt/layers/moe/fused_moe_triton/layer.py", "weight_loader", ens, "FusedMoE")
    for rank in range(4):
        owner = types.SimpleNamespace(moe_tp_rank=rank, moe_tp_size=4, moe_runner_config=types.SimpleNamespace(is_gated=True),
             quant_method=Fp8MoEMethod(), quant_config=config, scheme=None, use_presharded_weights=False, use_padded_loading=False,
             use_triton_kernels=False, use_flashinfer_trtllm_moe=False,
             _expert_storage_rank=0, _num_local_routed=288, _has_fused_shared=False, num_local_experts=288, layer_id=3,
             _load_gguf_weight=lambda *a: False, _maybe_load_fp8_shared_expert_as_fp4=lambda **kw: False)
        owner._load_w13 = lambda **kw: load(owner, **kw)
        owner._load_model_weight_or_group_weight_scale = lambda **kw: group_load(owner, **kw)
        owner._weight_loader_impl = lambda **kw: impl(owner, **kw)
        owner._map_global_expert_id_to_local_expert_id = lambda e: map_expert(owner, e)
        owner._weight_loader_physical = lambda **kw: physical(owner, **kw)
        assert [map_expert(owner, e) for e in range(288)] == list(range(288))
        assert map_expert(owner, 288) == -1
        for scales in (False, True):
            dst = Buffer((288, 8, 32) if scales else (288, 1024, 4096))
            target = dst[17]
            # Retain expert destination copies through the same indexing contract.
            param = types.SimpleNamespace(quant_method="block")
            class Indexed:
                def __getitem__(self, expert):
                    assert expert == 17
                    return target
            param.data = Indexed()
            for projection, shard in (("gate", "w1"), ("up", "w3")):
                shape = (16, 32) if scales else (2048, 4096)
                src = Buffer(shape, lambda ix, p=projection: (p, *ix))
                outer_load(owner, param, src, "experts.w13_weight_scale_inv" if scales else "experts.w13_weight", shard, 17)
            half = 4 if scales else 512
            assert [x[0] for x in target.copies] == [0, half]
            for i, (start, shape, label) in enumerate(target.copies):
                assert shape == ((4, 32) if scales else (512, 4096))
                assert label((0, 0)) == (("gate", "up")[i], rank * half, 0)
                assert label((half - 1, shape[1] - 1)) == (("gate", "up")[i], (rank + 1) * half - 1, shape[1] - 1)
    mapping = method(root / "srt/layers/moe/fused_moe_triton/layer.py", "make_expert_params_mapping", {}, "FusedMoE")(None, "gate_proj", "down_proj", "up_proj", 288)
    assert len(mapping) == 864 and mapping[0] == ("experts.w13_", "experts.0.gate_proj.", 0, "w1")
    assert mapping[2] == ("experts.w13_", "experts.0.up_proj.", 0, "w3")
    for expert in (0, 17, 287):
        for projection in ("gate", "up"):
            name = R.key(3, expert, projection).replace("language_model.", "")
            hit = [m for m in mapping if m[1] in name]
            assert len(hit) == 1
            assert name.replace(hit[0][1], hit[0][0]) == "model.layers.3.mlp.experts.w13_weight"
    # Source predicates distinguish triton from triton_kernels, and group assignment
    # aliases MOE_TP to TP when the widths match. These exact pins guard the analysis.
    utils = (root / "srt/layers/moe/utils.py").read_text()
    assert 'return self.value == MoeRunnerBackend.TRITON_KERNELS.value' in utils
    ps = (root / "srt/distributed/parallel_state.py").read_text()
    assert 'if moe_tp_size == tensor_model_parallel_size:\n        _MOE_TP = _TP' in ps
    ctx = (root / "srt/runtime_context.py").read_text()
    assert '"moe_tp_size": tp_size // moe_ep_size // moe_dp_size' in ctx
    glm = (root / "srt/models/glm5_next.py").read_text()
    assert 'from sglang.srt.models.deepseek_v2 import DeepseekV2MoE as Glm5NextMoE' in glm
    assert 'name = name.replace("language_model.", "")' in glm
    enum = ast.parse((root / "srt/layers/moe/fused_moe_triton/layer.py").read_text())
    cls = next(n for n in enum.body if isinstance(n, ast.ClassDef) and n.name == "FusedMoeWeightScaleSupported")
    assert any(isinstance(n, ast.Assign) and n.targets[0].id == "BLOCK" and ast.literal_eval(n.value) == "block" for n in cls.body)
    # QuantInfo passes the same storage objects to Triton; no transpose/cast here.
    qns = {"getattr": getattr, "get_exec": lambda: types.SimpleNamespace(moe=types.SimpleNamespace(moe_runner_backend="triton")),
           "TritonMoeQuantInfo": lambda **kw: kw, "_is_hip": True}
    quant_info = method(root / "srt/layers/quantization/fp8.py", "get_triton_quant_info", qns, "Fp8MoEMethod")
    qowner = types.SimpleNamespace(block_quant=True, use_mxfp8=False, is_fp4_expert=False,
            weight_block_size=[128, 128], quant_config=config)
    info = quant_info(qowner, layer)
    assert info["w13_weight"] is layer.w13_weight and info["w13_scale"] is layer.w13_weight_scale_inv
    assert info["block_shape"] == [128, 128] and info["use_fp8_w8a8"] is True
    return {"actual_create_weights_layout": True, "actual_loader_all_four_tp_ranks_gate_and_scale": True,
        "actual_weight_loader_impl_weight_and_block_scale": True, "actual_ep1_identity_metadata_outer_and_physical_loader": True,
        "actual_mapping": True, "actual_copy_view_flag_off": True, "actual_triton_quant_info_identity": True,
        "actual_block_postload_noop": True, "actual_gfx_fnuz_predicate": True,
        "scope": "AST-extracted installed bodies; lazy CPU buffers and mocked nonselected backends, no torch import"}


def rejects(call, contains=None):
    try:
        call()
    except (ValueError, AssertionError, KeyError) as e:
        if contains is not None:
            assert contains in str(e), (contains, str(e))
        return
    raise AssertionError("NEGATIVE_ACCEPTED")


def negatives(plan):
    controls = []
    def bad(name, call, code=None):
        rejects(call, code)
        controls.append(name)
    model = Path("/models/GLM-5.3-Flash-FP8")
    for rank in (-1, 4, True):
        bad(f"rank_{rank}", lambda r=rank: R.reconstruct(model, plan, 3, r, [0]))
    for experts in ([], [1, 0], [0, 0], [288], [True], list(range(33))):
        bad(f"experts_{experts}", lambda e=experts: R.reconstruct(model, plan, 3, 0, e))
    for field, value in (("tp_size", 2), ("tp_size", 4.0), ("aiter", 0), ("runner_backend", "triton_kernels"), ("aiter", True),
                         ("expert_location_metadata", {}), ("load_up_first", True)):
        p = copy.deepcopy(plan); p["scope"][field] = value
        bad(f"scope_{field}_{type(value).__name__}", lambda p=p: R.validate(p, model), "PLAN_SCOPE")
    p = copy.deepcopy(plan); p["storage_order"].reverse()
    bad("gate_up_order", lambda: R.validate(p, model), "PLAN_LAYOUT")
    p = copy.deepcopy(plan); p["scale_strides"] = [256, 1, 8]
    bad("scale_transpose", lambda: R.validate(p, model), "PLAN_LAYOUT")
    p = copy.deepcopy(plan); p["source_pins"][R.FILES[0]] = "0" * 64
    bad("source_drift", lambda: R.validate(p, model), "SOURCE_DRIFT")
    rec = {"dtype": "F8_E4M3", "shape": [2048, 4096], "data_offsets": [0, 8388608]}
    for field, value in (("dtype", "F8_E4M3FNUZ"), ("shape", [4096, 2048]),
                         ("data_offsets", [-1, 8388607]), ("data_offsets", [0, 8388607]),
                         ("data_offsets", [True, 8388609])):
        r = dict(rec); r[field] = value
        bad(f"tensor_{field}_{value}", lambda r=r: R.tensor(r, False, 8388608))
    bad("duplicate_header_key", lambda: R.parse_json('{"x":1,"x":2}'), "DUPLICATE_JSON_KEY")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        name = "model-00001-of-00062.safetensors"
        (root / name).write_bytes(struct.pack("<Q", 1024) + b"{}")
        bad("truncated_header", lambda: R.header(root, name), "HEADER_TRUNCATED")
        bad("path_escape", lambda: R.header(root, "../model-00001-of-00062.safetensors"), "SHARD_NAME")
    return controls


def range_fixture(plan):
    """Actual-shaped local safetensors; all four rank outputs have known bytes."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        model = Path("/models/GLM-5.3-Flash-FP8")
        for name in ("config.json", "model.safetensors.index.json"):
            (root / name).write_bytes((model / name).read_bytes())
        index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
        names = [R.key(3, 0, p, s) for p in ("gate", "up") for s in (False, True)]
        assert len({index[n] for n in names}) == 1
        shard = index[names[0]]
        h, payload, offset, expected = {}, [], 0, {}
        for n in names:
            scales, up = n.endswith("_scale_inv"), ".up_proj." in n
            if scales:
                data = b"".join(struct.pack("<f", (100 if up else 0) + row + col / 64 + 1)
                                for row in range(16) for col in range(32))
            else:
                # Preserve all 256 FN byte codes, including negative zero/NaNs.
                data = b"".join(bytes([(row + (127 if up else 0)) % 256]) * 4096 for row in range(2048))
            h[n] = {"dtype": "F32" if scales else "F8_E4M3", "shape": [16, 32] if scales else [2048, 4096],
                    "data_offsets": [offset, offset + len(data)]}
            offset += len(data); payload.append(data); expected[n] = data
        raw = R.dumps(h).encode()
        path = root / shard
        path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(payload))
        p = copy.deepcopy(plan)
        p["shards"][shard] = R.header(root, shard)[1]
        for rank in range(4):
            w, s, receipt = R.reconstruct(root, p, 3, rank, [0])
            gate = expected[names[0]][rank * 2097152:(rank + 1) * 2097152]
            up = expected[names[2]][rank * 2097152:(rank + 1) * 2097152]
            gs = expected[names[1]][rank * 512:(rank + 1) * 512]
            us = expected[names[3]][rank * 512:(rank + 1) * 512]
            assert w == gate + up and s == gs + us
            assert receipt["payload_bytes_read"] == 4195328
        # Mutated same-sized header cannot pass the expected header identity.
        changed = bytearray(path.read_bytes()); changed[30] ^= 1
        path.write_bytes(changed)
        rejects(lambda: R.reconstruct(root, p, 3, 0, [0]))
        # Restore and alter a finite scale into NaN: payload remains unhashed until
        # read, but the read's finite-scale check must refuse it.
        path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(payload))
        with path.open("r+b") as file:
            file.seek(8 + len(raw) + h[names[1]]["data_offsets"][0])
            file.write(struct.pack("<f", float("nan")))
        rejects(lambda: R.reconstruct(root, p, 3, 0, [0]), "SCALE_NONFINITE")
    return {"actual_shapes_all_four_ranks": True, "all_fn_byte_codes_preserved": True,
            "header_corruption_refused": True, "nonfinite_scale_refused": True,
            "scope": "synthetic payloads under exact real model/index metadata; no numerical comparison"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=HERE / "observer-plan.json")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    plan = R.parse_json(a.plan.read_bytes())
    checks = source_checks(plan)
    controls = negatives(plan)
    ranges = range_fixture(plan)
    receipt = {"schema": "GLM53_MOE_WEIGHT_RECONSTRUCTION_CPU_V2", "status": "PASS_SOURCE_CPU",
        "plan_sha256": R.sha(a.plan.read_bytes()), "source_pins": plan["source_pins"],
        "scripts": {n: R.sha((HERE / n).read_bytes()) for n in ("reconstruct.py", "test-reconstruction.py")},
        "python": {"path": sys.executable, "sha256": R.sha(Path(sys.executable).read_bytes())},
        "source_checks": checks, "negative_controls": controls, "range_fixture": ranges,
        "gpu_initialized": False, "native_gpu_imports_forbidden": True, "checkpoint_payload_read": False,
        "live_weight_attested": False, "numerical_equivalence_attested": False}
    text = R.dumps(receipt)
    if a.out:
        with a.out.open("x") as f:
            f.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
