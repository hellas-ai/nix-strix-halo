#!/usr/bin/env python3
"""CPU-only checkpoint-range reconstruction; not a live-weight attestation."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys

sys.dont_write_bytecode = True
SCHEMA = "GLM53_MOE_GATE_UP_RECONSTRUCTION_V2"
LAYERS = (3, 24, 44)
MAX_EXPERTS = 32  # C4 * top_k8, per selected layer/step.
FILES = (
    "srt/layers/quantization/fp8.py",
    "srt/layers/quantization/fp8_utils.py",
    "srt/layers/moe/fused_moe_triton/layer.py",
    "srt/layers/moe/utils.py",
    "srt/models/glm5_next.py",
    "srt/models/deepseek_v2.py",
    "srt/runtime_context.py",
    "srt/distributed/parallel_state.py",
    "srt/layers/moe/moe_runner/triton_utils/fused_moe.py",
    "kernels/ops/moe/fused_moe_triton_kernels.py",
    "kernels/ops/quantization/fp8_kernel.py",
)
SCOPE = {
    "architecture": "gfx1151", "tp_size": 4, "moe_tp_size": 4,
    "moe_ep_size": 1, "moe_dp_size": 1, "runner_backend": "triton",
    "aiter": False, "hip_int4": False, "fp4": False, "mxfp8": False,
    "deepgemm": False, "triton_kernels": False, "presharded": False,
    "is_transposed": False, "padded_loading": False, "load_up_first": False,
    "expert_location_mapping": "TRIVIAL_IDENTITY_SOURCE_CONTRACT", "expert_storage_rank": 0,
    "num_local_routed": 288, "fused_shared_experts": 0,
    "parameter_offload": False, "online_reload": "UNATTESTED",
    "loaded_object_state": "UNATTESTED",
}
SCOPE_PROVENANCE = {
    **{key: "CAPTURED" for key in ("architecture", "tp_size", "moe_ep_size", "moe_dp_size")},
    "runner_backend": "OBSERVED_CONFIG", "aiter": "OBSERVED_ENV",
    **{key: "SOURCE_CONFIG_DERIVED" for key in (
        "moe_tp_size", "hip_int4", "fp4", "mxfp8", "deepgemm", "triton_kernels",
        "presharded", "is_transposed", "padded_loading", "load_up_first",
        "expert_location_mapping", "expert_storage_rank", "num_local_routed",
        "fused_shared_experts", "parameter_offload")},
    "online_reload": "UNATTESTED", "loaded_object_state": "UNATTESTED",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dumps(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def integer(value, lo, hi):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError("INTEGER_DOMAIN")
    return value


def exact(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(exact(value[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(value) == len(expected) and all(exact(a, b) for a, b in zip(value, expected))
    return value == expected


def parse_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("DUPLICATE_JSON_KEY")
            result[key] = value
        return result
    return json.loads(data, object_pairs_hook=pairs)


def source_root(runtime):
    return Path(runtime) / "lib/python3.13/site-packages/sglang"


def source_pins(runtime):
    root = source_root(runtime)
    return {name: sha((root / name).read_bytes()) for name in FILES}


def shard_path(model, name):
    if not isinstance(name, str) or not re.fullmatch(r"model-\d{5}-of-00062\.safetensors", name):
        raise ValueError("SHARD_NAME")
    path = Path(model) / name
    if path.is_symlink() or not path.is_file():
        raise ValueError("SHARD_FILE")
    return path


def header(model, name):
    path = shard_path(model, name)
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("HEADER_PREFIX")
        length = integer(struct.unpack("<Q", prefix)[0], 2, 16 * 1024 * 1024)
        data = stream.read(length)
        if len(data) != length:
            raise ValueError("HEADER_TRUNCATED")
    size = path.stat().st_size
    if 8 + length >= size:
        raise ValueError("HEADER_FILE_BOUND")
    obj = parse_json(data)
    if not isinstance(obj, dict):
        raise ValueError("HEADER_TYPE")
    return obj, {"sha256": sha(prefix + data), "header_bytes": length,
                 "data_start": 8 + length, "file_bytes": size}


def key(layer, expert, projection, scales=False):
    return (f"model.language_model.layers.{layer}.mlp.experts.{expert}."
            f"{projection}_proj.weight" + ("_scale_inv" if scales else ""))


def tensor(record, scales, data_bytes):
    dtype, shape, element = ("F32", [16, 32], 4) if scales else ("F8_E4M3", [2048, 4096], 1)
    if not isinstance(record, dict) or set(record) != {"dtype", "shape", "data_offsets"}:
        raise ValueError("TENSOR_SCHEMA")
    if record["dtype"] != dtype or record["shape"] != shape:
        raise ValueError("TENSOR_DTYPE_SHAPE")
    if not isinstance(record["shape"], list) or any(type(x) is not int for x in record["shape"]):
        raise ValueError("TENSOR_SHAPE_INTEGER")
    offsets = record["data_offsets"]
    if not isinstance(offsets, list) or len(offsets) != 2:
        raise ValueError("TENSOR_OFFSETS")
    begin, end = [integer(x, 0, data_bytes) for x in offsets]
    if end - begin != math.prod(shape) * element:
        raise ValueError("TENSOR_RANGE_SIZE")
    return begin, end, shape, element


def model_metadata(model):
    model = Path(model)
    cb = (model / "config.json").read_bytes()
    ib = (model / "model.safetensors.index.json").read_bytes()
    c, idx = parse_json(cb), parse_json(ib)
    t, q = c["text_config"], c["quantization_config"]
    expected = {"hidden_size": 4096, "moe_intermediate_size": 2048,
                "n_routed_experts": 288, "num_hidden_layers": 45,
                "first_k_dense_replace": 3}
    if any(type(t.get(k)) is not int or t[k] != v for k, v in expected.items()):
        raise ValueError("MODEL_GEOMETRY")
    if any(q.get(k) != v for k, v in {"quant_method": "fp8", "fmt": "e4m3",
              "activation_scheme": "dynamic", "weight_block_size": [128, 128]}.items()):
        raise ValueError("MODEL_QUANTIZATION")
    return {"config_sha256": sha(cb), "index_sha256": sha(ib),
            "geometry": expected, "quantization": {k: q[k] for k in
                ("quant_method", "fmt", "activation_scheme", "weight_block_size")}}, idx["weight_map"]


def build_plan(runtime, model):
    metadata, index = model_metadata(model)
    names = sorted({index[key(l, e, p, s)] for l in LAYERS
                    for e in range(288) for p in ("gate", "up") for s in (False, True)})
    headers = {name: header(model, name) for name in names}
    # Check every intended expert, not just the selected expert0 examples.
    for l in LAYERS:
        for e in range(288):
            intervals = {}
            for p in ("gate", "up"):
                for scales in (False, True):
                    k = key(l, e, p, scales)
                    h, pin = headers[index[k]]
                    a, b, _, _ = tensor(h[k], scales, pin["file_bytes"] - pin["data_start"])
                    for old_a, old_b in intervals.setdefault(index[k], []):
                        if a < old_b and old_a < b:
                            raise ValueError("GATE_UP_TENSOR_ALIAS")
                    intervals[index[k]].append((a, b))
    return {"schema": SCHEMA, "runtime": str(Path(runtime)),
            "source_pins": source_pins(runtime), "checkpoint": metadata,
            "shards": {n: p for n, (_, p) in headers.items()}, "scope": SCOPE,
            "layers": list(LAYERS), "max_selected_experts": MAX_EXPERTS,
            "storage_order": ["gate_tp_rows", "up_tp_rows"],
            "weight_shape_per_expert": [1024, 4096], "scale_shape_per_expert": [8, 32],
            "weight_strides": [4194304, 4096, 1], "scale_strides": [256, 32, 1],
            "provenance_limits": ["source-selected transform contract, not runtime flag readback",
               "header/index identity and selected payload hashes; whole shard payload not hashed",
               "loaded weights and numerical equivalence require captured-C bitwise replay"]}


def validate(plan, model, runtime=None):
    if plan.get("schema") != SCHEMA or not exact(plan.get("scope"), SCOPE):
        raise ValueError("PLAN_SCOPE")
    runtime = runtime or plan["runtime"]
    if source_pins(runtime) != plan["source_pins"]:
        raise ValueError("SOURCE_DRIFT")
    metadata, index = model_metadata(model)
    if metadata != plan["checkpoint"]:
        raise ValueError("CHECKPOINT_METADATA_DRIFT")
    if plan["layers"] != list(LAYERS) or plan["storage_order"] != ["gate_tp_rows", "up_tp_rows"]:
        raise ValueError("PLAN_LAYOUT")
    if not exact([plan["weight_shape_per_expert"], plan["scale_shape_per_expert"],
        plan["weight_strides"], plan["scale_strides"], plan["max_selected_experts"]],
            [[1024, 4096], [8, 32], [4194304, 4096, 1], [256, 32, 1], MAX_EXPERTS]):
        raise ValueError("PLAN_LAYOUT")
    expected_names = {index[key(l, e, p, s)] for l in LAYERS
                      for e in range(288) for p in ("gate", "up") for s in (False, True)}
    if set(plan["shards"]) != expected_names:
        raise ValueError("SHARD_INVENTORY")
    return index


def reconstruct(model, plan, layer, rank, experts, runtime=None):
    integer(layer, 0, 44)
    integer(rank, 0, 3)
    if layer not in LAYERS or not isinstance(experts, list) or not 1 <= len(experts) <= MAX_EXPERTS:
        raise ValueError("SELECTION")
    if any(type(e) is not int or not 0 <= e < 288 for e in experts) or experts != sorted(set(experts)):
        raise ValueError("EXPERT_ORDER")
    index = validate(plan, model, runtime)
    cache, ranges, weights, scales_out = {}, [], [], []
    for expert in experts:
        parts = {False: [], True: []}
        for projection in ("gate", "up"):
            for scales in (False, True):
                k = key(layer, expert, projection, scales)
                name = index[k]
                if name not in cache:
                    cache[name] = header(model, name)
                hd, pin = cache[name]
                if pin != plan["shards"][name]:
                    raise ValueError("SHARD_HEADER_DRIFT")
                a, _, shape, element = tensor(hd[k], scales, pin["file_bytes"] - pin["data_start"])
                rows = shape[0] // 4
                offset = pin["data_start"] + a + rank * rows * shape[1] * element
                count = rows * shape[1] * element
                fd = os.open(shard_path(model, name), os.O_RDONLY)
                try:
                    if os.fstat(fd).st_size != pin["file_bytes"]:
                        raise ValueError("SHARD_SIZE_DRIFT")
                    data = os.pread(fd, count, offset)
                finally:
                    os.close(fd)
                if len(data) != count:
                    raise ValueError("PAYLOAD_TRUNCATED")
                if scales and not all(math.isfinite(x[0]) for x in struct.iter_unpack("<f", data)):
                    raise ValueError("SCALE_NONFINITE")
                parts[scales].append(data)
                ranges.append({"tensor": k, "shard": name, "header_sha256": pin["sha256"],
                   "absolute_offset": offset, "bytes": count, "source_rows": [rank * rows, (rank + 1) * rows],
                   "output_half": projection, "sha256": sha(data)})
        weights.extend(parts[False])
        scales_out.extend(parts[True])
    w, s = b"".join(weights), b"".join(scales_out)
    receipt = {"schema": SCHEMA, "status": "CHECKPOINT_RANGES_RECONSTRUCTED",
       "layer": layer, "rank": rank, "tp_size": 4, "expert_ids": experts,
       "weight": {"dtype": "F8_E4M3", "shape": [len(experts), 1024, 4096],
                  "strides": [4194304, 4096, 1], "bytes": len(w), "sha256": sha(w)},
       "scales": {"dtype": "F32_LE", "shape": [len(experts), 8, 32],
                  "strides": [256, 32, 1], "bytes": len(s), "sha256": sha(s)},
       "ranges": ranges, "payload_bytes_read": len(w) + len(s),
       "live_weight_attested": False, "numerical_equivalence_attested": False}
    return w, s, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--model", type=Path, default=Path("/models/GLM-5.3-Flash-FP8"))
    parser.add_argument("--layer", type=int, choices=LAYERS, required=True)
    parser.add_argument("--rank", type=int, choices=range(4), required=True)
    parser.add_argument("--experts", required=True, help="sorted, unique decimal expert IDs; max32")
    parser.add_argument("--out", type=Path, help="fresh directory; otherwise print only selected-range receipt")
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    if sha(raw) != args.plan_sha256:
        raise ValueError("PLAN_HASH")
    if not re.fullmatch(r"\d+(,\d+)*", args.experts):
        raise ValueError("EXPERT_SYNTAX")
    if args.out is not None and args.out.exists():
        raise ValueError("OUTPUT_EXISTS")
    w, s, receipt = reconstruct(args.model, parse_json(raw), args.layer, args.rank,
                                 [int(e) for e in args.experts.split(",")])
    receipt["plan_sha256"] = sha(raw)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "w13.fp8.bin").write_bytes(w)
        (args.out / "w13.scales.f32le.bin").write_bytes(s)
        (args.out / "receipt.json").write_text(dumps(receipt))
    else:
        print(dumps(receipt), end="")


if __name__ == "__main__":
    main()
