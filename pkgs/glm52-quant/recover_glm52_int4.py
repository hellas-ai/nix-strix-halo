#!/usr/bin/env python3
"""Resume and validate the GLM-5.2 FP8 -> routed-expert INT4 conversion.

The custom checkpoint stores routed experts for transformer layers 3..77 as
six normalized NPY arrays per layer. Every other source tensor, including the
layer-78 MTP module, remains in a same-named passthrough safetensors shard.

Subset shards are written directly from safetensors payload ranges. This keeps
the tensor bytes identical to the source without materializing multi-GiB
shards in RAM.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from safetensors import safe_open


EXPERT_RE = re.compile(
    r"^model\.layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<expert>\d+)\."
    r"(?P<projection>down_proj|gate_proj|up_proj)\."
    r"(?P<kind>weight|weight_scale_inv)$"
)
INT4_ARRAYS = (
    "w1_packed",
    "w1_scale",
    "w1_zero",
    "w2_packed",
    "w2_scale",
    "w2_zero",
)


@dataclass(frozen=True)
class SafeTensorHeader:
    path: Path
    header_length: int
    data_start: int
    data_size: int
    trailing_bytes: int
    tensors: dict[str, dict[str, Any]]
    metadata: dict[str, str] | None


@dataclass(frozen=True)
class RoleMap:
    source_weight_map: dict[str, str]
    quantized_source: frozenset[str]
    passthrough: frozenset[str]
    by_shard: dict[str, frozenset[str]]
    quantized_layers: tuple[int, ...]


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def read_header(
    path: Path, *, allow_trailing_bytes: bool = False
) -> SafeTensorHeader:
    file_size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: truncated safetensors length prefix")
        header_length = struct.unpack("<Q", prefix)[0]
        if header_length > file_size - 8:
            raise ValueError(
                f"{path}: header length {header_length} exceeds file size {file_size}"
            )
        raw_header = stream.read(header_length)
    try:
        document = json.loads(raw_header)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path}: invalid safetensors header: {error}") from error
    if not isinstance(document, dict):
        raise ValueError(f"{path}: safetensors header is not an object")

    metadata = document.pop("__metadata__", None)
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError(f"{path}: invalid __metadata__")
    tensors: dict[str, dict[str, Any]] = {}
    data_size = file_size - 8 - header_length
    intervals: list[tuple[int, int, str]] = []
    for name, descriptor in document.items():
        if not isinstance(descriptor, dict):
            raise ValueError(f"{path}: invalid descriptor for {name}")
        offsets = descriptor.get("data_offsets")
        shape = descriptor.get("shape")
        dtype = descriptor.get("dtype")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(value, int) for value in offsets)
            or not isinstance(shape, list)
            or not all(isinstance(value, int) and value >= 0 for value in shape)
            or not isinstance(dtype, str)
        ):
            raise ValueError(f"{path}: invalid descriptor fields for {name}")
        begin, end = offsets
        if begin < 0 or end < begin or end > data_size:
            raise ValueError(
                f"{path}: invalid data offsets {offsets} for {name}; "
                f"payload size is {data_size}"
            )
        normalized = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [begin, end],
        }
        tensors[name] = normalized
        intervals.append((begin, end, name))

    cursor = 0
    for begin, end, name in sorted(intervals):
        if begin != cursor:
            raise ValueError(
                f"{path}: payload is not contiguous before {name}: "
                f"expected offset {cursor}, found {begin}"
            )
        cursor = end
    trailing_bytes = data_size - cursor
    if trailing_bytes and not allow_trailing_bytes:
        raise ValueError(
            f"{path}: tensor payload ends at {cursor}, file payload is {data_size}"
        )
    return SafeTensorHeader(
        path=path,
        header_length=header_length,
        data_start=8 + header_length,
        data_size=data_size,
        trailing_bytes=trailing_bytes,
        tensors=tensors,
        metadata=metadata,
    )


def tensor_length(descriptor: dict[str, Any]) -> int:
    begin, end = descriptor["data_offsets"]
    return end - begin


def derive_roles(source_dir: Path, output_dir: Path) -> RoleMap:
    config = load_json(source_dir / "config.json")
    source_index = load_json(source_dir / "model.safetensors.index.json")
    manifest = load_json(output_dir / "manifest.json")

    num_hidden_layers = int(config["num_hidden_layers"])
    dense_layers = int(config["first_k_dense_replace"])
    num_nextn = int(config.get("num_nextn_predict_layers", 0))
    expert_count = int(config["n_routed_experts"])
    layer_types = config.get("mlp_layer_types")
    if not isinstance(layer_types, list) or len(layer_types) != num_hidden_layers:
        raise ValueError(
            "config mlp_layer_types does not match num_hidden_layers"
        )
    quantized_layers = tuple(
        layer
        for layer in range(num_hidden_layers)
        if layer >= dense_layers and layer_types[layer] == "sparse"
    )
    manifest_layers = tuple(int(layer) for layer in manifest["layers"])
    if quantized_layers != manifest_layers:
        raise ValueError(
            f"derived quantized layers {quantized_layers} do not match "
            f"manifest layers {manifest_layers}"
        )
    if num_nextn != 1 or manifest.get("mtp", {}).get("namespace") != (
        f"model.layers.{num_hidden_layers}"
    ):
        raise ValueError(
            "MTP policy is missing or inconsistent; refusing to guess layer roles"
        )

    weight_map = source_index.get("weight_map")
    if not isinstance(weight_map, dict) or not all(
        isinstance(name, str) and isinstance(shard, str)
        for name, shard in weight_map.items()
    ):
        raise ValueError("source model.safetensors.index.json has invalid weight_map")

    expected_role_counts: dict[tuple[int, int], set[tuple[str, str]]] = defaultdict(set)
    quantized_source: set[str] = set()
    quantized_layer_set = set(quantized_layers)
    for name in weight_map:
        match = EXPERT_RE.fullmatch(name)
        if match is None:
            continue
        layer = int(match.group("layer"))
        if layer not in quantized_layer_set:
            continue
        expert = int(match.group("expert"))
        if expert < 0 or expert >= expert_count:
            raise ValueError(f"out-of-range expert in source tensor {name}")
        expected_role_counts[layer, expert].add(
            (match.group("projection"), match.group("kind"))
        )
        quantized_source.add(name)

    expected_roles = {
        (projection, kind)
        for projection in ("down_proj", "gate_proj", "up_proj")
        for kind in ("weight", "weight_scale_inv")
    }
    for layer in quantized_layers:
        for expert in range(expert_count):
            roles = expected_role_counts.get((layer, expert), set())
            if roles != expected_roles:
                missing = sorted(expected_roles - roles)
                extra = sorted(roles - expected_roles)
                raise ValueError(
                    f"source layer {layer} expert {expert} role mismatch: "
                    f"missing={missing}, extra={extra}"
                )

    passthrough = set(weight_map) - quantized_source
    all_shards = set(weight_map.values())
    by_shard: dict[str, set[str]] = {
        shard: set() for shard in all_shards
    }
    for name in passthrough:
        by_shard[weight_map[name]].add(name)

    return RoleMap(
        source_weight_map=dict(weight_map),
        quantized_source=frozenset(quantized_source),
        passthrough=frozenset(passthrough),
        by_shard={
            shard: frozenset(names) for shard, names in by_shard.items()
        },
        quantized_layers=quantized_layers,
    )


def descriptors_match(
    source: SafeTensorHeader,
    output: SafeTensorHeader,
    expected_names: frozenset[str],
) -> tuple[bool, str]:
    actual_names = frozenset(output.tensors)
    if actual_names != expected_names:
        missing = sorted(expected_names - actual_names)
        extra = sorted(actual_names - expected_names)
        return False, f"missing={missing[:5]}, extra={extra[:5]}"
    for name in expected_names:
        source_desc = source.tensors.get(name)
        output_desc = output.tensors[name]
        if source_desc is None:
            return False, f"{name} is absent from source shard"
        for field in ("dtype", "shape"):
            if source_desc[field] != output_desc[field]:
                return (
                    False,
                    f"{name} {field}: source={source_desc[field]}, "
                    f"output={output_desc[field]}",
                )
        if tensor_length(source_desc) != tensor_length(output_desc):
            return False, f"{name}: payload length differs"
    return True, "complete"


def compare_payloads(
    source: SafeTensorHeader,
    output: SafeTensorHeader,
    names: Iterable[str],
    chunk_size: int = 16 * 1024 * 1024,
) -> tuple[bool, str]:
    source_fd = os.open(source.path, os.O_RDONLY)
    output_fd = os.open(output.path, os.O_RDONLY)
    try:
        for name in sorted(names):
            source_begin, source_end = source.tensors[name]["data_offsets"]
            output_begin, output_end = output.tensors[name]["data_offsets"]
            length = source_end - source_begin
            if output_end - output_begin != length:
                return False, f"{name}: payload length differs"
            position = 0
            while position < length:
                amount = min(chunk_size, length - position)
                source_data = os.pread(
                    source_fd,
                    amount,
                    source.data_start + source_begin + position,
                )
                output_data = os.pread(
                    output_fd,
                    amount,
                    output.data_start + output_begin + position,
                )
                if source_data != output_data:
                    return False, f"{name}: payload bytes differ at +{position}"
                if len(source_data) != amount or len(output_data) != amount:
                    return False, f"{name}: truncated payload at +{position}"
                position += amount
    finally:
        os.close(source_fd)
        os.close(output_fd)
    return True, "byte-identical"


def encode_subset_header(
    source: SafeTensorHeader, names: frozenset[str]
) -> tuple[bytes, list[tuple[str, int, int]]]:
    ordered = sorted(
        names, key=lambda name: source.tensors[name]["data_offsets"][0]
    )
    document: dict[str, Any] = {}
    cursor = 0
    copies: list[tuple[str, int, int]] = []
    for name in ordered:
        source_desc = source.tensors[name]
        source_begin, source_end = source_desc["data_offsets"]
        length = source_end - source_begin
        document[name] = {
            "dtype": source_desc["dtype"],
            "shape": source_desc["shape"],
            "data_offsets": [cursor, cursor + length],
        }
        copies.append((name, source_begin, length))
        cursor += length
    if source.metadata is not None:
        document["__metadata__"] = source.metadata
    encoded = json.dumps(
        document, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    return encoded, copies


def copy_range(
    source_fd: int,
    output_fd: int,
    source_offset: int,
    length: int,
) -> None:
    remaining = length
    offset = source_offset
    while remaining:
        try:
            copied = os.sendfile(output_fd, source_fd, offset, remaining)
        except OSError:
            amount = min(16 * 1024 * 1024, remaining)
            data = os.pread(source_fd, amount, offset)
            if not data:
                copied = 0
            else:
                view = memoryview(data)
                copied = 0
                while copied < len(view):
                    copied += os.write(output_fd, view[copied:])
        if copied <= 0:
            raise OSError(
                f"short copy at source offset {offset}, {remaining} bytes remain"
            )
        offset += copied
        remaining -= copied


def write_subset(
    source: SafeTensorHeader,
    output_path: Path,
    names: frozenset[str],
) -> None:
    encoded_header, copies = encode_subset_header(source, names)
    temporary = output_path.with_name(f".{output_path.name}.recovering")
    source_fd = os.open(source.path, os.O_RDONLY)
    output_fd = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
        0o644,
    )
    try:
        os.write(output_fd, struct.pack("<Q", len(encoded_header)))
        os.write(output_fd, encoded_header)
        for _, source_begin, length in copies:
            copy_range(
                source_fd,
                output_fd,
                source.data_start + source_begin,
                length,
            )
        os.fsync(output_fd)
    finally:
        os.close(source_fd)
        os.close(output_fd)
    os.replace(temporary, output_path)
    directory_fd = os.open(output_path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    encoded = (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    try:
        if path.read_bytes() == encoded:
            return
    except FileNotFoundError:
        pass
    temporary = path.with_name(f".{path.name}.recovering")
    with temporary.open("wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def expected_indexes(
    source_dir: Path,
    output_dir: Path,
    roles: RoleMap,
) -> tuple[dict[str, Any], dict[str, Any]]:
    passthrough_map = {
        name: f"passthrough/{roles.source_weight_map[name]}"
        for name in sorted(roles.passthrough)
    }
    total_size = 0
    for shard, names in sorted(roles.by_shard.items()):
        header = read_header(source_dir / shard, allow_trailing_bytes=True)
        total_size += sum(tensor_length(header.tensors[name]) for name in names)
    safetensors_index = {
        "metadata": {"total_size": total_size},
        "weight_map": passthrough_map,
    }

    int4_map = {
        f"model.layers.{layer}.mlp.experts.{array_name}": (
            f"layers/{layer:03d}/{array_name}.npy"
        )
        for layer in roles.quantized_layers
        for array_name in INT4_ARRAYS
    }
    int4_index = {
        "metadata": {"format": load_json(output_dir / "manifest.json")["format"]},
        "weight_map": dict(sorted(int4_map.items())),
    }
    return safetensors_index, int4_index


def recover(
    source_dir: Path,
    output_dir: Path,
    roles: RoleMap,
) -> dict[str, int]:
    passthrough_dir = output_dir / "passthrough"
    passthrough_dir.mkdir(parents=True, exist_ok=True)
    counts = {"initial_complete": 0, "copied": 0, "replaced_incomplete": 0}
    total = len(roles.by_shard)
    for position, (shard, names) in enumerate(sorted(roles.by_shard.items()), 1):
        source = read_header(
            source_dir / shard, allow_trailing_bytes=True
        )
        if not names <= source.tensors.keys():
            missing = sorted(names - source.tensors.keys())
            raise ValueError(f"{shard}: index tensors missing from file: {missing[:5]}")
        output_path = passthrough_dir / shard
        status = "missing"
        if output_path.is_file():
            try:
                output = read_header(output_path)
                complete, reason = descriptors_match(source, output, names)
            except (OSError, ValueError) as error:
                complete, reason = False, str(error)
            if complete:
                counts["initial_complete"] += 1
                print(
                    f"[{position:03d}/{total:03d}] skip complete {shard}",
                    flush=True,
                )
                continue
            counts["replaced_incomplete"] += 1
            status = f"incomplete ({reason})"
        print(
            f"[{position:03d}/{total:03d}] write {shard}: {status}, "
            f"{len(names)} tensors",
            flush=True,
        )
        write_subset(source, output_path, names)
        output = read_header(output_path)
        complete, reason = descriptors_match(source, output, names)
        if not complete:
            raise ValueError(f"{output_path}: post-write validation failed: {reason}")
        counts["copied"] += 1

    safetensors_index, int4_index = expected_indexes(
        source_dir, output_dir, roles
    )
    atomic_json(output_dir / "model.safetensors.index.json", safetensors_index)
    atomic_json(output_dir / "model.int4.index.json", int4_index)
    return counts


def validate_expert_layers(
    output_dir: Path, roles: RoleMap
) -> tuple[int, int]:
    manifest = load_json(output_dir / "manifest.json")
    layouts = manifest["layouts"]
    checked_arrays = 0
    for layer in roles.quantized_layers:
        layer_dir = output_dir / "layers" / f"{layer:03d}"
        metadata_path = layer_dir / "metadata.json"
        progress_path = layer_dir / "progress.json"
        if not metadata_path.is_file():
            raise ValueError(f"missing {metadata_path}")
        metadata = load_json(metadata_path)
        progress = load_json(progress_path)
        if (
            metadata.get("layer") != layer
            or metadata.get("experts") != manifest["dims"]["experts"]
            or metadata.get("hidden_size") != manifest["dims"]["hidden_size"]
            or metadata.get("intermediate_size")
            != manifest["dims"]["moe_intermediate_size"]
            or metadata.get("storage") != "bf16"
        ):
            raise ValueError(f"{metadata_path}: inconsistent layer metadata")
        if (
            progress.get("layer") != layer
            or progress.get("experts") != manifest["dims"]["experts"]
            or progress.get("status") != "complete"
            or progress.get("completed")
            != list(range(manifest["dims"]["experts"]))
        ):
            raise ValueError(f"{progress_path}: layer is not fully complete")
        actual_files = {path.name for path in layer_dir.iterdir() if path.is_file()}
        expected_files = {f"{name}.npy" for name in INT4_ARRAYS} | {
            "metadata.json",
            "progress.json",
        }
        if actual_files != expected_files:
            raise ValueError(
                f"{layer_dir}: files differ: "
                f"missing={sorted(expected_files - actual_files)}, "
                f"extra={sorted(actual_files - expected_files)}"
            )
        for array_name in INT4_ARRAYS:
            array = np.load(
                layer_dir / f"{array_name}.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
            expected_shape = tuple(layouts[array_name]["shape"])
            expected_dtype = np.dtype(layouts[array_name]["dtype"])
            if array.shape != expected_shape or array.dtype != expected_dtype:
                raise ValueError(
                    f"layer {layer} {array_name}: expected "
                    f"{expected_shape} {expected_dtype}, got "
                    f"{array.shape} {array.dtype}"
                )
            if not array.flags.c_contiguous:
                raise ValueError(
                    f"layer {layer} {array_name}: array is not C-contiguous"
                )
            checked_arrays += 1
    return len(roles.quantized_layers), checked_arrays


def validate_passthrough(
    source_dir: Path,
    output_dir: Path,
    roles: RoleMap,
    compare_bytes: bool,
) -> tuple[int, int, int]:
    seen: dict[str, str] = {}
    total_payload = 0
    for position, (shard, names) in enumerate(sorted(roles.by_shard.items()), 1):
        source = read_header(
            source_dir / shard, allow_trailing_bytes=True
        )
        output_path = output_dir / "passthrough" / shard
        output = read_header(output_path)
        complete, reason = descriptors_match(source, output, names)
        if not complete:
            raise ValueError(f"{output_path}: {reason}")

        # Exercise the requested existing safetensors implementation as well as
        # the strict independent header parser above.
        with safe_open(output_path, framework="np", device="cpu") as archive:
            library_names = frozenset(archive.keys())
        if library_names != names:
            raise ValueError(f"{output_path}: safetensors key set differs")

        if compare_bytes:
            identical, reason = compare_payloads(source, output, names)
            if not identical:
                raise ValueError(f"{output_path}: {reason}")
        for name in output.tensors:
            if name in seen:
                raise ValueError(
                    f"duplicate passthrough tensor {name}: "
                    f"{seen[name]} and {shard}"
                )
            seen[name] = shard
            total_payload += tensor_length(output.tensors[name])
        print(
            f"[validate {position:03d}/{len(roles.by_shard):03d}] "
            f"{shard}: {len(names)} tensors"
            + (" byte-identical" if compare_bytes else ""),
            flush=True,
        )
    seen_names = frozenset(seen)
    if seen_names != roles.passthrough:
        missing = sorted(roles.passthrough - seen_names)
        extra = sorted(seen_names - roles.passthrough)
        raise ValueError(
            f"passthrough accounting mismatch: missing={missing[:10]}, "
            f"extra={extra[:10]}"
        )
    return len(roles.by_shard), len(seen), total_payload


def validate_indexes(
    source_dir: Path,
    output_dir: Path,
    roles: RoleMap,
) -> None:
    expected_safe, expected_int4 = expected_indexes(
        source_dir, output_dir, roles
    )
    actual_safe = load_json(output_dir / "model.safetensors.index.json")
    actual_int4 = load_json(output_dir / "model.int4.index.json")
    if actual_safe != expected_safe:
        raise ValueError("model.safetensors.index.json is inconsistent")
    if actual_int4 != expected_int4:
        raise ValueError("model.int4.index.json is inconsistent")
    for relative in set(actual_safe["weight_map"].values()):
        if not (output_dir / relative).is_file():
            raise ValueError(f"index references missing file {relative}")
    for relative in set(actual_int4["weight_map"].values()):
        if not (output_dir / relative).is_file():
            raise ValueError(f"INT4 index references missing file {relative}")


def logical_tree_size(path: Path) -> int:
    return sum(
        entry.stat().st_size
        for entry in path.rglob("*")
        if entry.is_file()
    )


def validate(
    source_dir: Path,
    output_dir: Path,
    roles: RoleMap,
    compare_bytes: bool,
) -> dict[str, Any]:
    layer_count, array_count = validate_expert_layers(output_dir, roles)
    shard_count, tensor_count, payload_size = validate_passthrough(
        source_dir, output_dir, roles, compare_bytes
    )
    validate_indexes(source_dir, output_dir, roles)

    accounted = roles.quantized_source | roles.passthrough
    unaccounted = frozenset(roles.source_weight_map) - accounted
    overlap = roles.quantized_source & roles.passthrough
    if unaccounted or overlap:
        raise ValueError(
            f"source accounting failure: unaccounted={sorted(unaccounted)[:10]}, "
            f"overlap={sorted(overlap)[:10]}"
        )
    mtp_prefix = "model.layers.78."
    mtp_source = {
        name for name in roles.source_weight_map if name.startswith(mtp_prefix)
    }
    mtp_passthrough = {name for name in roles.passthrough if name.startswith(mtp_prefix)}
    if mtp_source != mtp_passthrough:
        raise ValueError(
            "layer-78/MTP source tensors are not entirely accounted as passthrough"
        )
    extra_passthrough_files = sorted(
        path.name
        for path in (output_dir / "passthrough").glob("*.safetensors")
        if path.name not in roles.by_shard
    )
    if extra_passthrough_files:
        raise ValueError(
            f"unexpected passthrough shard files: {extra_passthrough_files}"
        )
    source_container_trailing_bytes = {}
    for shard in sorted(roles.by_shard):
        trailing_bytes = read_header(
            source_dir / shard, allow_trailing_bytes=True
        ).trailing_bytes
        if trailing_bytes:
            source_container_trailing_bytes[shard] = trailing_bytes

    return {
        "result": "PASS",
        "quantized_layers": layer_count,
        "int4_arrays": array_count,
        "quantized_source_tensors_replaced": len(roles.quantized_source),
        "passthrough_shards": shard_count,
        "passthrough_tensors": tensor_count,
        "passthrough_payload_bytes": payload_size,
        "mtp_layer_78_tensors": len(mtp_passthrough),
        "source_tensors": len(roles.source_weight_map),
        "source_container_trailing_bytes": source_container_trailing_bytes,
        "unaccounted_tensors": sorted(unaccounted),
        "checkpoint_logical_bytes": logical_tree_size(output_dir),
        "byte_comparison": compare_bytes,
    }


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("/models/GLM-5.2-FP8"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/models/GLM-5.2-int4"),
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="do not create shards or rewrite indexes",
    )
    parser.add_argument(
        "--skip-byte-compare",
        action="store_true",
        help="validate metadata and accounting without comparing payload bytes",
    )
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    source_dir = args.source.resolve()
    output_dir = args.output.resolve()
    roles = derive_roles(source_dir, output_dir)
    print(
        "role map: "
        f"{len(roles.quantized_source)} routed-expert source tensors -> INT4; "
        f"{len(roles.passthrough)} tensors -> "
        f"{len(roles.by_shard)} passthrough shards",
        flush=True,
    )
    recovery_counts = None
    if not args.validate_only:
        recovery_counts = recover(source_dir, output_dir, roles)
        print(
            f"recovery: {json.dumps(recovery_counts, sort_keys=True)}",
            flush=True,
        )
    report = validate(
        source_dir,
        output_dir,
        roles,
        compare_bytes=not args.skip_byte_compare,
    )
    if recovery_counts is not None:
        report["recovery"] = recovery_counts
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
