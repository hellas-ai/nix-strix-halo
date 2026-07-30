#!/usr/bin/env python3
"""Correctness and decode-throughput harness for libstrix_int4_moe.so.

The normalized compressed-tensors layout is:

  w1_packed.npy  int32  [64, 4096, 768]
  w1_scale.npy   uint16 [64, 4096, 48]  (raw fp16/bf16 bits)
  w1_zero.npy    int32  [64, 512, 48]
  w2_packed.npy  int32  [64, 6144, 256]
  w2_scale.npy   uint16 [64, 6144, 16]  (raw fp16/bf16 bits)
  w2_zero.npy    int32  [64, 768, 16]

With no --weights argument, the harness creates a deterministic fixture with
the exact GLM-5.2 E/K/I/top-8 shapes and the same packed representation.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


E = 64
K = 6144
I = 2048
TOPK = 8
GROUP_SIZE = 128
PACK = 8
WORDS_PER_GROUP = GROUP_SIZE // PACK
STORAGE_FP16 = 0
STORAGE_BF16 = 1
TRITON_GBPS = 155.0
LLAMA_GBPS = 334.0


@dataclass
class Weights:
    w1: np.ndarray
    s1: np.ndarray
    z1: np.ndarray
    w2: np.ndarray
    s2: np.ndarray
    z2: np.ndarray
    storage: str

    @property
    def gib(self) -> float:
        return sum(
            tensor.nbytes
            for tensor in (self.w1, self.s1, self.z1, self.w2, self.s2, self.z2)
        ) / 2**30


def encode_storage(values: np.ndarray, storage: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if storage == "fp16":
        return values.astype(np.float16).view(np.uint16)
    bits = values.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))
    return (rounded >> 16).astype(np.uint16)


def decode_storage(bits: np.ndarray, storage: str) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.uint16)
    if storage == "fp16":
        return bits.view(np.float16).astype(np.float32)
    return (bits.astype(np.uint32) << 16).view(np.float32)


def round_storage(values: np.ndarray, storage: str) -> np.ndarray:
    return decode_storage(encode_storage(values, storage), storage)


def _patterned_words(
    shape: tuple[int, int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Allocate full resident weights, varying each expert without a huge RNG pass."""
    base = rng.integers(
        -(2**31),
        2**31,
        size=shape[1:],
        dtype=np.int32,
    )
    base_u = base.view(np.uint32)
    result = np.empty(shape, dtype=np.int32)
    for expert in range(shape[0]):
        salt = np.uint32((expert * 0x9E3779B9) & 0xFFFFFFFF)
        np.bitwise_xor(base_u, salt, out=result[expert].view(np.uint32))
    return result


def _patterned_scales(
    experts: int,
    rows: int,
    groups: int,
    storage: str,
) -> np.ndarray:
    row = np.arange(rows, dtype=np.float32)[:, None]
    group = np.arange(groups, dtype=np.float32)[None, :]
    base = 0.0085 + (row % 13) * 0.00007 + (group % 7) * 0.00005
    result = np.empty((experts, rows, groups), dtype=np.uint16)
    for expert in range(experts):
        result[expert] = encode_storage(
            base * (1.0 + 0.002 * (expert % 5)), storage
        )
    return result


def _patterned_zeros(experts: int, rows: int, groups: int) -> np.ndarray:
    packed = np.empty((experts, rows // PACK, groups), dtype=np.int32)
    row_block = np.arange(rows // PACK, dtype=np.int32)[:, None]
    group = np.arange(groups, dtype=np.int32)[None, :]
    for expert in range(experts):
        words = np.zeros((rows // PACK, groups), dtype=np.uint32)
        for nibble in range(PACK):
            signed = (
                row_block * 3 + group * 5 + nibble + expert
            ) % 5 - 2
            words |= (signed + 8).astype(np.uint32) << np.uint32(4 * nibble)
        packed[expert] = words.view(np.int32)
    return packed


def make_synthetic_weights(storage: str, seed: int) -> Weights:
    print(
        "creating deterministic GLM-5.2-shaped packed fixture "
        f"(E={E} K={K} I={I}, {storage}) ...",
        flush=True,
    )
    rng = np.random.default_rng(seed)
    w1 = _patterned_words((E, 2 * I, K // PACK), rng)
    w2 = _patterned_words((E, K, I // PACK), rng)
    s1 = _patterned_scales(E, 2 * I, K // GROUP_SIZE, storage)
    s2 = _patterned_scales(E, K, I // GROUP_SIZE, storage)
    z1 = _patterned_zeros(E, 2 * I, K // GROUP_SIZE)
    z2 = _patterned_zeros(E, K, I // GROUP_SIZE)
    return Weights(w1, s1, z1, w2, s2, z2, storage)


def _load_array(directory: Path, name: str) -> np.ndarray:
    path = directory / f"{name}.npy"
    if not path.is_file():
        raise ValueError(f"missing normalized weight tensor: {path}")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def load_weights(path: Path, storage_option: str) -> Weights:
    metadata_storage = None
    if path.is_dir():
        metadata_path = path / "metadata.json"
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata_storage = metadata.get("storage")
        arrays = {
            name: _load_array(path, name)
            for name in (
                "w1_packed",
                "w1_scale",
                "w1_zero",
                "w2_packed",
                "w2_scale",
                "w2_zero",
            )
        }
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            required = (
                "w1_packed",
                "w1_scale",
                "w1_zero",
                "w2_packed",
                "w2_scale",
                "w2_zero",
            )
            missing = [name for name in required if name not in archive]
            if missing:
                raise ValueError(f"missing NPZ arrays: {', '.join(missing)}")
            arrays = {name: archive[name] for name in required}
            if "storage" in archive:
                metadata_storage = str(archive["storage"].item())
    else:
        raise ValueError("--weights must be a normalized directory or .npz file")

    inferred_storage = None
    scale_dtypes = {arrays["w1_scale"].dtype, arrays["w2_scale"].dtype}
    if scale_dtypes == {np.dtype(np.float16)}:
        inferred_storage = "fp16"
        arrays["w1_scale"] = arrays["w1_scale"].view(np.uint16)
        arrays["w2_scale"] = arrays["w2_scale"].view(np.uint16)
    elif scale_dtypes != {np.dtype(np.uint16)}:
        raise ValueError(
            "scales must be float16 or raw uint16 fp16/bf16 storage bits"
        )

    candidates = [
        value
        for value in (
            storage_option if storage_option != "auto" else None,
            metadata_storage,
            inferred_storage,
        )
        if value is not None
    ]
    if not candidates:
        raise ValueError(
            "raw uint16 scales need --storage fp16|bf16 or metadata.json"
        )
    if any(value not in ("fp16", "bf16") for value in candidates):
        raise ValueError(f"invalid storage metadata: {candidates}")
    if len(set(candidates)) != 1:
        raise ValueError(f"conflicting storage declarations: {candidates}")
    storage = candidates[0]

    result = Weights(
        arrays["w1_packed"],
        arrays["w1_scale"],
        arrays["w1_zero"],
        arrays["w2_packed"],
        arrays["w2_scale"],
        arrays["w2_zero"],
        storage,
    )
    validate_weights(result)
    return result


def validate_weights(weights: Weights) -> None:
    expected = {
        "w1": ((E, 2 * I, K // PACK), np.dtype(np.int32)),
        "s1": ((E, 2 * I, K // GROUP_SIZE), np.dtype(np.uint16)),
        "z1": ((E, (2 * I) // PACK, K // GROUP_SIZE), np.dtype(np.int32)),
        "w2": ((E, K, I // PACK), np.dtype(np.int32)),
        "s2": ((E, K, I // GROUP_SIZE), np.dtype(np.uint16)),
        "z2": ((E, K // PACK, I // GROUP_SIZE), np.dtype(np.int32)),
    }
    for name, (shape, dtype) in expected.items():
        value = getattr(weights, name)
        if value.shape != shape or value.dtype != dtype:
            raise ValueError(
                f"{name}: expected {shape} {dtype}, got {value.shape} {value.dtype}"
            )
        if not value.flags.c_contiguous:
            raise ValueError(f"{name} must be C-contiguous")


def make_case(
    m: int,
    storage: str,
    seed: int = 2027,
    routing: str = "unique",
    zipf_alpha: float = 1.15,
):
    rng = np.random.default_rng(seed + m)
    x_float = rng.normal(0.0, 0.1, size=(m, K)).astype(np.float32)
    x = np.ascontiguousarray(encode_storage(x_float, storage))
    logits = rng.normal(size=(m, TOPK)).astype(np.float32)
    logits -= logits.max(axis=1, keepdims=True)
    route = np.exp(logits).astype(np.float32)
    route /= route.sum(axis=1, keepdims=True)

    if routing == "unique":
        ids = np.arange(m * TOPK, dtype=np.int32).reshape(m, TOPK) % E
    elif routing == "skewed":
        # A deterministic heavy-tailed router. Each token still selects eight
        # distinct experts, while popular experts repeat across tokens.
        ranks = np.arange(1, E + 1, dtype=np.float64)
        probability = ranks ** -zipf_alpha
        probability /= probability.sum()
        route_rng = np.random.default_rng(seed + 10000 + m)
        ids = np.stack(
            [
                route_rng.choice(
                    E,
                    size=TOPK,
                    replace=False,
                    p=probability,
                )
                for _ in range(m)
            ]
        ).astype(np.int32)
    else:
        raise ValueError(f"unsupported routing mode: {routing}")

    return x, np.ascontiguousarray(ids), np.ascontiguousarray(route)


def routing_stats(ids: np.ndarray) -> tuple[int, int, int]:
    counts = np.bincount(ids.reshape(-1), minlength=E)
    active = int(np.count_nonzero(counts))
    duplicate_routes = int(ids.size - active)
    max_routes = int(counts.max(initial=0))
    return active, duplicate_routes, max_routes


_SHIFTS = (np.arange(PACK, dtype=np.uint32) * 4)[None, None, :]


def unpack_group(words: np.ndarray) -> np.ndarray:
    """Unpack [rows, 16] int32 group words to signed [rows, 128] float32."""
    unsigned = words.view(np.uint32)
    nibbles = ((unsigned[:, :, None] >> _SHIFTS) & np.uint32(0xF))
    return nibbles.reshape(words.shape[0], GROUP_SIZE).astype(np.float32) - 8.0


def unpack_zero_group(packed: np.ndarray, group: int, rows: int) -> np.ndarray:
    row = np.arange(rows, dtype=np.uint32)
    words = packed[(row // PACK).astype(np.intp), group].view(np.uint32)
    return (
        (words >> ((row & (PACK - 1)) * 4)) & np.uint32(0xF)
    ).astype(np.float32) - 8.0


def int4_gemv_reference(
    packed: np.ndarray,
    scale_bits: np.ndarray,
    zero: np.ndarray,
    vector: np.ndarray,
    storage: str,
) -> np.ndarray:
    rows = packed.shape[0]
    groups = vector.size // GROUP_SIZE
    scales = decode_storage(scale_bits, storage)
    result = np.zeros(rows, dtype=np.float32)
    for group in range(groups):
        begin = group * WORDS_PER_GROUP
        q = unpack_group(packed[:, begin : begin + WORDS_PER_GROUP])
        zp = unpack_zero_group(zero, group, rows)
        activation = vector[
            group * GROUP_SIZE : (group + 1) * GROUP_SIZE
        ]
        # Algebraically identical to ((q - zp[:, None]) * activation).sum().
        partial = q @ activation
        partial -= zp * activation.sum(dtype=np.float32)
        result += partial * scales[:, group]
    return result


def moe_reference(
    weights: Weights,
    x_bits: np.ndarray,
    ids: np.ndarray,
    route_weights: np.ndarray,
) -> np.ndarray:
    """Streaming packed-int32 reference; it never dequantizes all experts."""
    x = decode_storage(x_bits, weights.storage)
    out = np.zeros((x.shape[0], K), dtype=np.float32)
    total_routes = x.shape[0] * TOPK
    done = 0
    for token in range(x.shape[0]):
        for route in range(TOPK):
            expert = int(ids[token, route])
            first = int4_gemv_reference(
                weights.w1[expert],
                weights.s1[expert],
                weights.z1[expert],
                x[token],
                weights.storage,
            )
            gate = first[:I]
            up = first[I:]
            silu = gate / (1.0 + np.exp(-gate))
            intermediate = round_storage(silu * up, weights.storage)
            projected = int4_gemv_reference(
                weights.w2[expert],
                weights.s2[expert],
                weights.z2[expert],
                intermediate,
                weights.storage,
            )
            out[token] += projected * route_weights[token, route]
            done += 1
            print(
                f"\rpacked-int32 reference: route {done}/{total_routes}",
                end="",
                flush=True,
            )
    print(flush=True)
    return out


class HipMoe:
    def __init__(self, library: Path):
        self.lib = ctypes.CDLL(str(library.resolve()))
        p = ctypes.c_void_p
        i = ctypes.c_int
        self.lib.si4_create.argtypes = [i, i, i, i, i, i, p, p, p, p, p, p]
        self.lib.si4_create.restype = p
        self.lib.si4_destroy.argtypes = [p]
        self.lib.si4_destroy.restype = None
        self.lib.si4_prepare.argtypes = [p, i, p, p, p]
        self.lib.si4_prepare.restype = i
        self.lib.si4_launch.argtypes = [p]
        self.lib.si4_launch.restype = i
        self.lib.si4_download.argtypes = [p, p]
        self.lib.si4_download.restype = i
        self.lib.si4_benchmark.argtypes = [
            p,
            i,
            i,
            ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.si4_benchmark.restype = i
        self.lib.si4_active_experts.argtypes = [p]
        self.lib.si4_active_experts.restype = i
        self.lib.si4_expert_blocks.argtypes = [p]
        self.lib.si4_expert_blocks.restype = i
        self.lib.si4_kernel_name.argtypes = [p]
        self.lib.si4_kernel_name.restype = ctypes.c_char_p
        self.lib.si4_device_name.argtypes = []
        self.lib.si4_device_name.restype = ctypes.c_char_p
        self.lib.si4_device_arch.argtypes = []
        self.lib.si4_device_arch.restype = ctypes.c_char_p
        self.lib.si4_last_error.argtypes = []
        self.lib.si4_last_error.restype = ctypes.c_char_p
        self.ctx = None

    @staticmethod
    def _pointer(array: np.ndarray) -> ctypes.c_void_p:
        return ctypes.c_void_p(array.ctypes.data)

    def _error(self) -> str:
        value = self.lib.si4_last_error()
        return value.decode("utf-8", errors="replace") if value else "unknown error"

    def create(self, weights: Weights, max_m: int) -> None:
        storage_kind = (
            STORAGE_BF16 if weights.storage == "bf16" else STORAGE_FP16
        )
        self.ctx = self.lib.si4_create(
            E,
            K,
            I,
            TOPK,
            max_m,
            storage_kind,
            self._pointer(weights.w1),
            self._pointer(weights.s1),
            self._pointer(weights.z1),
            self._pointer(weights.w2),
            self._pointer(weights.s2),
            self._pointer(weights.z2),
        )
        if not self.ctx:
            raise RuntimeError(self._error())

    def prepare(
        self,
        x: np.ndarray,
        ids: np.ndarray,
        route_weights: np.ndarray,
    ) -> None:
        status = self.lib.si4_prepare(
            self.ctx,
            x.shape[0],
            self._pointer(x),
            self._pointer(ids),
            self._pointer(route_weights),
        )
        if status:
            raise RuntimeError(self._error())

    def launch(self) -> None:
        if self.lib.si4_launch(self.ctx):
            raise RuntimeError(self._error())

    def download(self, m: int) -> np.ndarray:
        out = np.empty((m, K), dtype=np.float32)
        if self.lib.si4_download(self.ctx, self._pointer(out)):
            raise RuntimeError(self._error())
        return out

    def benchmark(self, warmup: int, iterations: int) -> float:
        microseconds = ctypes.c_float()
        status = self.lib.si4_benchmark(
            self.ctx, warmup, iterations, ctypes.byref(microseconds)
        )
        if status:
            raise RuntimeError(self._error())
        return float(microseconds.value)

    @property
    def active_experts(self) -> int:
        return int(self.lib.si4_active_experts(self.ctx))

    @property
    def expert_blocks(self) -> int:
        return int(self.lib.si4_expert_blocks(self.ctx))

    @property
    def kernel_name(self) -> str:
        return self.lib.si4_kernel_name(self.ctx).decode()

    @property
    def device_name(self) -> str:
        return self.lib.si4_device_name().decode()

    @property
    def device_arch(self) -> str:
        return self.lib.si4_device_arch().decode()

    def close(self) -> None:
        if self.ctx:
            self.lib.si4_destroy(self.ctx)
            self.ctx = None


def parse_m_list(value: str) -> list[int]:
    result = [int(item) for item in value.split(",") if item]
    if not result or any(m <= 0 for m in result):
        raise argparse.ArgumentTypeError("M list must contain positive integers")
    return result


def stored_bytes_per_expert() -> tuple[int, int]:
    weight = 3 * I * K // 2
    scale = (
        2 * I * (K // GROUP_SIZE) + K * (I // GROUP_SIZE)
    ) * 2
    zero = (
        2 * I * (K // GROUP_SIZE) + K * (I // GROUP_SIZE)
    ) // 2
    return weight, weight + scale + zero


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library",
        type=Path,
        default=Path(__file__).with_name("libstrix_int4_moe.so"),
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="normalized GLM-5.2 directory or NPZ; default is a shaped fixture",
    )
    parser.add_argument(
        "--storage",
        choices=("auto", "fp16", "bf16"),
        default="auto",
        help="16-bit activation/scale storage; synthetic auto means bf16",
    )
    parser.add_argument("--m", type=parse_m_list, default=parse_m_list("1,4,8"))
    parser.add_argument(
        "--routing",
        choices=("unique", "skewed"),
        default="unique",
        help="expert routing pattern: original unique IDs or Zipf-skewed repeats",
    )
    parser.add_argument(
        "--zipf-alpha",
        type=float,
        default=1.15,
        help="Zipf exponent for --routing skewed (larger means more collisions)",
    )
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--verify-m", type=int, default=1)
    parser.add_argument("--atol", type=float, default=1.5e-2)
    parser.add_argument("--rtol", type=float, default=2.0e-2)
    parser.add_argument("--json", type=Path, help="also write machine-readable results")
    parser.add_argument("--experts", type=int, default=None,
                        help="override expert count E (e.g. 256 for the real GLM-5.2 checkpoint)")
    args = parser.parse_args(argv)

    if args.experts:
        global E
        E = args.experts

    if (
        args.warmup < 0
        or args.iterations <= 0
        or args.verify_m <= 0
        or args.zipf_alpha <= 0.0
    ):
        parser.error(
            "warmup >= 0, iterations > 0, verify-m > 0, and "
            "zipf-alpha > 0 are required"
        )
    if not args.library.is_file():
        parser.error(f"shared library not found: {args.library}; run build.sh first")

    started = time.monotonic()
    if args.weights:
        weights = load_weights(args.weights, args.storage)
        source = str(args.weights)
    else:
        storage = "bf16" if args.storage == "auto" else args.storage
        weights = make_synthetic_weights(storage, args.seed)
        source = "deterministic GLM-5.2-shaped fixture"
    validate_weights(weights)
    storage = weights.storage
    print(
        f"weights: {source}; resident tensors={weights.gib:.3f} GiB; "
        f"storage={storage}",
        flush=True,
    )

    reference = None
    verify_case = None
    if not args.skip_verify:
        verify_case = make_case(
            args.verify_m,
            storage,
            routing=args.routing,
            zipf_alpha=args.zipf_alpha,
        )
        verify_active, verify_duplicates, verify_max_routes = routing_stats(
            verify_case[1]
        )
        print(
            f"verify routing={args.routing}: active={verify_active}/"
            f"{args.verify_m * TOPK} duplicate_routes={verify_duplicates} "
            f"max_routes_per_expert={verify_max_routes}",
            flush=True,
        )
        reference = moe_reference(weights, *verify_case)

    runner = HipMoe(args.library)
    max_m = max(args.m + ([args.verify_m] if not args.skip_verify else []))
    try:
        print(
            f"device: {runner.device_name} ({runner.device_arch}); "
            "uploading resident packed weights ...",
            flush=True,
        )
        runner.create(weights, max_m)
        print(f"selected host dispatch: {runner.kernel_name}", flush=True)

        # Upload is synchronous; release the 1.2+ GiB host fixture before timing.
        del weights
        gc.collect()

        if verify_case is not None and reference is not None:
            runner.prepare(*verify_case)
            runner.launch()
            actual = runner.download(args.verify_m)
            difference = np.abs(actual - reference)
            max_abs = float(difference.max())
            denominator = np.maximum(np.abs(reference), 1.0e-6)
            max_rel = float((difference / denominator).max())
            close = bool(
                np.allclose(
                    actual,
                    reference,
                    atol=args.atol,
                    rtol=args.rtol,
                )
            )
            print(
                f"verify M={args.verify_m}: max_abs={max_abs:.6g} "
                f"max_rel={max_rel:.6g} atol={args.atol:g} "
                f"rtol={args.rtol:g} => {'PASS' if close else 'FAIL'}",
                flush=True,
            )
            if not close:
                worst = np.unravel_index(int(difference.argmax()), difference.shape)
                print(
                    f"worst {worst}: hip={actual[worst]:.8g} "
                    f"reference={reference[worst]:.8g}",
                    file=sys.stderr,
                )
                return 2

        weight_bytes, stream_bytes = stored_bytes_per_expert()
        print(
            "\nGB/s = active unique experts * stored INT4 weight bytes / time; "
            "this is the Triton/llama comparison column."
        )
        print(
            " M  actE  dup maxR blocks       us    GB/s  stream GB/s"
            "       tok/s  vs Triton155  vs llama334"
        )
        print("-" * 109)
        results = {}
        for m in args.m:
            case = make_case(
                m,
                storage,
                routing=args.routing,
                zipf_alpha=args.zipf_alpha,
            )
            case_active, duplicate_routes, max_routes = routing_stats(case[1])
            runner.prepare(*case)
            microseconds = runner.benchmark(args.warmup, args.iterations)
            seconds = microseconds * 1.0e-6
            active = runner.active_experts
            blocks = runner.expert_blocks
            gbps = active * weight_bytes / seconds / 1.0e9
            stream_gbps = blocks * stream_bytes / seconds / 1.0e9
            tok_s = m / seconds
            print(
                f"{m:2d} {active:5d} {duplicate_routes:4d} "
                f"{max_routes:4d} {blocks:6d} {microseconds:9.2f} "
                f"{gbps:7.2f} {stream_gbps:12.2f} {tok_s:11.1f} "
                f"{gbps / TRITON_GBPS:12.3f}x {gbps / LLAMA_GBPS:11.3f}x"
            )
            if active != case_active:
                raise RuntimeError(
                    f"host active experts {active} != routing count {case_active}"
                )
            results[str(m)] = {
                "active_experts": active,
                "duplicate_routes": duplicate_routes,
                "max_routes_per_expert": max_routes,
                "expert_blocks": blocks,
                "microseconds": microseconds,
                "weight_GBps": gbps,
                "metadata_inclusive_scheduled_GBps": stream_gbps,
                "tok_per_s": tok_s,
                "ratio_vs_triton_155": gbps / TRITON_GBPS,
                "ratio_vs_llama_cpp_334": gbps / LLAMA_GBPS,
            }

        if args.json:
            payload = {
                "shape": {"E": E, "K": K, "I": I, "topk": TOPK},
                "device": runner.device_name,
                "gcn_arch": runner.device_arch,
                "kernel": runner.kernel_name,
                "routing": args.routing,
                "zipf_alpha": args.zipf_alpha,
                "storage": storage,
                "source": source,
                "results": results,
            }
            args.json.write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )
            print(f"wrote {args.json}")
    finally:
        runner.close()

    print(f"total harness wall time: {time.monotonic() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
