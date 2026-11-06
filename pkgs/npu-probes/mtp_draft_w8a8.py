#!/usr/bin/env python3
"""Time streamed W8A8 GEMM costs for GLM-5.2 MTP draft shapes on XDNA2.

This is deliberately a cost probe, not a numerically complete MTP layer.  It
adapts reference/jit_w8_scaled_raw_broadcast.py: weights are streamed once from
host memory, activation and scale tiles live on each AIE core, and completion
tokens bound result.npu_time.  Small M is padded to the AIE 8-row MAC tile.
"""

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass

import ml_dtypes
import numpy as np

import aie.iron as iron
from aie.dialects._aie_enum_gen import AIETileType
from aie.helpers.taplib.tap import TensorAccessPattern
from aie.iron import Buffer, CompileTime, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction
from aie.iron.kernels._common import _include_dirs


TILE_BYTES = 16_384
K_PER_WEIGHT_TILE = 2_048
N_PER_WEIGHT_TILE = 8
SCALE_GROUPS_PER_TILE = 128
OUTPUT_ELEMS = 128

# One v64int8 mac_8x8_8x8 consumes an 8x8 A/B pair.  A complete 16 KiB
# weight tile is therefore K=2048 by N=8.  M<=8 uses one A block; M=16 uses
# two.  Useful TOPS below use the requested M, not the padded M.
AIE_KERNEL_SOURCE = r"""
#include <aie_api/aie.hpp>
#include <aie_kernels/aie_kernel_utils.h>
#include <stdint.h>

extern "C" void event0();
extern "C" void event1();

extern "C" void mtp_w8a8_muladd_tile(
    int8_t *__restrict a0, int8_t *__restrict a1, int8_t *__restrict b,
    bfloat16 *__restrict scale0, bfloat16 *__restrict scale1,
    bfloat16 *__restrict out, int m_blocks) {
  event0();
  constexpr int vectors = 256;

  int8_t *__restrict pa0 = a0;
  int8_t *__restrict pa1 = a1;
  int8_t *__restrict pb = b;
  bfloat16 *__restrict ps0 = scale0;
  bfloat16 *__restrict ps1 = scale1;
  aie::accum<accfloat, 64> accf0 = aie::zeros<accfloat, 64>();
  aie::accum<accfloat, 64> accf1 = aie::zeros<accfloat, 64>();

  for (int i = 0; i < vectors; i += 2) {
    v64acc32 acc0 = {};
    v64acc32 acc1 = {};

    v64int8 x00 = *(v64int8 *)pa0;
    v64int8 y0 = *(v64int8 *)pb;
    pa0 += 64;
    pb += 64;
    acc0 = mac_8x8_8x8(x00, y0, acc0);
    if (m_blocks == 2) {
      v64int8 x10 = *(v64int8 *)pa1;
      pa1 += 64;
      acc1 = mac_8x8_8x8(x10, y0, acc1);
    }

    v64int8 x01 = *(v64int8 *)pa0;
    v64int8 y1 = *(v64int8 *)pb;
    pa0 += 64;
    pb += 64;
    acc0 = mac_8x8_8x8(x01, y1, acc0);
    if (m_blocks == 2) {
      v64int8 x11 = *(v64int8 *)pa1;
      pa1 += 64;
      acc1 = mac_8x8_8x8(x11, y1, acc1);
    }

    aie::vector<bfloat16, 64> partial0 =
        aie::accum<acc32, 64>(acc0).to_vector<bfloat16>(0);
    aie::vector<bfloat16, 64> s0 =
        aie::broadcast<bfloat16, 64>(*ps0++);
    aie::accum<accfloat, 64> product0 = aie::mul(partial0, s0);
    accf0 = aie::add(accf0, product0);

    if (m_blocks == 2) {
      aie::vector<bfloat16, 64> partial1 =
          aie::accum<acc32, 64>(acc1).to_vector<bfloat16>(0);
      aie::vector<bfloat16, 64> s1 =
          aie::broadcast<bfloat16, 64>(*ps1++);
      aie::accum<accfloat, 64> product1 = aie::mul(partial1, s1);
      accf1 = aie::add(accf1, product1);
    }
  }

  aie::store_v(out, accf0.to_vector<bfloat16>());
  if (m_blocks == 2)
    aie::store_v(out + 64, accf1.to_vector<bfloat16>());
  event1();
}
"""


@dataclass(frozen=True)
class GemmShape:
    name: str
    k: int
    n: int

    @property
    def weight_bytes(self) -> int:
        return self.k * self.n


SHAPES = {
    "eh_proj": GemmShape("eh_proj", 12_288, 6_144),
    "ffn_up": GemmShape("ffn_up", 6_144, 2_048),
    "ffn_down": GemmShape("ffn_down", 2_048, 6_144),
}


def _tap(total_elements: int, offset: int, length: int) -> TensorAccessPattern:
    return TensorAccessPattern(
        (1, total_elements),
        offset,
        [1, 1, 1, length],
        [0, 0, 0, 1],
    )


def build_mtp_kernel(use_cache: bool):
    @iron.jit(use_cache=use_cache)
    def mtp_w8a8(
        weight_tensor: In,
        done_tokens: Out,
        *,
        tiles_per_col: CompileTime[int],
        cols: CompileTime[int],
        fifo_depth: CompileTime[int],
        m_blocks: CompileTime[int],
    ):
        device = iron.get_current_device()
        if device is None:
            raise RuntimeError("no active NPU device")
        if cols < 1 or cols > device.cols:
            raise ValueError(f"cols must be 1..{device.cols}")
        if tiles_per_col < 1:
            raise ValueError("tiles_per_col must be positive")
        if m_blocks not in (1, 2):
            raise ValueError("m_blocks must be 1 or 2")

        tile_ty = np.ndarray[(TILE_BYTES,), np.dtype[np.int8]]
        scale_ty = np.ndarray[
            (SCALE_GROUPS_PER_TILE,), np.dtype[ml_dtypes.bfloat16]
        ]
        out_ty = np.ndarray[(OUTPUT_ELEMS,), np.dtype[ml_dtypes.bfloat16]]
        weights_ty = np.ndarray[
            (cols * tiles_per_col * TILE_BYTES,), np.dtype[np.int8]
        ]
        dones_ty = np.ndarray[(cols,), np.dtype[np.uint32]]
        token_ty = np.ndarray[(1,), np.dtype[np.uint32]]

        raw_kernel = ExternalFunction(
            "mtp_w8a8_muladd_tile",
            source_string=AIE_KERNEL_SOURCE,
            arg_types=[
                tile_ty,
                tile_ty,
                tile_ty,
                scale_ty,
                scale_ty,
                out_ty,
                np.int32,
            ],
            include_dirs=_include_dirs(),
            compile_flags=["-D__AIE_API_AIE_ADF_HPP__"],
        )

        weight_fifos = [
            ObjectFifo(tile_ty, name=f"mtp_weight_col{col}", depth=fifo_depth)
            for col in range(cols)
        ]
        done_fifos = [
            ObjectFifo(token_ty, name=f"mtp_done_col{col}", depth=1)
            for col in range(cols)
        ]
        done_subfifos = [
            done_fifos[col].prod().join(
                [0],
                tile=Tile(col, 1, tile_type=AIETileType.MemTile),
                names=[f"mtp_done_{col}_0"],
            )[0]
            for col in range(cols)
        ]

        workers = []
        for col in range(cols):
            tile = Tile(col, 2, tile_type=AIETileType.CoreTile)
            a0 = Buffer(tile_ty, name=f"mtp_a0_{col}", tile=tile)
            a1 = Buffer(tile_ty, name=f"mtp_a1_{col}", tile=tile)
            scale0 = Buffer(scale_ty, name=f"mtp_s0_{col}", tile=tile)
            scale1 = Buffer(scale_ty, name=f"mtp_s1_{col}", tile=tile)
            out = Buffer(out_ty, name=f"mtp_out_{col}", tile=tile)

            def core_body(
                weight_cons,
                a0_buf,
                a1_buf,
                scale0_buf,
                scale1_buf,
                out_buf,
                kernel,
                active_m_blocks,
                done_prod,
            ):
                for _ in range_(tiles_per_col):
                    weight_tile = weight_cons.acquire(1)
                    kernel(
                        a0_buf,
                        a1_buf,
                        weight_tile,
                        scale0_buf,
                        scale1_buf,
                        out_buf,
                        active_m_blocks,
                    )
                    weight_cons.release(1)
                token = done_prod.acquire(1)
                done_prod.release(1)

            workers.append(
                Worker(
                    core_body,
                    [
                        weight_fifos[col].cons(),
                        a0,
                        a1,
                        scale0,
                        scale1,
                        out,
                        raw_kernel,
                        m_blocks,
                        done_subfifos[col].prod(),
                    ],
                    tile=tile,
                )
            )

        rt = Runtime()
        with rt.sequence(weights_ty, dones_ty) as (weights, dones):
            done_group = rt.task_group()
            for idx, done_fifo in enumerate(done_fifos):
                rt.drain(
                    done_fifo.cons(),
                    dones,
                    _tap(cols, idx, 1),
                    wait=True,
                    task_group=done_group,
                )

            rt.start(*workers)
            weight_group = rt.task_group()
            for col, weight_fifo in enumerate(weight_fifos):
                rt.fill(
                    weight_fifo.prod(),
                    weights,
                    _tap(
                        cols * tiles_per_col * TILE_BYTES,
                        col * tiles_per_col * TILE_BYTES,
                        tiles_per_col * TILE_BYTES,
                    ),
                    task_group=weight_group,
                )
            rt.finish_task_group(weight_group)
            rt.finish_task_group(done_group)

        return Program(device, rt).resolve_program()

    return mtp_w8a8


def run_once(kernel, weights, dones, tiles_per_col, args, m_blocks):
    start = time.perf_counter()
    _handle, result = kernel(
        weights,
        dones,
        tiles_per_col=tiles_per_col,
        cols=args.cols,
        fifo_depth=args.fifo_depth,
        m_blocks=m_blocks,
    )
    wall_s = time.perf_counter() - start
    return wall_s, result.npu_time


def parse_csv_ints(text: str) -> list[int]:
    try:
        values = [int(item) for item in text.split(",") if item]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if not values:
        raise argparse.ArgumentTypeError("list may not be empty")
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shapes", default="eh_proj,ffn_up,ffn_down")
    parser.add_argument("--m-values", default="1,4,8,16")
    parser.add_argument("--cols", type=int, default=8)
    parser.add_argument("--fifo-depth", type=int, default=1)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument(
        "--gpu-token-us",
        type=float,
        default=0.0,
        help="Measured main-model GPU time; enables the partial-cost gate",
    )
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    shape_names = [name for name in args.shapes.split(",") if name]
    unknown = [name for name in shape_names if name not in SHAPES]
    if unknown:
        parser.error(f"unknown shapes: {','.join(unknown)}")
    m_values = parse_csv_ints(args.m_values)
    if any(m not in (1, 4, 8, 16) for m in m_values):
        parser.error("--m-values entries must be drawn from 1,4,8,16")
    if args.iters < 1:
        parser.error("--iters must be positive")
    if args.fifo_depth < 1:
        parser.error("--fifo-depth must be positive")
    if args.gpu_token_us < 0:
        parser.error("--gpu-token-us must be nonnegative")

    iron.ensure_current_device()
    kernel = build_mtp_kernel(use_cache=not args.no_cache)
    device = iron.get_current_device()
    if args.cols < 1 or args.cols > device.cols:
        parser.error(f"--cols must be 1..{device.cols}")

    print(f"device={device}")
    print("kernel=mtp_w8a8_muladd_tile")
    print("quantization=W8A8_int8xint8_int32")
    print("weight_scales=pow2_E8M0")
    print("activation_scales=exact_not_pow2")
    print("scale_apply=bf16_explicit_mul_then_add")
    print("weight_residency=streamed_from_host_once_per_gemm")
    print("small_m_policy=pad_to_8_rows")
    print(
        "shape,M,K,N,padded_M,weight_MiB,tiles_per_col,first_wall_s,"
        "first_npu_us,warm_wall_us_median,warm_npu_us_median,"
        "warm_npu_us_min,warm_npu_us_max,useful_TOPS,weight_GBps,cost_gate"
    )

    medians_by_m: dict[int, list[float]] = {m: [] for m in m_values}
    for shape_name in shape_names:
        shape = SHAPES[shape_name]
        divisor = args.cols * TILE_BYTES
        if shape.weight_bytes % divisor:
            parser.error(
                f"{shape.name} weight bytes {shape.weight_bytes} are not "
                f"divisible by cols*TILE_BYTES={divisor}"
            )
        tiles_per_col = shape.weight_bytes // divisor
        weights = iron.tensor(
            np.ones(shape.weight_bytes, dtype=np.int8), dtype=np.int8
        )
        dones = iron.zeros(args.cols, dtype=np.uint32)

        for m in m_values:
            m_blocks = 1 if m <= 8 else 2
            padded_m = m_blocks * 8
            first_wall_s, first_npu_ns = run_once(
                kernel, weights, dones, tiles_per_col, args, m_blocks
            )
            warm_wall_s = []
            warm_npu_ns = []
            for _ in range(args.iters):
                wall_s, npu_ns = run_once(
                    kernel, weights, dones, tiles_per_col, args, m_blocks
                )
                warm_wall_s.append(wall_s)
                warm_npu_ns.append(npu_ns)

            median_wall_s = statistics.median(warm_wall_s)
            median_npu_ns = statistics.median(warm_npu_ns)
            median_npu_s = median_npu_ns * 1e-9
            median_npu_us = median_npu_ns / 1_000.0
            useful_ops = 2 * m * shape.k * shape.n
            useful_tops = useful_ops / median_npu_s / 1e12
            weight_gbps = shape.weight_bytes / median_npu_s / 1e9
            if args.gpu_token_us == 0:
                cost_gate = "UNASSESSED"
            elif median_npu_us < args.gpu_token_us:
                cost_gate = "BELOW_GPU_TOKEN"
            else:
                cost_gate = "ABOVE_GPU_TOKEN"
            medians_by_m[m].append(median_npu_us)

            print(
                f"{shape.name},{m},{shape.k},{shape.n},{padded_m},"
                f"{shape.weight_bytes / (1024 * 1024):.3f},{tiles_per_col},"
                f"{first_wall_s:.9f},{first_npu_ns / 1000.0:.3f},"
                f"{median_wall_s * 1e6:.3f},{median_npu_us:.3f},"
                f"{min(warm_npu_ns) / 1000.0:.3f},"
                f"{max(warm_npu_ns) / 1000.0:.3f},{useful_tops:.4f},"
                f"{weight_gbps:.3f},{cost_gate}"
            )

    for m in m_values:
        partial_sum_us = sum(medians_by_m[m])
        if args.gpu_token_us == 0:
            gate = "UNASSESSED"
        elif partial_sum_us < args.gpu_token_us:
            gate = "BELOW_GPU_TOKEN"
        else:
            gate = "ABOVE_GPU_TOKEN"
        print(
            f"draft_partial_summary M={m} gemms={'+'.join(shape_names)} "
            f"sum_median_npu_us={partial_sum_us:.3f} "
            f"gpu_token_us={args.gpu_token_us:.3f} cost_gate={gate}"
        )


if __name__ == "__main__":
    main()
