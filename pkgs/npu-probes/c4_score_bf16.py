#!/usr/bin/env python3
"""Build the real XDNA2 BF16 score-only lower-bound probe for DS-V4 C4.

This deliberately stops before top-k.  It is useful as a rejection bound: the
complete C4 offload cannot be faster than its score stage.  Passing the bound
is *not* a go decision; it only says that an exact top-512 prototype is worth
building.  The companion host program records the XRT and HIP handoff costs.

The production tensors are FP8, but Strix Halo's AIE2P target does not expose
the FP8 vector/MMUL types (Peano selects ``aie2p``, whose AIE API defines no
``__AIE_API_FP8_SUPPORT__``).  The fixture therefore converts to BF16 and must
validate against the GPU FP8-dequantized result.  Conversion and pre-tiling are
outside this lower-bound kernel and can only add to a complete offload path.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import aie.iron as iron
from aie.helpers.taplib.tap import TensorAccessPattern
from aie.iron import In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from aie.iron.kernel import ExternalFunction
from aie.iron.kernels._common import _include_dirs


COLS = 8
TOKENS = 8192
TOKENS_PER_COL = TOKENS // COLS
TOKENS_PER_TILE = 8
TILES_PER_COL = TOKENS_PER_COL // TOKENS_PER_TILE
HEADS = 64
HEAD_DIM = 128

Q_ELEMS = HEADS * HEAD_DIM
CACHE_TILE_ELEMS = TOKENS_PER_TILE * HEAD_DIM
CACHE_ELEMS = TOKENS * HEAD_DIM
SCALE_ELEMS = TOKENS
OUTPUT_ELEMS = TOKENS
WEIGHT_U16_ELEMS = HEADS * 2
META_U16_ELEMS = Q_ELEMS + WEIGHT_U16_ELEMS
SCALE_TILE_U16_ELEMS = TOKENS_PER_TILE * 2
CACHE_SCALE_TILE_U16_ELEMS = CACHE_TILE_ELEMS + SCALE_TILE_U16_ELEMS
CACHE_SCALE_U16_ELEMS = TILES_PER_COL * COLS * CACHE_SCALE_TILE_U16_ELEMS


# A is one 8-token by 128-key tile. B is the common 128 by 64 query.
# Both are pre-tiled in 8x8 row-major blocks, with K blocks outermost for B:
#   A[k_block][token][k]
#   B[k_block][head_block][k][head]
# Pre-tiling is intentionally outside this lower-bound kernel.  It does not
# change the number of transferred bytes, but its production cost must be
# included before any result can become GO.
AIE_KERNEL_SOURCE = r"""
#include <aie_api/aie.hpp>
#include <stdint.h>

extern "C" void c4_score_tile_bf16(
    uint16_t *__restrict cache_scale_bits,
    uint16_t *__restrict meta_bits,
    float *__restrict scores) {
  using MMUL = aie::mmul<8, 8, 8, bfloat16, bfloat16, accfloat>;
  const bfloat16 *__restrict cache =
      reinterpret_cast<const bfloat16 *>(cache_scale_bits);
  const bfloat16 *__restrict query =
      reinterpret_cast<const bfloat16 *>(meta_bits);
  const float *__restrict weights =
      reinterpret_cast<const float *>(meta_bits + 8192);
  const float *__restrict scales =
      reinterpret_cast<const float *>(cache_scale_bits + 1024);

  float sums[8] = {0.0f, 0.0f, 0.0f, 0.0f,
                   0.0f, 0.0f, 0.0f, 0.0f};
  alignas(32) float partial[64];

  for (unsigned hb = 0; hb < 8; ++hb) {
    MMUL accum;
    for (unsigned kb = 0; kb < 16; ++kb) {
      const auto a = aie::load_v<64>(cache + kb * 64);
      const auto b = aie::load_v<64>(query + (kb * 8 + hb) * 64);
      if (kb == 0)
        accum.mul(a, b);
      else
        accum.mac(a, b);
    }
    aie::store_v(partial, accum.to_vector<float>());
    for (unsigned token = 0; token < 8; ++token) {
      float sum = sums[token];
      for (unsigned h = 0; h < 8; ++h) {
        const float dot = partial[token * 8 + h];
        if (dot > 0.0f)
          sum += dot * weights[hb * 8 + h];
      }
      sums[token] = sum;
    }
  }

  for (unsigned token = 0; token < 8; ++token)
    scores[token] = sums[token] * scales[token];
}
"""


def _tap(total: int, offset: int, length: int) -> TensorAccessPattern:
    return TensorAccessPattern(
        (1, total), offset, [1, 1, 1, length], [0, 0, 0, 1]
    )


@iron.jit(use_cache=False)
def c4_score_bf16(
    meta_tensor: In,
    cache_scale_tensor: In,
    score_tensor: Out,
):
    device = iron.get_current_device()
    if device is None or device.cols < COLS:
        raise RuntimeError("C4 score probe requires an 8-column npu2 device")

    meta_ty = np.ndarray[(META_U16_ELEMS,), np.dtype[np.uint16]]
    cache_scale_tile_ty = np.ndarray[
        (CACHE_SCALE_TILE_U16_ELEMS,), np.dtype[np.uint16]
    ]
    scores_tile_ty = np.ndarray[(TOKENS_PER_TILE,), np.dtype[np.float32]]

    cache_scale_ty = np.ndarray[
        (CACHE_SCALE_U16_ELEMS,), np.dtype[np.uint16]
    ]
    score_ty = np.ndarray[(OUTPUT_ELEMS,), np.dtype[np.float32]]

    kernel = ExternalFunction(
        "c4_score_tile_bf16",
        source_string=AIE_KERNEL_SOURCE,
        arg_types=[
            cache_scale_tile_ty,
            meta_ty,
            scores_tile_ty,
        ],
        include_dirs=_include_dirs(),
        compile_flags=["-D__AIE_API_AIE_ADF_HPP__"],
    )

    meta_fifos = [
        ObjectFifo(meta_ty, name=f"c4_meta_{col}", depth=1)
        for col in range(COLS)
    ]
    cache_scale_fifos = [
        ObjectFifo(
            cache_scale_tile_ty, name=f"c4_cache_scale_{col}", depth=2
        )
        for col in range(COLS)
    ]
    score_fifos = [
        ObjectFifo(scores_tile_ty, name=f"c4_score_{col}", depth=2)
        for col in range(COLS)
    ]

    workers = []
    for col in range(COLS):
        def core_body(meta_cons, cache_scale_cons, score_prod, fn):
            meta = meta_cons.acquire(1)
            for _ in range_(TILES_PER_COL):
                cache_scale = cache_scale_cons.acquire(1)
                scores = score_prod.acquire(1)
                fn(cache_scale, meta, scores)
                cache_scale_cons.release(1)
                score_prod.release(1)
            meta_cons.release(1)

        workers.append(
            Worker(
                core_body,
                [
                    meta_fifos[col].cons(),
                    cache_scale_fifos[col].cons(),
                    score_fifos[col].prod(),
                    kernel,
                ],
                tile=Tile(col, 2),
            )
        )

    rt = Runtime()
    with rt.sequence(meta_ty, cache_scale_ty, score_ty) as (
        meta,
        cache_scale,
        scores,
    ):
        rt.start(*workers)

        output_group = rt.task_group()
        for col in range(COLS):
            rt.drain(
                score_fifos[col].cons(),
                scores,
                _tap(
                    OUTPUT_ELEMS,
                    col * TOKENS_PER_COL,
                    TOKENS_PER_COL,
                ),
                wait=True,
                task_group=output_group,
            )

        input_group = rt.task_group()
        for col in range(COLS):
            rt.fill(
                meta_fifos[col].prod(),
                meta,
                _tap(META_U16_ELEMS, 0, META_U16_ELEMS),
                task_group=input_group,
            )
            rt.fill(
                cache_scale_fifos[col].prod(),
                cache_scale,
                _tap(
                    CACHE_SCALE_U16_ELEMS,
                    col * TILES_PER_COL * CACHE_SCALE_TILE_U16_ELEMS,
                    TILES_PER_COL * CACHE_SCALE_TILE_U16_ELEMS,
                ),
                task_group=input_group,
            )

        rt.finish_task_group(input_group)
        rt.finish_task_group(output_group)

    return Program(device, rt).resolve_program()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--emit-dir",
        type=Path,
        required=True,
        help="Persistent build directory (must not be /tmp)",
    )
    parser.add_argument(
        "--mlir-only", action="store_true", help="Only emit resolved MLIR"
    )
    args = parser.parse_args()
    emit_dir = args.emit_dir.resolve()
    if emit_dir == Path("/tmp") or Path("/tmp") in emit_dir.parents:
        parser.error("never write probe artifacts under /tmp")
    emit_dir.mkdir(parents=True, exist_ok=True)

    iron.set_current_device(from_name("npu2", n_cols=COLS))
    mlir_path = emit_dir / "c4_score_bf16.mlir"
    mlir_path.write_text(c4_score_bf16.as_mlir(None, None, None))
    print(f"mlir={mlir_path}")
    if args.mlir_only:
        return

    xclbin = emit_dir / "c4_score_bf16.xclbin"
    insts = emit_dir / "c4_score_bf16.insts.bin"
    c4_score_bf16.compile(xclbin, insts)
    print(f"xclbin={xclbin}")
    print(f"insts={insts}")


if __name__ == "__main__":
    main()
