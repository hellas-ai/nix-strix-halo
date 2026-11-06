#!/usr/bin/env python3
"""Compile the resident XDNA/AIE sequence-owned handoff ring.

The generated design is intentionally a handoff primitive, not an mHC claim.
One XRT command starts a persistent AIE worker and a long shim-DMA scan of two
host-only BOs.  The host may publish cache-line records while that command is
live and observe completion records without another launch or ``bo.sync``.

The outer runtime program contains multiple DMA epochs so the eight-bit shim
DMA repeat counter is never exceeded.  This is still one device command: the
epochs are part of its instruction stream, not host submissions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import aie.iron as iron
from aie.helpers.taplib.tap import TensorAccessPattern
from aie.iron import ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name


SLOTS = 256
SLOT_WORDS = 16
DMA_REPEAT = 64
DMA_EPOCHS = 128
RING_WORDS = SLOTS * SLOT_WORDS
COMMIT_WORD = SLOT_WORDS - 1


def ring_tap() -> TensorAccessPattern:
    # The highest zero-stride dimension is lowered to the shim queue's repeat
    # field.  64 iterations are represented as the hardware-biased value 63;
    # the compiler verifier caps this dimension at 64 even though the queue's
    # physical repeat field is eight bits.
    return TensorAccessPattern(
        (1, RING_WORDS),
        0,
        [DMA_REPEAT, 4, 64, SLOT_WORDS],
        [0, 64 * SLOT_WORDS, SLOT_WORDS, 1],
    )


@iron.jit(use_cache=False)
def resident_ring():
    device = iron.get_current_device()
    if device is None or device.cols < 1:
        raise RuntimeError("resident ring requires an active npu2 target")

    slot_ty = np.ndarray[(SLOT_WORDS,), np.dtype[np.uint32]]
    ring_ty = np.ndarray[(RING_WORDS,), np.dtype[np.uint32]]
    input_fifo = ObjectFifo(slot_ty, name="mhc_ring_in", depth=2)
    output_fifo = ObjectFifo(slot_ty, name="mhc_ring_out", depth=2)

    def echo_with_ownership(input_cons, output_prod):
        source = input_cons.acquire(1)
        dest = output_prod.acquire(1)
        # Copy in increasing address order.  The host validates sequence,
        # inverse fields, payload, and the final commit word, so a shim DMA
        # that observed a torn publication cannot form a valid completion.
        # The commit is copied last and is also the last S2MM word.
        for index in range_(SLOT_WORDS):
            dest[index] = source[index]
        input_cons.release(1)
        output_prod.release(1)

    worker = Worker(
        echo_with_ownership,
        [input_fifo.cons(), output_fifo.prod()],
        tile=Tile(0, 2),
    )

    runtime = Runtime()
    with runtime.sequence(ring_ty, ring_ty) as (input_ring, output_ring):
        runtime.start(worker)
        for _ in range(DMA_EPOCHS):
            group = runtime.task_group()
            runtime.drain(
                output_fifo.cons(),
                output_ring,
                ring_tap(),
                task_group=group,
                wait=True,
            )
            runtime.fill(
                input_fifo.prod(), input_ring, ring_tap(), task_group=group
            )
            runtime.finish_task_group(group)

    return Program(device, runtime).resolve_program()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit-dir", type=Path, required=True)
    parser.add_argument("--mlir-only", action="store_true")
    args = parser.parse_args()
    emit_dir = args.emit_dir.resolve()
    if emit_dir == Path("/tmp") or Path("/tmp") in emit_dir.parents:
        parser.error("never write probe artifacts under /tmp")
    emit_dir.mkdir(parents=True, exist_ok=True)

    iron.set_current_device(from_name("npu2", n_cols=1))
    mlir_path = emit_dir / "mhc_resident_ring.mlir"
    mlir_path.write_text(resident_ring.as_mlir(), encoding="utf-8")
    print(f"mlir={mlir_path}")
    if args.mlir_only:
        return

    xclbin_path = emit_dir / "mhc_resident_ring.xclbin"
    insts_path = emit_dir / "mhc_resident_ring.insts.bin"
    resident_ring.compile(xclbin_path, insts_path)
    print(f"xclbin={xclbin_path}")
    print(f"insts={insts_path}")


if __name__ == "__main__":
    main()
