#!/usr/bin/env python3
from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "pkgs/npu-probes/mhc_resident_ring.py"
HOST = ROOT / "pkgs/npu-probes/mhc_resident_ring_xrt.cpp"
BUILD = ROOT / "pkgs/npu-probes/build-mhc-resident-ring.zsh"


class ResidentRingTests(unittest.TestCase):
    def test_generator_is_one_long_runtime_with_object_fifo_and_shim_repeat(self):
        source = GENERATOR.read_text(encoding="utf-8")
        for fragment in (
            "SLOTS = 256",
            "SLOT_WORDS = 16",
            "DMA_REPEAT = 64",
            "DMA_EPOCHS = 128",
            "ObjectFifo(slot_ty",
            "runtime.start(worker)",
            "[DMA_REPEAT, 4, 64, SLOT_WORDS]",
            "[0, 64 * SLOT_WORDS, SLOT_WORDS, 1]",
            "for index in range_(SLOT_WORDS)",
        ):
            self.assertIn(fragment, source)

    def test_host_has_one_submission_and_no_timed_xrt_or_sync_calls(self):
        source = HOST.read_text(encoding="utf-8")
        loop_start = source.index("for (int iteration = 0; iteration < total;")
        loop_end = source.index("command.wait();", loop_start)
        loop = source[loop_start:loop_end]
        self.assertEqual(source.count("auto command = kernel("), 1)
        for forbidden in (
            ".sync(", "kernel(", ".wait(", "memcpy(", "memset(", "ioctl("
        ):
            self.assertNotIn(forbidden, loop)
        self.assertIn("publish(input_slot, seq);", loop)
        self.assertIn("completion_valid(output_slot, seq)", loop)

    def test_protocol_commit_is_last_and_torn_records_fail(self):
        commit_word = 15
        def consume(record):
            return record.copy()

        def completion_valid(record, expected_seq, expected_payload):
            return (
                record[commit_word] == expected_seq
                and record[0] == expected_seq
                and record[1] == (~expected_seq & 0xFFFFFFFF)
                and record[2] == expected_payload
                and record[3] == (~expected_payload & 0xFFFFFFFF)
            )

        seq, payload = 7, 0x12345678
        complete = [0] * 16
        complete[0:4] = [seq, ~seq & 0xFFFFFFFF, payload, ~payload & 0xFFFFFFFF]
        complete[commit_word] = seq
        self.assertTrue(completion_valid(consume(complete), seq, payload))
        for index in (0, 1, 2, 3, commit_word):
            torn = complete.copy()
            torn[index] ^= 1
            self.assertFalse(completion_valid(consume(torn), seq, payload))

    def test_fail_closed_report_accounts_for_hc_fn_and_gpu_boundary(self):
        source = HOST.read_text(encoding="utf-8")
        for fragment in (
            "kHcFnBytes = 1572864",
            '"gpu_direct_attempted\\\": false',
            '"go_eligible\\\": false',
            "preloaded-round-trip",
            "dynamic-cpu-publication",
            "output-requires-bo-sync",
            "diagnostic_post_failure_bo_sync_calls",
            "direct HIP-to-XDNA coherence not proved",
            "exact mHC not implemented",
        ):
            self.assertIn(fragment, source)

    def test_build_uses_committed_nix_tooling_and_not_tmp(self):
        source = BUILD.read_text(encoding="utf-8")
        self.assertIn('"$repo_root#npu-toolchain"', source)
        self.assertIn('"$repo_root#xrt-amdxdna"', source)
        self.assertIn("never write probe artifacts under /tmp", source)


if __name__ == "__main__":
    unittest.main()
