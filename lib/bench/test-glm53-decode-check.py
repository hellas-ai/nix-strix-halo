#!/usr/bin/env python3
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("decode", Path(__file__).with_name("glm53-decode-check.py"))
decode = importlib.util.module_from_spec(spec)
spec.loader.exec_module(decode)


def row(started, progress):
    return {"ok": True, "started_s": started,
            "token_progress": [{"at_s": at, "completion_tokens": count} for at, count in progress]}


class CommonOutputWindow(unittest.TestCase):
    def test_blocks_offsets_and_only_shared_time_count(self):
        result = decode.common_decode_window([
            row(0, [(1, 4), (2, 8), (3, 12), (4, 16)]),
            row(1, [(1, 6), (2, 12), (3, 18), (4, 24)]),
        ])
        self.assertEqual(result["start_s"], 2)
        self.assertEqual(result["end_s"], 4)
        self.assertEqual(result["tokens"], 20)
        self.assertEqual(result["aggregate_decode_tok_s"], 10)

    def test_disjoint_or_unmeasured_outputs_fail(self):
        for rows in ([], [row(0, [(1, 4)])],
                     [row(0, [(1, 4), (2, 8)]), row(3, [(1, 4), (2, 8)])]):
            with self.assertRaises(RuntimeError):
                decode.common_decode_window(rows)


if __name__ == "__main__":
    unittest.main()
