#!/usr/bin/env python3
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("timing", Path(__file__).with_name("glm53-graph-timing-summary.py"))
timing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timing)


def record(**changes):
    row = dict(diagnostic="full_model_graph_replay_span", pid=101, sampled_step=32,
               collected_on_step=33, rank=0, worker="target", samples_dropped_busy_ring=0,
               raw_batch_size=1, raw_num_tokens=1, captured_key_size=1,
               captured_num_tokens=1, captured_tokens_per_request=1, ragged_verify=False,
               forward_mode="DECODE", attention_variant="sparse16k",
               live_context_lengths=[14599], live_context_max=14599,
               graph_gpu_elapsed_ms=41.5, host_graph_submit_ms=.09, host_runner_submit_ms=.24)
    row.update(changes)
    return row


class TimingSummaryTests(unittest.TestCase):
    def write(self, directory, name, rows):
        path = Path(directory) / name
        path.write_text("unrelated journal line\n" + "\n".join(
            "[TP0] GLM53_GRAPH_TIMING " + json.dumps(row) for row in rows) + "\n")
        return path

    def test_separate_ranks_and_context_variants_preserve_async_spans(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = [record(), record(sampled_step=64, collected_on_step=65, graph_gpu_elapsed_ms=42.5),
                    record(rank=1, pid=102),
                    record(sampled_step=96, collected_on_step=97, attention_variant="default",
                           live_context_lengths=[115000], live_context_max=115000)]
            result = timing.summarize([self.write(directory, "journal", rows)])
        self.assertEqual(result["total_samples"], 4)
        self.assertEqual(len(result["groups"]), 3)
        group = next(g for g in result["groups"] if g["samples"] == 2)
        self.assertEqual(group["gpu_graph_span_ms"]["median"], 42)
        self.assertEqual(group["host_graph_submit_ms"]["median"], .09)

    def test_duplicate_journals_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(directory, "journal", [record()])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                timing.summarize([path, path])

    def test_missing_or_invalid_measurements_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "No completed"):
                timing.summarize([self.write(directory, "empty", [])])
            for changes in ({"graph_gpu_elapsed_ms": float("nan")},
                            {"live_context_max": 1}, {"captured_num_tokens": 8},
                            {"collected_on_step": 31}):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    timing.summarize([self.write(directory, "invalid", [record(**changes)])])


if __name__ == "__main__":
    unittest.main()
