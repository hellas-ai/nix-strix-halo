#!/usr/bin/env python3
"""Protocol checks that prevent bogus session benchmark measurements."""

import importlib.util
import io
import json
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "glm53_session_check", Path(__file__).with_name("glm53-session-check.py")
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def stream(*events, done=True):
    lines = ["data: " + json.dumps(event) for event in events]
    if done:
        lines.append("data: [DONE]")
    return io.BytesIO(("\n".join(lines) + "\n").encode())


class SessionMeasurements(unittest.TestCase):
    def test_runtime_cadence_and_resolved_pool_are_reported(self):
        info = {"prefill_decode_interval": 1, "max_total_tokens": 196608,
                "max_total_num_tokens": 131072, "internal_states": [
                    {"prefill_decode_interval": 4, "memory_usage": {"token_capacity": 131072}}
                ]}
        snapshot = bench.server_snapshot(info)
        self.assertEqual(snapshot["launch_prefill_decode_interval"], 1)
        self.assertEqual(snapshot["prefill_decode_interval"], 4)
        self.assertEqual(snapshot["max_total_tokens"], 196608)
        self.assertEqual(snapshot["max_total_num_tokens"], 131072)
        for states in ([], [{"prefill_decode_interval": True}],
                       [{"prefill_decode_interval": 1}, {"prefill_decode_interval": 4}]):
            with self.assertRaises(RuntimeError):
                bench.server_snapshot({**info, "internal_states": states})

    def test_chunked_prefill_with_no_running_batch_is_busy(self):
        load = {"num_running_reqs": 0, "num_waiting_reqs": 0,
                "num_waiting_uncached_tokens": 0, "num_active_tokens": 0}
        self.assertFalse(bench.server_busy([load]))
        self.assertTrue(bench.server_busy([]))
        self.assertTrue(bench.server_busy([{"num_running_reqs": 0, "num_waiting_reqs": 0}]))
        self.assertTrue(bench.server_busy([{**load, "num_waiting_uncached_tokens": 2000}]))
        self.assertTrue(bench.server_busy([{**load, "num_active_tokens": 1024}]))

    def request(self, response):
        args = types.SimpleNamespace(model="glm-5.3-flash", temperature=1.0,
                                     top_p=.95, reasoning_effort="low",
                                     max_tokens=256, timeout=5)
        with patch.object(bench.urllib.request, "urlopen", return_value=response):
            return bench.request("http://fixture/v1", [], "test", args, time.monotonic())

    def test_multi_token_speculative_event_uses_usage(self):
        row = self.request(stream(
            {"choices": [{"delta": {"reasoning_content": "several tokens"}}]},
            {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 8}},
        ))
        self.assertTrue(row["ok"])
        self.assertEqual(row["productive_sse_events"], 1)
        self.assertEqual(bench.summarize([row])["completion_tokens"], 8)
        self.assertIsNone(row["decode_tok_s"])

    def test_continuous_usage_counts_blocks_and_ignores_repeated_totals(self):
        response = stream(
            {"choices": [{"delta": {"reasoning_content": "first block"}}],
             "usage": {"prompt_tokens": 20, "completion_tokens": 8}},
            {"choices": [{"delta": {"content": "second block"}}],
             "usage": {"prompt_tokens": 20, "completion_tokens": 12}},
            {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 12}},
        )
        events, progress = [], []
        with patch.object(bench.time, "monotonic", side_effect=[11, 13, 14]):
            list(bench.observed_lines(response, events, progress, 10))
        self.assertEqual(events, [1, 3])
        self.assertEqual(progress, [{"at_s": 1, "completion_tokens": 8},
                                    {"at_s": 3, "completion_tokens": 12}])

    def test_eof_with_usage_is_still_failure(self):
        row = self.request(stream(
            {"choices": [{"delta": {"content": "partial"}}]},
            {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 8}},
            done=False,
        ))
        self.assertFalse(row["ok"])
        self.assertEqual(bench.summarize([row])["completion_tokens"], 0)

    def test_missing_usage_does_not_guess_token_count(self):
        row = self.request(stream({"choices": [{"delta": {"content": "text"}}]}))
        self.assertFalse(row["ok"])
        self.assertIn("Missing measured token usage", row["error"])

    def test_generated_file_path_cannot_access_real_files(self):
        row = self.request(stream(
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1",
             "function": {"name": "read_file", "arguments": '{"path":"/etc/passwd"}'}}]}}]},
            {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 8}},
        ))
        self.assertFalse(row["ok"])
        self.assertIn("Unexpected file-tool arguments", row["error"])

    def test_tool_continuation_preserves_reasoning_and_call_id(self):
        row = self.request(stream(
            {"choices": [{"delta": {"reasoning_content": "inspect fixture", "tool_calls": [
             {"index": 0, "id": "call_1", "function": {"name": "read_file", "arguments": '{"path":'}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {
             "arguments": '"marker.txt"}'}}]}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 8}},
        ))
        self.assertTrue(row["ok"])
        messages = []
        bench.continuation(messages, row, "marker")
        self.assertEqual(messages[0]["reasoning_content"], "inspect fixture")
        self.assertEqual(messages[1], {"role": "tool", "tool_call_id": "call_1", "content": "marker"})


if __name__ == "__main__":
    unittest.main()
