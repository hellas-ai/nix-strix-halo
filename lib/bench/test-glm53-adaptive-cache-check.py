"""Offline response/protocol tests; no server, GPU or model initialization."""
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("check", Path(__file__).with_name("glm53-adaptive-cache-check.py"))
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


class AdaptiveCacheCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.plan_path = self.root / "plan.json"
        check.prepare(self.plan_path)
        self.plan = json.loads(self.plan_path.read_text())

    def response(self, item, delta=0):
        return {"output_ids": [97], "meta_info": {
            "id": item["payload"]["rid"], "prompt_tokens": item["prompt_len"],
            "completion_tokens": 1,
            "cached_tokens": item["expected_cached_tokens"],
            "output_token_ids_logprobs": [[[-1.0-delta, token] for token in check.PROBES]],
            "output_top_logprobs": [[[-1.0, 97]]]}}

    def analyze(self, raw):
        responses = self.root / "responses.json"
        responses.write_text(json.dumps({"responses": raw}))
        report = self.root / "report.json"
        check.analyze(self.plan_path, responses, report)
        return json.loads(report.read_text())

    def test_exact_final_ids_and_cache_namespace_isolation(self):
        items = {x["label"]: x for x in self.plan["requests"]}
        for item in items.values():
            self.assertEqual(check.digest(item["payload"]["input_ids"]), item["sha256"])
            if item["compare_to"]:
                reference = items[item["compare_to"]]
                self.assertEqual(item["payload"]["input_ids"], reference["payload"]["input_ids"])
        self.assertNotEqual(items["long-fresh-a"]["payload"]["cache_salt"], items["long-fresh-b"]["payload"]["cache_salt"])
        self.assertEqual(items["long-seed"]["payload"]["cache_salt"], items["append-cached"]["payload"]["cache_salt"])

    def test_nonzero_noise_is_preserved_without_equivalence_pass(self):
        raw = {x["label"]: self.response(x, delta=i*0.001) for i, x in enumerate(self.plan["requests"])}
        report = self.analyze(raw)
        self.assertEqual(report["structural_cache_status"], "PASS")
        self.assertEqual(report["numerical_equivalence_status"], "UNASSESSED")
        self.assertGreater(report["duplicate_control_noise"]["long"]["max_abs_forced_logprob_delta"], 0)
        self.assertGreater(report["comparisons"]["long-cached-branch"]["max_abs_forced_logprob_delta"], 0)
        self.assertEqual(report["seed_geometry"]["partial-seed"]["status"], "not_exercised_without_receipt")

    def test_nonfinite_missing_or_duplicate_forced_token_is_structural_failure(self):
        for defect in ["nonfinite", "missing", "duplicate"]:
            raw = {x["label"]: self.response(x) for x in self.plan["requests"]}
            vector = raw["partial-cached-branch"]["meta_info"]["output_token_ids_logprobs"][0]
            if defect == "nonfinite":
                vector[0][0] = float("nan")
            elif defect == "missing":
                vector.pop()
            else:
                vector[-1][1] = vector[0][1]
            report = self.analyze(raw)
            self.assertEqual(report["structural_cache_status"], "FAIL")
            self.assertIsNone(report["comparisons"]["partial-cached-branch"]["max_abs_forced_logprob_delta"])

    def test_cache_miss_or_wrong_response_identity_fails(self):
        raw = {x["label"]: self.response(x) for x in self.plan["requests"]}
        raw["long-cached-branch"]["meta_info"]["cached_tokens"] = 0
        raw["append-cached"]["meta_info"]["id"] = "wrong-request"
        report = self.analyze(raw)
        self.assertEqual(report["structural_cache_status"], "FAIL")
        self.assertEqual(len(report["structural_failures"]), 2)

    def test_missing_identity_counts_or_output_ids_never_pass(self):
        for field in ["id", "prompt_tokens", "completion_tokens", "output_ids"]:
            raw = {x["label"]: self.response(x) for x in self.plan["requests"]}
            response = raw["long-cached-branch"]
            if field == "output_ids":
                del response[field]
            else:
                del response["meta_info"][field]
            report = self.analyze(raw)
            self.assertEqual(report["structural_cache_status"], "FAIL", field)

    def test_two_output_tokens_or_misaligned_forced_rows_fail(self):
        for defect in ["two_output_ids", "two_forced_rows", "bool_token_id"]:
            raw = {x["label"]: self.response(x) for x in self.plan["requests"]}
            response = raw["partial-cached-branch"]
            if defect == "two_output_ids":
                response["output_ids"] = [97, 351]
            elif defect == "two_forced_rows":
                response["meta_info"]["output_token_ids_logprobs"] *= 2
            else:
                response["meta_info"]["output_token_ids_logprobs"][0][0][1] = True
            self.assertEqual(self.analyze(raw)["structural_cache_status"], "FAIL", defect)

    def test_http_ordered_seed_batch_and_complete_raw_evidence(self):
        calls = []
        items = {x["payload"]["rid"]: x for x in self.plan["requests"]}

        def fake_urlopen(request, timeout):
            self.assertEqual(request.method, "POST")
            self.assertTrue(request.full_url.endswith("/generate"))
            self.assertGreater(timeout, 0)
            payload = json.loads(request.data)
            calls.append(payload)
            rids = payload["rid"] if isinstance(payload["rid"], list) else [payload["rid"]]
            response = [self.response(items[rid]) for rid in rids]
            return io.BytesIO(json.dumps(response if len(rids) > 1 else response[0]).encode())

        evidence = self.root / "arm.txt"
        evidence.write_text("SGLANG_GLM53_ADAPTIVE_PREFILL=1\n")
        output = self.root / "responses.json"
        with patch.object(check.urllib.request, "urlopen", fake_urlopen):
            summary = check.run(self.plan_path, "http://unused.invalid", output, evidence, 120)
        self.assertEqual(summary["completed_requests"], 11)
        self.assertEqual(len(calls), 10)
        seed = calls[2]
        self.assertEqual([len(ids) for ids in seed["input_ids"]], [448, 1600])
        self.assertIs(seed["return_text_in_logprobs"], False)
        self.assertEqual(seed["token_ids_logprob"], [check.PROBES, check.PROBES])
        saved = json.loads(output.read_text())
        self.assertEqual(saved["configuration_evidence"]["text"], evidence.read_text())
        self.assertEqual(len(saved["requests"]), 11)

    def test_http_timeout_preserves_partial_results(self):
        item = self.plan["requests"][0]
        evidence = self.root / "arm.txt"
        evidence.write_text("CPU fixture")
        output = self.root / "responses.json"
        good = io.BytesIO(json.dumps(self.response(item)).encode())
        with patch.object(check.urllib.request, "urlopen", side_effect=[good, TimeoutError("fixture deadline")]):
            summary = check.run(self.plan_path, "http://unused.invalid", output, evidence, 120)
        self.assertEqual(summary["completed_requests"], 1)
        self.assertEqual(summary["error"]["type"], "TimeoutError")
        report_path = self.root / "report.json"
        check.analyze(self.plan_path, output, report_path)
        self.assertEqual(json.loads(report_path.read_text())["structural_cache_status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
