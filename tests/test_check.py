import copy
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _support as sup  # noqa: E402

from llama_receipt.check import check_receipt, has_errors, summarize  # noqa: E402


def codes(findings):
    return {f["code"] for f in findings}


class CheckReceiptTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.receipt = sup.build_complete_receipt(self.tmp.name)

    def test_complete_receipt_passes_without_errors(self):
        findings = check_receipt(self.receipt)
        self.assertFalse(has_errors(findings), findings)
        self.assertNotIn("E_MODEL_SHA", codes(findings))
        self.assertNotIn("E_ENV", codes(findings))
        self.assertNotIn("E_GPU", codes(findings))

    def test_missing_sha_is_an_error(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["models"][0]["sha256"] = None
        findings = check_receipt(receipt)
        self.assertTrue(has_errors(findings))
        self.assertIn("E_MODEL_SHA", codes(findings))

    def test_missing_environment_is_an_error(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["environment"] = None
        findings = check_receipt(receipt)
        self.assertTrue(has_errors(findings))
        self.assertIn("E_ENV", codes(findings))

    def test_missing_gpu_details_on_a_cuda_run_is_an_error(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["environment"]["gpus"] = []
        findings = check_receipt(receipt)
        self.assertIn("E_GPU", codes(findings))
        self.assertTrue(has_errors(findings))

    def test_missing_driver_is_an_error(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["environment"]["gpus"][0].pop("driver_version")
        findings = check_receipt(receipt)
        self.assertIn("E_DRIVER", codes(findings))

    def test_no_peak_vram_is_a_warning(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["environment"]["gpus"][0].pop("vram_peak_mib")
        findings = check_receipt(receipt)
        self.assertIn("W_NO_PEAK", codes(findings))
        self.assertFalse(has_errors(findings))

    def test_missing_build_is_an_error(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["llama_bench"][0]["build_commit"] = ""
        findings = check_receipt(receipt)
        self.assertIn("E_BUILD", codes(findings))

    def test_missing_command_is_a_warning(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["source"]["command"] = None
        findings = check_receipt(receipt)
        self.assertIn("W_NO_COMMAND", codes(findings))

    def test_missing_kv_type_is_an_error(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["llama_bench"][0]["type_k"] = None
        findings = check_receipt(receipt)
        self.assertIn("E_KV", codes(findings))

    def test_few_repetitions_and_no_samples_are_warnings(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["tests"][0]["reps"] = 2
        receipt["tests"][1]["reps"] = None
        findings = check_receipt(receipt)
        self.assertIn("W_FEW_REPS", codes(findings))
        self.assertIn("W_NO_SAMPLES", codes(findings))
        self.assertFalse(has_errors(findings))

    def test_wide_spread_is_a_warning(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["tests"][0]["cv_pct"] = 12.5
        findings = check_receipt(receipt)
        self.assertIn("W_SPREAD", codes(findings))

    def test_depth_zero_only_is_info(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["tests"] = [t for t in receipt["tests"] if (t.get("n_depth") or 0) == 0]
        receipt["llama_bench"] = [r for r in receipt["llama_bench"] if (r.get("n_depth") or 0) == 0]
        findings = check_receipt(receipt)
        self.assertIn("I_DEPTH0", codes(findings))

    def test_cpu_only_run_does_not_require_a_gpu(self):
        receipt = copy.deepcopy(self.receipt)
        for row in receipt["llama_bench"]:
            row["backends"] = "CPU"
            row["gpu_info"] = ""
        receipt["environment"]["gpus"] = []
        findings = check_receipt(receipt)
        self.assertNotIn("E_GPU", codes(findings))
        self.assertFalse(has_errors(findings), findings)

    def test_bad_schema_and_empty_rows(self):
        self.assertIn("E_SCHEMA", codes(check_receipt({"schema": "other/v1", "llama_bench": []})))
        self.assertIn("E_ROWS", codes(check_receipt({"schema": "llama-receipt/v1", "llama_bench": []})))

    def test_summarize_counts(self):
        counts = summarize(check_receipt(self.receipt))
        self.assertEqual(set(counts), {"error", "warn", "info"})
        self.assertEqual(counts["error"], 0)

    def test_matching_stddev_does_not_warn(self):
        findings = check_receipt(self.receipt)
        self.assertNotIn("W_STDDEV_MISMATCH", codes(findings))

    def test_llama_cpp_22300_stddev_mismatch_is_a_warning(self):
        rows = sup.load_fixture_json("llama_bench_22300_stddev.json")
        receipt = sup.build_complete_receipt(self.tmp.name, rows=rows)
        findings = check_receipt(receipt)
        mismatch = [f for f in findings if f["code"] == "W_STDDEV_MISMATCH"]
        self.assertEqual(len(mismatch), 1, findings)
        self.assertEqual(mismatch[0]["level"], "warn")
        self.assertFalse(has_errors(findings), findings)
        message = mismatch[0]["message"]
        self.assertIn("pp512", message)
        self.assertIn("3722529745", message)
        self.assertIn("148894758", message)
        self.assertIn("22300", message)

    def test_single_sample_or_missing_samples_is_not_flagged(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["llama_bench"][0]["samples_ns"] = [receipt["llama_bench"][0]["samples_ns"][0]]
        receipt["llama_bench"][0]["stddev_ns"] = 999999999
        receipt["llama_bench"][1].pop("samples_ns")
        receipt["llama_bench"][1]["stddev_ns"] = 999999999
        findings = check_receipt(receipt)
        self.assertNotIn("W_STDDEV_MISMATCH", codes(findings))

    def test_missing_stddev_ns_with_samples_is_a_warning(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["llama_bench"][0].pop("stddev_ns")
        findings = check_receipt(receipt)
        self.assertIn("W_STDDEV_MISMATCH", codes(findings))
        self.assertFalse(has_errors(findings))

    def test_nan_and_negative_stddev_are_warnings(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["llama_bench"][0]["stddev_ns"] = float("nan")
        receipt["llama_bench"][1]["stddev_ns"] = -5
        findings = check_receipt(receipt)
        messages = [f["message"] for f in findings if f["code"] == "W_STDDEV_MISMATCH"]
        self.assertEqual(len(messages), 2, findings)
        self.assertTrue(any("non-finite" in m for m in messages), messages)
        self.assertTrue(any("negative" in m for m in messages), messages)
        self.assertFalse(has_errors(findings))

    def test_stddev_within_tolerance_is_not_flagged(self):
        receipt = copy.deepcopy(self.receipt)
        # two-pass sample stddev of row 0's samples_ns is 1453752.52
        receipt["llama_bench"][0]["stddev_ns"] = int(1453752.52 * 1.005)
        findings = check_receipt(receipt)
        self.assertNotIn("W_STDDEV_MISMATCH", codes(findings))


if __name__ == "__main__":
    unittest.main()
