import copy
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _support as sup  # noqa: E402

from llama_receipt.compare import compare_receipts, render_compare_markdown  # noqa: E402


class CompareReceiptsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.a = sup.build_complete_receipt(self.tmp.name)

    def test_identical_receipts(self):
        result = compare_receipts(self.a, copy.deepcopy(self.a))
        self.assertEqual(result["verdict"], "identical-setup")
        self.assertEqual(result["differences"], [])
        self.assertEqual(len(result["matched"]), 4)
        self.assertEqual(result["matched"][0]["delta_pct"], 0.0)

    def test_changing_kv_cache_type_is_single_variable(self):
        b = copy.deepcopy(self.a)
        for row in b["llama_bench"]:
            row["type_k"] = "q8_0"
            row["type_v"] = "q8_0"
        for test in b["tests"]:
            test["type_k"] = "q8_0"
            test["type_v"] = "q8_0"
        b["llama_bench"][0]["avg_ts"] = 7500.0

        result = compare_receipts(self.a, b)

        self.assertEqual(result["verdict"], "single-variable")
        self.assertEqual(result["differing_groups"], ["kv_cache"])
        fields = {d["field"] for d in result["differences"]}
        self.assertEqual(fields, {"type_k", "type_v"})
        self.assertEqual(result["matched"][0]["delta_pct"], 5.6)

    def test_changing_build_number_is_single_variable_engine(self):
        b = copy.deepcopy(self.a)
        for row in b["llama_bench"]:
            row["build_number"] = 7000
        result = compare_receipts(self.a, b)
        self.assertEqual(result["verdict"], "single-variable")
        self.assertEqual(result["differing_groups"], ["engine"])

    def test_two_groups_at_once_is_not_comparable(self):
        b = copy.deepcopy(self.a)
        for row in b["llama_bench"]:
            row["type_k"] = "q8_0"
            row["build_number"] = 7000
        result = compare_receipts(self.a, b)
        self.assertEqual(result["verdict"], "not-comparable")
        self.assertEqual(result["differing_groups"], ["engine", "kv_cache"])

    def test_driver_change_is_single_variable_hardware(self):
        env = sup.sample_env(driver="590.10")
        b = sup.build_complete_receipt(self.tmp.name, env=env)
        result = compare_receipts(self.a, b)
        self.assertEqual(result["verdict"], "single-variable")
        self.assertEqual(result["differing_groups"], ["hardware"])
        self.assertIn("driver_version", {d["field"] for d in result["differences"]})

    def test_a_real_kernel_flag_change_is_single_variable(self):
        b = copy.deepcopy(self.a)
        for row in b["llama_bench"]:
            row["flash_attn"] = 0
        result = compare_receipts(self.a, b)
        self.assertEqual(result["verdict"], "single-variable")
        self.assertEqual(result["differing_groups"], ["kernels"])

    def test_different_depths_leave_unmatched_rows(self):
        doc_rows = sup.load_fixture_json("llama_bench_doc_example.json")
        b = sup.build_complete_receipt(self.tmp.name, rows=doc_rows)
        result = compare_receipts(self.a, b)
        self.assertEqual(len(result["matched"]), 2)
        self.assertEqual(len(result["unmatched_a"]), 2)
        self.assertEqual(result["unmatched_b"], [])
        self.assertIn("kernels", result["differing_groups"])  # flash_attn auto vs on

    def test_no_common_tests_is_not_comparable(self):
        b = copy.deepcopy(self.a)
        for row in b["llama_bench"]:
            row["n_depth"] = 8192
        for test in b["tests"]:
            test["n_depth"] = 8192
        b["llama_bench"][0]["avg_ts"] = 5000.0
        result = compare_receipts(self.a, b)
        self.assertEqual(result["verdict"], "not-comparable")
        self.assertEqual(result["matched"], [])

    def test_missing_sha_is_a_caveat_not_a_failure(self):
        b = copy.deepcopy(self.a)
        b["models"][0]["sha256"] = None
        result = compare_receipts(self.a, b)
        self.assertEqual(result["verdict"], "identical-setup")
        self.assertTrue(any("sha256 missing" in c for c in result["caveats"]))

    def test_different_sha_is_a_model_difference(self):
        b = copy.deepcopy(self.a)
        b["models"][0]["sha256"] = "0" * 64
        result = compare_receipts(self.a, b)
        self.assertEqual(result["verdict"], "single-variable")
        self.assertEqual(result["differing_groups"], ["model"])
        self.assertIn("sha256", {d["field"] for d in result["differences"]})

    def test_missing_environment_is_a_caveat(self):
        b = copy.deepcopy(self.a)
        b["environment"] = None
        result = compare_receipts(self.a, b)
        self.assertIn("environment not recorded on side b", result["caveats"])

    def test_compare_markdown_contains_verdict_and_table(self):
        b = copy.deepcopy(self.a)
        for row in b["llama_bench"]:
            row["type_k"] = "q8_0"
        md = render_compare_markdown(compare_receipts(self.a, b))
        self.assertIn("single-variable", md)
        self.assertIn("| kv_cache | type_k |", md)
        self.assertIn("| pp512 |", md)


if __name__ == "__main__":
    unittest.main()
