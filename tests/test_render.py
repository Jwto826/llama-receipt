import copy
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _support as sup  # noqa: E402

from llama_receipt.render import render_markdown  # noqa: E402


class RenderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.receipt = sup.build_complete_receipt(self.tmp.name)

    def test_renders_header_table_and_footer(self):
        md = render_markdown(self.receipt)
        self.assertIn("### llama-bench receipt", md)
        self.assertIn("models/Qwen2.5-7B-Instruct-Q4_K_M.gguf", md)
        self.assertIn("sha256", md)
        self.assertIn("qwen2", md)
        self.assertIn("trained ctx 32768", md)
        self.assertIn("4 KV heads / 28 heads", md)
        self.assertIn("llama.cpp build 5163 (`8cf427ff`)", md)
        self.assertIn("NVIDIA GeForce RTX 5060 Ti", md)
        self.assertIn("driver 566.36", md)
        self.assertIn("peak VRAM 15000 / 16311 MiB", md)
        self.assertIn("| pp512 | 7100.00 | 140.34 | 2.0% | 5 |", md)
        self.assertIn("| tg128 @ d4096 | 98.46 | 0.98 | 1.0% | 3 |", md)
        self.assertIn("llama-receipt 0.1.0", md)
        self.assertIn("llama-receipt/v1", md)

    def test_missing_environment_is_said_out_loud(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["environment"] = None
        receipt["models"][0]["sha256"] = None
        receipt["models"][0]["gguf"] = None
        md = render_markdown(receipt)
        self.assertIn("**Hardware** not recorded", md)
        self.assertIn("**File** sha256 not recorded", md)

    def test_escapes_pipes_and_handles_missing_values(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["tests"][0]["test"] = "pp512 | odd"
        receipt["tests"][0]["avg_ts"] = None
        md = render_markdown(receipt)
        self.assertIn("pp512 \\| odd", md)
        self.assertIn("—", md)

    def test_multiple_models_get_their_own_table(self):
        receipt = copy.deepcopy(self.receipt)
        model2 = copy.deepcopy(receipt["models"][0])
        model2["filename"] = "second.gguf"
        model2["sha256"] = "1" * 64
        model2["gguf"] = None
        receipt["models"].append(model2)
        second_tests = []
        for t in receipt["tests"][:2]:
            t2 = copy.deepcopy(t)
            t2["model_filename"] = "second.gguf"
            second_tests.append(t2)
        receipt["tests"].extend(second_tests)
        row = copy.deepcopy(receipt["llama_bench"][0])
        row["model_filename"] = "second.gguf"
        receipt["llama_bench"].append(row)

        md = render_markdown(receipt)
        self.assertEqual(md.count("| test | avg t/s |"), 2)
        self.assertIn("`second.gguf`", md)


if __name__ == "__main__":
    unittest.main()
