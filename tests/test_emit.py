import hashlib
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _support as sup  # noqa: E402

from llama_receipt import SCHEMA  # noqa: E402
from llama_receipt.emit import (  # noqa: E402
    BenchParseError,
    build_receipt,
    parse_bench_output,
    test_label,
    utc_now,
)


class ParseBenchOutputTest(unittest.TestCase):
    def test_parses_json_array(self):
        with open(sup.fixture("llama_bench_doc_example.json"), encoding="utf-8") as fh:
            parsed = parse_bench_output(fh.read())
        self.assertEqual(parsed["format"], "json")
        self.assertEqual(len(parsed["rows"]), 2)
        self.assertEqual(parsed["prelude_lines"], 0)

    def test_ignores_noise_before_the_json(self):
        with open(sup.fixture("llama_bench_preamble.txt"), encoding="utf-8") as fh:
            parsed = parse_bench_output(fh.read())
        self.assertEqual(len(parsed["rows"]), 1)
        self.assertEqual(parsed["prelude_lines"], 2)
        self.assertEqual(parsed["rows"][0]["type_k"], "q8_0")

    def test_parses_jsonl(self):
        with open(sup.fixture("llama_bench_doc_example.jsonl"), encoding="utf-8") as fh:
            parsed = parse_bench_output(fh.read())
        self.assertEqual(parsed["format"], "jsonl")
        self.assertEqual(len(parsed["rows"]), 2)

    def test_parses_single_object(self):
        row = sup.load_fixture_json("llama_bench_doc_example.json")[0]
        parsed = parse_bench_output(json.dumps(row))
        self.assertEqual(len(parsed["rows"]), 1)

    def test_markdown_table_gets_a_helpful_error(self):
        with open(sup.fixture("markdown_table.md"), encoding="utf-8") as fh:
            with self.assertRaises(BenchParseError) as ctx:
                parse_bench_output(fh.read())
        self.assertIn("-o json", str(ctx.exception))

    def test_empty_output_is_an_error(self):
        with self.assertRaises(BenchParseError):
            parse_bench_output("   \n")

    def test_unrelated_json_is_an_error(self):
        with self.assertRaises(BenchParseError):
            parse_bench_output('[{"hello": "world"}]')


class TestLabels(unittest.TestCase):
    def test_labels(self):
        rows = sup.load_fixture_json("synthetic_depths.json")
        self.assertEqual([test_label(r) for r in rows], ["pp512", "tg128", "pp512 @ d4096", "tg128 @ d4096"])
        self.assertEqual(test_label({"n_prompt": 512, "n_gen": 128}), "pp512+tg128")


class BuildReceiptTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_builds_receipt_from_doc_rows_without_a_model_file(self):
        rows = sup.load_fixture_json("llama_bench_doc_example.json")
        receipt = build_receipt(rows, source_kind="from-json")

        self.assertEqual(receipt["schema"], SCHEMA)
        self.assertEqual(receipt["generated_at"][-1], "Z")
        self.assertEqual(len(receipt["tests"]), 2)
        model = receipt["models"][0]
        self.assertEqual(model["filename"], "models/Qwen2.5-7B-Instruct-Q4_K_M.gguf")
        self.assertFalse(model["exists"])
        self.assertIsNone(model["sha256"])
        self.assertAlmostEqual(model["bits_per_weight"], 4.913, places=3)
        self.assertTrue(any("model file not found" in w for w in receipt["warnings"]))
        pp = receipt["tests"][0]
        self.assertEqual(pp["test"], "pp512")
        self.assertEqual(pp["reps"], 5)
        self.assertAlmostEqual(pp["cv_pct"], 1.98, places=2)
        self.assertEqual(receipt["llama_bench"], rows)

    def test_hashes_and_reads_the_model_file(self):
        model_path = os.path.join(self.tmp.name, "model.gguf")
        sup.write_gguf(model_path, sup.toy_gguf_entries())
        with open(model_path, "rb") as fh:
            expected_sha = hashlib.sha256(fh.read()).hexdigest()
        rows = sup.load_fixture_json("synthetic_depths.json")

        receipt = build_receipt(
            rows,
            source_kind="wrapped",
            command=["llama-bench", "-m", "model.gguf", "-o", "json"],
            model_paths={rows[0]["model_filename"]: model_path},
            environment=sup.sample_env(),
        )

        model = receipt["models"][0]
        self.assertEqual(model["sha256"], expected_sha)
        self.assertTrue(model["exists"])
        self.assertEqual(model["gguf"]["architecture"], "qwen2")
        self.assertEqual(model["gguf"]["context_length"], 32768)
        self.assertEqual(model["file_size_bytes"], os.path.getsize(model_path))

    def test_no_hash_skips_the_digest(self):
        model_path = os.path.join(self.tmp.name, "model.gguf")
        sup.write_gguf(model_path, sup.toy_gguf_entries())
        rows = sup.load_fixture_json("synthetic_depths.json")
        receipt = build_receipt(
            rows, source_kind="wrapped", model_paths={rows[0]["model_filename"]: model_path},
            hash_models=False,
        )
        self.assertIsNone(receipt["models"][0]["sha256"])
        self.assertIsNotNone(receipt["models"][0]["gguf"])

    def test_warns_about_short_runs_high_spread_and_missing_peak(self):
        rows = sup.load_fixture_json("synthetic_depths.json")
        rows[0]["samples_ts"] = [1.0, 2.0]
        rows[0]["avg_ts"] = 100.0
        rows[0]["stddev_ts"] = 20.0
        env = sup.sample_env()
        env["gpus"][0].pop("vram_peak_mib")

        receipt = build_receipt(rows, source_kind="wrapped", environment=env)

        joined = "\n".join(receipt["warnings"])
        self.assertIn("only 2 repetition(s)", joined)
        self.assertIn("spread is 20.0%", joined)
        self.assertIn("peak VRAM was not sampled", joined)

    def test_prelude_warning(self):
        receipt = build_receipt(
            sup.load_fixture_json("llama_bench_doc_example.json"),
            source_kind="wrapped", prelude_lines=2,
        )
        self.assertTrue(any("non-JSON output" in w for w in receipt["warnings"]))
        self.assertEqual(receipt["source"]["prelude_lines"], 2)

    def test_utc_now_format(self):
        self.assertRegex(utc_now(), r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


if __name__ == "__main__":
    unittest.main()
