import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _support as sup  # noqa: E402


def run_cli(*args, cwd=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = sup.SRC + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "llama_receipt"] + list(args),
        cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
    )


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_version(self):
        proc = run_cli("--version")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("llama-receipt 0.1.0", proc.stdout)

    def test_no_arguments_prints_help(self):
        proc = run_cli()
        self.assertEqual(proc.returncode, 2)
        self.assertIn("usage", proc.stdout.lower())

    def test_from_json_writes_receipt_and_markdown(self):
        proc = run_cli("from-json", sup.fixture("llama_bench_doc_example.json"), cwd=self.tmp.name)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        receipt_path = os.path.join(self.tmp.name, "receipt.json")
        md_path = os.path.join(self.tmp.name, "receipt.md")
        self.assertTrue(os.path.isfile(receipt_path))
        self.assertTrue(os.path.isfile(md_path))
        with open(receipt_path, encoding="utf-8") as fh:
            receipt = json.load(fh)
        self.assertEqual(receipt["schema"], "llama-receipt/v1")
        self.assertIsNone(receipt["environment"])
        self.assertEqual(len(receipt["tests"]), 2)
        with open(md_path, encoding="utf-8") as fh:
            self.assertIn("### llama-bench receipt", fh.read())
        self.assertIn("E_ENV", proc.stderr)

    def test_from_json_no_md(self):
        proc = run_cli("from-json", sup.fixture("llama_bench_doc_example.json"),
                       "-o", "r.json", "--no-md", "--no-hash", cwd=self.tmp.name)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(os.path.isfile(os.path.join(self.tmp.name, "r.json")))
        self.assertFalse(os.path.isfile(os.path.join(self.tmp.name, "r.md")))

    def test_from_json_with_model_path_hashes_the_file(self):
        model_path = os.path.join(self.tmp.name, "toy.gguf")
        sup.write_gguf(model_path, sup.toy_gguf_entries())
        proc = run_cli("from-json", sup.fixture("llama_bench_doc_example.json"),
                       "-o", "r.json", "--no-md", "--model", model_path, cwd=self.tmp.name)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        with open(os.path.join(self.tmp.name, "r.json"), encoding="utf-8") as fh:
            receipt = json.load(fh)
        self.assertEqual(len(receipt["models"][0]["sha256"]), 64)
        self.assertEqual(receipt["models"][0]["gguf"]["architecture"], "qwen2")

    def test_check_fails_for_a_receipt_without_environment(self):
        run_cli("from-json", sup.fixture("llama_bench_doc_example.json"), "-o", "r.json", "--no-md",
                cwd=self.tmp.name)
        proc = run_cli("check", "r.json", cwd=self.tmp.name)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("ERROR", proc.stdout)
        self.assertIn("E_ENV", proc.stdout)

        proc_json = run_cli("check", "r.json", "--json", cwd=self.tmp.name)
        self.assertEqual(proc_json.returncode, 1)
        findings = json.loads(proc_json.stdout)
        self.assertTrue(any(f["code"] == "E_ENV" for f in findings))

    def test_check_passes_for_a_complete_receipt(self):
        receipt = sup.build_complete_receipt(self.tmp.name)
        path = os.path.join(self.tmp.name, "complete.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(receipt, fh)
        proc = run_cli("check", path)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("PASS", proc.stdout)

    def test_check_warns_about_stddev_mismatch_but_still_passes(self):
        rows = sup.load_fixture_json("llama_bench_22300_stddev.json")
        receipt = sup.build_complete_receipt(self.tmp.name, rows=rows)
        path = os.path.join(self.tmp.name, "stddev.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(receipt, fh)
        proc = run_cli("check", path)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("PASS", proc.stdout)
        self.assertIn("W_STDDEV_MISMATCH", proc.stdout)

    def test_compare_exit_codes(self):
        receipt = sup.build_complete_receipt(self.tmp.name)
        a = os.path.join(self.tmp.name, "a.json")
        with open(a, "w", encoding="utf-8") as fh:
            json.dump(receipt, fh)

        proc_same = run_cli("compare", a, a)
        self.assertEqual(proc_same.returncode, 0)
        self.assertIn("identical-setup", proc_same.stdout)

        changed = json.loads(json.dumps(receipt))
        for row in changed["llama_bench"]:
            row["type_k"] = "q8_0"
            row["build_number"] = 7000
        b = os.path.join(self.tmp.name, "b.json")
        with open(b, "w", encoding="utf-8") as fh:
            json.dump(changed, fh)

        proc_diff = run_cli("compare", a, b, "--md", os.path.join(self.tmp.name, "cmp.md"))
        self.assertEqual(proc_diff.returncode, 1)
        self.assertIn("not-comparable", proc_diff.stdout)
        self.assertTrue(os.path.isfile(os.path.join(self.tmp.name, "cmp.md")))

        proc_json = run_cli("compare", a, b, "--json")
        self.assertEqual(json.loads(proc_json.stdout)["differing_groups"], ["engine", "kv_cache"])

    def test_compare_missing_file_is_exit_2(self):
        proc = run_cli("compare", "nope.json", "nope2.json", cwd=self.tmp.name)
        self.assertEqual(proc.returncode, 2)

    def test_render_prints_to_stdout(self):
        receipt = sup.build_complete_receipt(self.tmp.name)
        path = os.path.join(self.tmp.name, "complete.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(receipt, fh)
        proc = run_cli("render", path)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("### llama-bench receipt", proc.stdout)

    def test_wrap_captures_a_command_that_prints_llama_bench_json(self):
        script = "print(open(%r, encoding='utf-8').read())" % sup.fixture("llama_bench_preamble.txt")
        proc = run_cli("wrap", "--label", "first-run", "--", sys.executable, "-c", script,
                       cwd=self.tmp.name)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        path = os.path.join(self.tmp.name, "receipt.json")
        with open(path, encoding="utf-8") as fh:
            receipt = json.load(fh)
        self.assertEqual(receipt["source"]["kind"], "wrapped")
        self.assertEqual(receipt["label"], "first-run")
        self.assertEqual(receipt["source"]["prelude_lines"], 2)
        self.assertEqual(receipt["source"]["command"][0], sys.executable)
        self.assertTrue(os.path.isfile(os.path.join(self.tmp.name, "receipt.md")))
        self.assertTrue(any("non-JSON output" in w for w in receipt["warnings"]))

    def test_wrap_passes_through_the_exit_code_and_still_writes_the_receipt(self):
        script = ("import sys; print(open(%r, encoding='utf-8').read()); sys.exit(4)"
                  % sup.fixture("llama_bench_doc_example.json"))
        proc = run_cli("wrap", "-o", "out.json", "--no-md", "--", sys.executable, "-c", script,
                       cwd=self.tmp.name)
        self.assertEqual(proc.returncode, 4)
        self.assertTrue(os.path.isfile(os.path.join(self.tmp.name, "out.json")))

    def test_wrap_rejects_markdown_output_with_a_hint(self):
        script = "print(open(%r, encoding='utf-8').read())" % sup.fixture("markdown_table.md")
        proc = run_cli("wrap", "--", sys.executable, "-c", script, cwd=self.tmp.name)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("-o json", proc.stderr)

    def test_wrap_finds_and_hashes_a_model_file_in_cwd(self):
        model_dir = os.path.join(self.tmp.name, "models")
        os.makedirs(model_dir)
        sup.write_gguf(os.path.join(model_dir, "Qwen2.5-7B-Instruct-Q4_K_M.gguf"),
                       sup.toy_gguf_entries())
        script = "print(open(%r, encoding='utf-8').read())" % sup.fixture("llama_bench_doc_example.json")
        proc = run_cli("wrap", "-o", "r.json", "--no-md", "--no-sample", "--",
                       sys.executable, "-c", script, cwd=self.tmp.name)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        with open(os.path.join(self.tmp.name, "r.json"), encoding="utf-8") as fh:
            receipt = json.load(fh)
        model = receipt["models"][0]
        self.assertTrue(model["exists"])
        self.assertEqual(len(model["sha256"]), 64)
        self.assertEqual(model["gguf"]["context_length"], 32768)

    def test_wrap_without_command_is_exit_2(self):
        proc = run_cli("wrap")
        self.assertEqual(proc.returncode, 2)

    def test_wrap_missing_binary_is_127(self):
        proc = run_cli("wrap", "--", "definitely-not-a-real-binary-xyz", cwd=self.tmp.name)
        self.assertEqual(proc.returncode, 127)


if __name__ == "__main__":
    unittest.main()
