import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _support as sup  # noqa: E402

from llama_receipt.gguf import GGUFError, describe_gguf, read_gguf_metadata  # noqa: E402


class GGUFReaderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_reads_whitelisted_architecture_fields(self):
        path = os.path.join(self.tmp.name, "toy.gguf")
        sup.write_gguf(path, sup.toy_gguf_entries(), tensor_count=291)

        meta = read_gguf_metadata(path)

        self.assertEqual(meta["version"], 3)
        self.assertEqual(meta["tensor_count"], 291)
        self.assertEqual(meta["architecture"], "qwen2")
        self.assertEqual(meta["name"], "Qwen2.5 7B Instruct")
        self.assertEqual(meta["file_type"], 15)
        self.assertEqual(meta["context_length"], 32768)
        self.assertEqual(meta["block_count"], 28)
        self.assertEqual(meta["embedding_length"], 3584)
        self.assertEqual(meta["head_count"], 28)
        self.assertEqual(meta["head_count_kv"], 4)
        self.assertEqual(meta["key_length"], 128)
        self.assertEqual(meta["value_length"], 128)

    def test_stops_at_tokenizer_tokens_and_skips_string_arrays(self):
        path = os.path.join(self.tmp.name, "tokens.gguf")
        entries = sup.toy_gguf_entries() + [sup.kv_string("general.license", "mit")]
        sup.write_gguf(path, entries)

        meta = read_gguf_metadata(path)

        self.assertTrue(meta["stopped_early"])

    def test_reads_per_layer_head_count_kv_array(self):
        arch = "qwen3next"
        entries = [
            sup.kv_string("general.architecture", arch),
            sup.kv_u32(arch + ".context_length", 262144),
            sup.kv_arr_u32(arch + ".attention.head_count_kv", [4, 4, 4, 0, 0, 4]),
            sup.kv_u32(arch + ".full_attention_interval", 4),
            sup.kv_u32(arch + ".expert_count", 128),
            sup.kv_u32(arch + ".expert_used_count", 8),
        ]
        path = os.path.join(self.tmp.name, "hybrid.gguf")
        sup.write_gguf(path, entries)

        meta = read_gguf_metadata(path)

        self.assertEqual(meta["head_count_kv"], [4, 4, 4, 0, 0, 4])
        self.assertEqual(meta["full_attention_interval"], 4)
        self.assertEqual(meta["expert_count"], 128)
        self.assertEqual(meta["expert_used_count"], 8)

    def test_skips_unknown_values_of_every_type(self):
        path = os.path.join(self.tmp.name, "mixed.gguf")
        entries = [
            sup.kv_string("general.architecture", "llama"),
            ("some.unknown.float", 6, __import__("struct").pack("<f", 3.5)),
            ("some.unknown.u64", 10, __import__("struct").pack("<Q", 2 ** 40)),
            ("some.unknown.bool", 7, __import__("struct").pack("<?", True)),
            ("some.unknown.str", 8, sup.g_str("x" * 5000)),
            ("some.unknown.arr", 9, __import__("struct").pack("<I", 4) + __import__("struct").pack("<Q", 3) + __import__("struct").pack("<III", 1, 2, 3)),
            sup.kv_u32("llama.context_length", 8192),
        ]
        sup.write_gguf(path, entries)

        meta = read_gguf_metadata(path)

        self.assertEqual(meta["architecture"], "llama")
        self.assertEqual(meta["context_length"], 8192)

    def test_rejects_non_gguf_magic(self):
        path = os.path.join(self.tmp.name, "not.gguf")
        with open(path, "wb") as fh:
            fh.write(b"NOPE" + b"\0" * 64)
        with self.assertRaises(GGUFError):
            read_gguf_metadata(path)

    def test_rejects_unsupported_version(self):
        path = os.path.join(self.tmp.name, "v1.gguf")
        sup.write_gguf(path, sup.toy_gguf_entries(), version=1)
        with self.assertRaises(GGUFError):
            read_gguf_metadata(path)

    def test_rejects_truncated_file(self):
        path = os.path.join(self.tmp.name, "cut.gguf")
        with open(path, "wb") as fh:
            fh.write(sup.gguf_bytes(sup.toy_gguf_entries())[:40])
        with self.assertRaises(GGUFError):
            read_gguf_metadata(path)

    def test_describe_gguf_returns_error_instead_of_raising(self):
        path = os.path.join(self.tmp.name, "bad.gguf")
        with open(path, "wb") as fh:
            fh.write(b"GGUF\x09\x00\x00\x00")
        meta, err = describe_gguf(path)
        self.assertIsNone(meta)
        self.assertIn("version", err)

        meta2, err2 = describe_gguf(os.path.join(self.tmp.name, "missing.gguf"))
        self.assertIsNone(meta2)
        self.assertTrue(err2)


if __name__ == "__main__":
    unittest.main()
