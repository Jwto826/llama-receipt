"""Shared helpers for the llama-receipt test suite."""

import copy
import json
import os
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def fixture(name):
    return os.path.join(FIXTURES, name)


def load_fixture_json(name):
    with open(fixture(name), "r", encoding="utf-8") as fh:
        return json.load(fh)


# ------------------------------------------------------------------ GGUF bytes

def g_str(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def kv_string(key, value):
    return (key, 8, g_str(value))


def kv_u32(key, value):
    return (key, 4, struct.pack("<I", value))


def kv_bool(key, value):
    return (key, 7, struct.pack("<?", bool(value)))


def kv_arr_u32(key, values):
    payload = struct.pack("<I", 4) + struct.pack("<Q", len(values))
    payload += struct.pack("<" + "I" * len(values), *values)
    return (key, 9, payload)


def kv_arr_string(key, values):
    payload = struct.pack("<I", 8) + struct.pack("<Q", len(values))
    for value in values:
        payload += g_str(value)
    return (key, 9, payload)


def gguf_bytes(entries, version=3, tensor_count=0):
    out = bytearray(b"GGUF")
    out += struct.pack("<I", version)
    out += struct.pack("<Q", tensor_count)
    out += struct.pack("<Q", len(entries))
    for key, vtype, payload in entries:
        key_bytes = key.encode("utf-8")
        out += struct.pack("<Q", len(key_bytes)) + key_bytes
        out += struct.pack("<I", vtype) + payload
    return bytes(out)


def write_gguf(path, entries, version=3, tensor_count=0):
    with open(path, "wb") as fh:
        fh.write(gguf_bytes(entries, version=version, tensor_count=tensor_count))
    return path


def toy_gguf_entries(arch="qwen2", name="Qwen2.5 7B Instruct"):
    return [
        kv_string("general.architecture", arch),
        kv_string("general.name", name),
        kv_u32("general.file_type", 15),
        kv_u32(arch + ".context_length", 32768),
        kv_u32(arch + ".block_count", 28),
        kv_u32(arch + ".embedding_length", 3584),
        kv_u32(arch + ".attention.head_count", 28),
        kv_u32(arch + ".attention.head_count_kv", 4),
        kv_u32(arch + ".attention.key_length", 128),
        kv_u32(arch + ".attention.value_length", 128),
        kv_arr_string("tokenizer.ggml.tokens", ["<unk>", "<s>", "</s>"]),
        kv_string("tokenizer.ggml.model", "gpt2"),
    ]


# ------------------------------------------------------------------ receipts

def sample_env(peak=15000.0, driver="566.36", gpu="NVIDIA GeForce RTX 5060 Ti"):
    return {
        "os": "Linux",
        "os_release": "6.8.0",
        "os_version": "#1 SMP",
        "machine": "x86_64",
        "python": "3.12.0",
        "cpu_model": "AMD Ryzen 7 7700X 8-Core Processor",
        "cpu_cores": 16,
        "ram_gib": 32.0,
        "gpus": [
            {
                "index": 0,
                "name": gpu,
                "vram_total_mib": 16311.0,
                "driver_version": driver,
                "vram_peak_mib": peak,
            }
        ],
    }


def build_complete_receipt(tmpdir, rows=None, env=None, command=None, model_name="model.gguf"):
    """Build a receipt whose model file exists (toy GGUF) and env is complete."""
    from llama_receipt.emit import build_receipt

    if rows is None:
        rows = copy.deepcopy(load_fixture_json("synthetic_depths.json"))
    model_path = os.path.join(tmpdir, model_name)
    if not os.path.exists(model_path):
        write_gguf(model_path, toy_gguf_entries())
    receipt = build_receipt(
        rows,
        source_kind="wrapped",
        command=command or ["llama-bench", "-m", model_name, "-o", "json"],
        environment=copy.deepcopy(env if env is not None else sample_env()),
        model_paths={rows[0]["model_filename"]: model_path},
        hash_models=True,
    )
    return receipt
