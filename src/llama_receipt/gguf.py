"""Minimal, read-only GGUF header reader (no dependencies).

Reads only the metadata section at the start of a GGUF file and keeps a small
whitelist of architecture facts that matter for a benchmark receipt
(architecture, name, trained context length, layer/head counts, sliding-window
metadata...). It never loads tensors and never reads the tokenizer arrays.

The format is documented in ggml-org/ggml docs/gguf.md (GGUF v2/v3).
"""

from __future__ import annotations

import struct
from typing import Any, Dict, List, Optional, Tuple

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types
_UINT8, _INT8, _UINT16, _INT16, _UINT32, _INT32 = 0, 1, 2, 3, 4, 5
_FLOAT32, _BOOL, _STRING, _ARRAY, _UINT64, _INT64, _FLOAT64 = 6, 7, 8, 9, 10, 11, 12

_SCALAR = {
    _UINT8: "<B",
    _INT8: "<b",
    _UINT16: "<H",
    _INT16: "<h",
    _UINT32: "<I",
    _INT32: "<i",
    _FLOAT32: "<f",
    _BOOL: "<?",
    _UINT64: "<Q",
    _INT64: "<q",
    _FLOAT64: "<d",
}

# Keys worth recording. Everything else is skipped (but still consumed so the
# parser can walk the metadata section).
_WANT_EXACT = {
    "general.architecture",
    "general.name",
    "general.file_type",
    "general.quantization_version",
    "general.size_label",
}
_WANT_SUFFIXES = (
    ".context_length",
    ".block_count",
    ".embedding_length",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
    ".attention.sliding_window",
    ".full_attention_interval",
    ".expert_count",
    ".expert_used_count",
    ".kv_lora_rank",
    ".vocab_size",
)

_MAX_STRING = 512
_MAX_ARRAY = 4096
# The tokenizer arrays are the biggest part of most GGUF metadata blocks and
# none of them matter here. llama.cpp writes them last.
_STOP_KEY = "tokenizer.ggml.tokens"


class GGUFError(Exception):
    """Raised when a file is not a readable little-endian GGUF v2/v3 header."""


def _want(key: str) -> bool:
    if key in _WANT_EXACT:
        return True
    return any(key.endswith(s) for s in _WANT_SUFFIXES)


def _read_exact(f, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise GGUFError("unexpected end of file while reading GGUF metadata")
    return data


def _u32(f) -> int:
    return struct.unpack("<I", _read_exact(f, 4))[0]


def _u64(f) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]


def _read_scalar(f, vtype: int) -> Any:
    fmt = _SCALAR[vtype]
    return struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0]


def _read_value(f, vtype: int, want: bool) -> Any:
    """Consume one metadata value; return it only if wanted, else None."""
    if vtype in _SCALAR:
        value = _read_scalar(f, vtype)
        return value if want else None

    if vtype == _STRING:
        n = _u64(f)
        if want and n <= _MAX_STRING:
            return _read_exact(f, n).decode("utf-8", "replace")
        # Skip the bytes without allocating a big string.
        remaining = n
        while remaining > 0:
            chunk = f.read(min(remaining, 1 << 20))
            if not chunk:
                raise GGUFError("unexpected end of file while skipping a string")
            remaining -= len(chunk)
        return None

    if vtype == _ARRAY:
        etype = _u32(f)
        count = _u64(f)
        if want and etype in _SCALAR and count <= _MAX_ARRAY:
            fmt = _SCALAR[etype]
            size = struct.calcsize(fmt)
            raw = _read_exact(f, size * count)
            return list(struct.unpack("<" + fmt[1:] * count, raw))
        if etype in _SCALAR:
            f.seek(count * struct.calcsize(_SCALAR[etype]), 1)
        elif etype == _STRING:
            for _ in range(count):
                n = _u64(f)
                f.seek(n, 1)
        elif etype == _ARRAY:
            for _ in range(count):
                _read_value(f, _ARRAY, False)
        else:
            raise GGUFError("unknown GGUF array element type %r" % (etype,))
        return None

    raise GGUFError("unknown GGUF metadata value type %r" % (vtype,))


def read_gguf_metadata(path: str) -> Dict[str, Any]:
    """Parse the whitelisted metadata of a GGUF file.

    Raises GGUFError for anything that is not a readable little-endian
    GGUF v2/v3 header.
    """
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise GGUFError("not a GGUF file (bad magic)")
        version = _u32(f)
        if version not in (2, 3):
            raise GGUFError("unsupported GGUF version %r (only 2 and 3 are read)" % (version,))
        tensor_count = _u64(f)
        kv_count = _u64(f)

        wanted: Dict[str, Any] = {}
        stopped_early = False
        read_entries = 0
        # A metadata block is normally a few thousand entries. Cap the loop so a
        # corrupt or hostile count cannot spin forever.
        if kv_count > 1_000_000:
            raise GGUFError("implausible metadata entry count %d" % kv_count)
        for _ in range(kv_count):
            key_len = _u64(f)
            if key_len > 1024:
                raise GGUFError("implausible metadata key length %d" % key_len)
            key = _read_exact(f, key_len).decode("utf-8", "replace")
            vtype = _u32(f)
            if key == _STOP_KEY:
                stopped_early = True
                break
            want = _want(key)
            value = _read_value(f, vtype, want)
            if want:
                wanted[key] = value
            read_entries += 1

    arch = wanted.get("general.architecture")
    if isinstance(arch, list):
        arch = arch[0] if arch else None

    def arch_value(suffix: str) -> Any:
        if not arch:
            return None
        return wanted.get(str(arch) + suffix)

    summary: Dict[str, Any] = {
        "version": version,
        "tensor_count": tensor_count,
        "metadata_entries": kv_count,
        "stopped_early": stopped_early,
        "architecture": arch,
        "name": wanted.get("general.name"),
        "file_type": wanted.get("general.file_type"),
        "size_label": wanted.get("general.size_label"),
        "context_length": arch_value(".context_length"),
        "block_count": arch_value(".block_count"),
        "embedding_length": arch_value(".embedding_length"),
        "head_count": arch_value(".attention.head_count"),
        "head_count_kv": arch_value(".attention.head_count_kv"),
        "key_length": arch_value(".attention.key_length"),
        "value_length": arch_value(".attention.value_length"),
        "sliding_window": arch_value(".attention.sliding_window"),
        "full_attention_interval": arch_value(".full_attention_interval"),
        "expert_count": arch_value(".expert_count"),
        "expert_used_count": arch_value(".expert_used_count"),
        "kv_lora_rank": arch_value(".kv_lora_rank"),
        "vocab_size": arch_value(".vocab_size"),
    }
    return summary


def describe_gguf(path: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Return (summary, error). Never raises for a bad file."""
    try:
        return read_gguf_metadata(path), None
    except (GGUFError, OSError) as exc:  # pragma: no cover - exercised in tests
        return None, str(exc)
