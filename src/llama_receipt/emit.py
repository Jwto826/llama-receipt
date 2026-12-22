"""Parse llama-bench output and build the receipt JSON.

Receipt schema `llama-receipt/v1`

    {
      "schema": "llama-receipt/v1",
      "generated_at": "<UTC ISO-8601>",
      "tool": {"name": "llama-receipt", "version": "..."},
      "label": "..." | null,
      "source": {"kind": "wrapped" | "from-json", "command": [...] | null,
                 "prelude_lines": 0},
      "environment": {...} | null,
      "models": [ {filename, path, exists, size_bytes, file_size_bytes, sha256,
                   model_type, n_params, bits_per_weight, gguf} ],
      "tests": [ {test, kind, n_prompt, n_gen, n_depth, avg_ts, stddev_ts,
                  cv_pct, reps, type_k, type_v, n_batch, n_ubatch, n_threads,
                  n_gpu_layers, flash_attn, backends, gpu_info, build_commit,
                  build_number, model_filename, test_time} ],
      "warnings": ["..."],
      "llama_bench": [ <the original llama-bench JSON rows, verbatim> ]
    }
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Tuple

from . import SCHEMA, __version__
from .gguf import describe_gguf

_HASH_CHUNK = 4 * 1024 * 1024


class BenchParseError(ValueError):
    """Raised when text does not contain llama-bench JSON output."""


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _looks_like_row(obj: Any) -> bool:
    return isinstance(obj, dict) and ("avg_ts" in obj or "avg_ns" in obj) and "n_prompt" in obj


def _rows_from(obj: Any) -> Optional[List[Dict[str, Any]]]:
    if isinstance(obj, list) and obj and all(_looks_like_row(r) for r in obj):
        return obj
    if _looks_like_row(obj):
        return [obj]
    return None


def parse_bench_output(text: str) -> Dict[str, Any]:
    """Find llama-bench JSON (array, single object or JSONL) inside `text`.

    Returns {"rows", "format", "prelude_lines"}. Raises BenchParseError.
    Tolerates leading non-JSON noise on stdout (e.g. `ggml_vulkan: Found ...`),
    which llama-bench has been known to print before its JSON.
    """
    if text is None:
        raise BenchParseError("no benchmark output to parse")
    s = text.lstrip("\ufeff").strip()
    if not s:
        raise BenchParseError("benchmark output is empty")

    # 1) Plain JSON document.
    if s[0] in "[{":
        try:
            rows = _rows_from(json.loads(s))
            if rows:
                return {"rows": rows, "format": "json", "prelude_lines": 0}
        except json.JSONDecodeError:
            pass

    # 2) JSON Lines (one llama-bench row per line).
    lines = [ln for ln in s.splitlines() if ln.strip()]
    try:
        parsed = [json.loads(ln) for ln in lines]
        if parsed and all(isinstance(p, dict) for p in parsed) and all(_looks_like_row(p) for p in parsed):
            return {"rows": parsed, "format": "jsonl", "prelude_lines": 0}
    except json.JSONDecodeError:
        pass

    # 3) JSON embedded after noise: try every '[' (and a leading '{').
    decoder = json.JSONDecoder()
    candidates: List[int] = [i for i, ch in enumerate(s) if ch == "["]
    if s[0] == "{":
        candidates.insert(0, 0)
    for pos in candidates[:400]:
        try:
            obj, end = decoder.raw_decode(s[pos:])
        except json.JSONDecodeError:
            continue
        rows = _rows_from(obj)
        if rows:
            prelude = s[:pos]
            prelude_lines = len([ln for ln in prelude.splitlines() if ln.strip()])
            return {"rows": rows, "format": "json", "prelude_lines": prelude_lines}

    if "|" in s and "t/s" in s:
        hint = "the output looks like llama-bench's markdown table; re-run it with `-o json`"
    else:
        hint = "expected llama-bench JSON (run it with `-o json` or `-o jsonl`)"
    raise BenchParseError("could not find llama-bench JSON in the output: " + hint)


def test_kind(row: Dict[str, Any]) -> str:
    pp = int(row.get("n_prompt") or 0)
    tg = int(row.get("n_gen") or 0)
    if pp and tg:
        return "pg"
    if pp:
        return "pp"
    if tg:
        return "tg"
    return "?"


def test_label(row: Dict[str, Any]) -> str:
    pp = int(row.get("n_prompt") or 0)
    tg = int(row.get("n_gen") or 0)
    depth = int(row.get("n_depth") or 0)
    kind = test_kind(row)
    if kind == "pg":
        base = "pp%d+tg%d" % (pp, tg)
    elif kind == "pp":
        base = "pp%d" % pp
    elif kind == "tg":
        base = "tg%d" % tg
    else:
        base = "?"
    if depth:
        base += " @ d%d" % depth
    return base


def hash_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _to_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _to_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _split_model_filename(filename: str) -> List[str]:
    """Candidate paths for a model_filename recorded by llama-bench."""
    name = str(filename)
    candidates = [name]
    if "\\" in name and os.sep != "\\":
        candidates.append(name.replace("\\", os.sep))
    if "/" in name and os.sep != "/":
        candidates.append(name.replace("/", os.sep))
    return candidates


def _find_model_file(filename: str, model_paths: Optional[Dict[str, str]] = None) -> Optional[str]:
    if model_paths and filename in model_paths:
        return model_paths[filename]
    for candidate in _split_model_filename(filename):
        if os.path.isfile(candidate):
            return candidate
    return None


def build_receipt(
    rows: List[Dict[str, Any]],
    *,
    source_kind: str,
    command: Optional[List[str]] = None,
    environment: Optional[Dict[str, Any]] = None,
    model_paths: Optional[Dict[str, str]] = None,
    hash_models: bool = True,
    prelude_lines: int = 0,
    label: Optional[str] = None,
    warnings: Optional[List[str]] = None,
    on_hash=None,
) -> Dict[str, Any]:
    """Build the receipt dictionary from llama-bench rows plus provenance."""
    notes: List[str] = list(warnings or [])

    if prelude_lines:
        notes.append(
            "ignored %d line(s) of non-JSON output before the llama-bench JSON "
            "(llama-bench can print device info before its JSON; see "
            "ggml-org/llama.cpp issue #15554)" % prelude_lines
        )

    # --- models -------------------------------------------------------------
    models: List[Dict[str, Any]] = []
    seen: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        filename = str(row.get("model_filename") or "")
        if filename in seen:
            continue
        entry: Dict[str, Any] = {
            "filename": filename,
            "path": None,
            "exists": False,
            "size_bytes": _to_int(row.get("model_size")),
            "file_size_bytes": None,
            "sha256": None,
            "model_type": row.get("model_type"),
            "n_params": _to_int(row.get("model_n_params")),
            "bits_per_weight": None,
            "gguf": None,
        }
        if entry["size_bytes"] and entry["n_params"]:
            entry["bits_per_weight"] = round(entry["size_bytes"] * 8.0 / entry["n_params"], 3)

        path = _find_model_file(filename, model_paths) if filename else None
        if path is None:
            notes.append(
                "model file not found at %r; sha256 and GGUF header were not recorded" % (filename,)
            )
        else:
            entry["path"] = os.path.abspath(path)
            entry["exists"] = True
            try:
                entry["file_size_bytes"] = os.path.getsize(path)
            except OSError:
                entry["file_size_bytes"] = None
            if hash_models:
                if on_hash is not None:
                    try:
                        on_hash(path, entry["file_size_bytes"])
                    except Exception:  # pragma: no cover - progress hook only
                        pass
                try:
                    entry["sha256"] = hash_file(path)
                except OSError as exc:
                    notes.append("could not hash model file %r: %s" % (path, exc))
            gguf, gguf_err = describe_gguf(path)
            if gguf is not None:
                entry["gguf"] = gguf
            elif gguf_err:
                entry["gguf_error"] = gguf_err
        seen[filename] = entry
        models.append(entry)

    # --- tests --------------------------------------------------------------
    tests: List[Dict[str, Any]] = []
    for row in rows:
        avg_ts = _to_float(row.get("avg_ts"))
        stddev_ts = _to_float(row.get("stddev_ts"))
        samples = row.get("samples_ts")
        reps = len(samples) if isinstance(samples, list) else None
        cv = None
        if avg_ts and stddev_ts is not None and avg_ts > 0:
            cv = round(100.0 * stddev_ts / avg_ts, 2)
        entry = {
            "test": test_label(row),
            "kind": test_kind(row),
            "model_filename": row.get("model_filename"),
            "n_prompt": _to_int(row.get("n_prompt")),
            "n_gen": _to_int(row.get("n_gen")),
            "n_depth": _to_int(row.get("n_depth")),
            "avg_ts": avg_ts,
            "stddev_ts": stddev_ts,
            "cv_pct": cv,
            "reps": reps,
            "type_k": row.get("type_k"),
            "type_v": row.get("type_v"),
            "n_batch": _to_int(row.get("n_batch")),
            "n_ubatch": _to_int(row.get("n_ubatch")),
            "n_threads": _to_int(row.get("n_threads")),
            "n_gpu_layers": row.get("n_gpu_layers"),
            "flash_attn": row.get("flash_attn"),
            "backends": row.get("backends"),
            "gpu_info": row.get("gpu_info"),
            "build_commit": row.get("build_commit"),
            "build_number": row.get("build_number"),
            "test_time": row.get("test_time"),
        }
        tests.append(entry)

        if reps is not None and reps < 3:
            notes.append("%s: only %d repetition(s) recorded; 3+ is the usual minimum" % (entry["test"], reps))
        if cv is not None and cv > 5.0:
            notes.append("%s: run-to-run spread is %.1f%% of the mean" % (entry["test"], cv))
        if _to_int(row.get("flash_attn")) == -1:
            notes.append(
                "%s: flash attention left at auto (-1); record on/off if it could affect the number"
                % entry["test"]
            )

    if environment is not None and environment.get("gpus"):
        has_peak = any(g.get("vram_peak_mib") is not None for g in environment["gpus"])
        if not has_peak:
            notes.append(
                "peak VRAM was not sampled; whether the model stayed fully on the GPU is not verified"
            )

    receipt: Dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at": utc_now(),
        "tool": {"name": "llama-receipt", "version": __version__},
        "label": label,
        "source": {
            "kind": source_kind,
            "command": list(command) if command else None,
            "prelude_lines": int(prelude_lines or 0),
        },
        "environment": environment,
        "models": models,
        "tests": tests,
        "warnings": notes,
        "llama_bench": rows,
    }
    return receipt
