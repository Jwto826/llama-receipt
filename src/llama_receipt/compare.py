"""Decide whether two receipts can be compared, and if not, why.

The core idea: a comparison is only meaningful when both sides measured the
same workload on the same model; everything else should be either identical
(an "identical setup") or differ in exactly one group of settings (a
"single-variable" comparison). Differences spread over two or more groups are
confounded and the verdict is "not-comparable".
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .emit import test_label

# Groups of row / environment fields. A difference in one group is a
# controlled experiment; differences in several groups are confounded.
GROUPS: Dict[str, List[str]] = {
    "engine": ["build_commit", "build_number", "backends"],
    "hardware": ["gpu_info"],
    "model": ["model_type", "model_size", "model_n_params"],
    "kv_cache": ["type_k", "type_v"],
    "offload": [
        "n_gpu_layers", "n_cpu_moe", "split_mode", "main_gpu", "no_kv_offload",
        "devices", "tensor_split", "tensor_buft_overrides",
    ],
    "parallel": ["n_batch", "n_ubatch", "n_threads", "cpu_mask", "cpu_strict", "poll"],
    "kernels": [
        "flash_attn", "use_mmap", "use_direct_io", "repack", "fit_target",
        "fit_min_ctx", "embeddings", "no_op_offload", "no_host",
    ],
}

_FIELD_GROUP = {field: group for group, fields in GROUPS.items() for field in fields}


def _rows(receipt: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = receipt.get("llama_bench")
    return rows if isinstance(rows, list) else []


def _row_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        row.get("model_filename"),
        row.get("model_type"),
        row.get("model_size"),
        test_label(row),
    )


def _key_text(key: Tuple[Any, ...]) -> str:
    filename, model_type, _size, label = key
    return "%s | %s | %s" % (filename, model_type, label)


def _sha_map(receipt: Dict[str, Any]) -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for model in receipt.get("models") or []:
        out[str(model.get("filename") or "")] = model.get("sha256")
    return out


def _env_value(receipt: Dict[str, Any], key: str) -> Optional[Any]:
    env = receipt.get("environment")
    if not isinstance(env, dict):
        return None
    if key == "driver_version":
        gpus = env.get("gpus") or []
        return gpus[0].get("driver_version") if gpus else None
    if key == "gpu_names":
        gpus = env.get("gpus") or []
        return [g.get("name") for g in gpus] if gpus else None
    if key == "os":
        os_name = env.get("os")
        if not os_name:
            return None
        return os_name + (" " + str(env.get("os_release")) if env.get("os_release") else "")
    return env.get(key)


def _fmt_delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None or a == 0:
        return None
    return round((b - a) / a * 100.0, 1)


def compare_receipts(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    rows_a, rows_b = _rows(a), _rows(b)
    sha_a, sha_b = _sha_map(a), _sha_map(b)

    index_b: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for row in rows_b:
        index_b.setdefault(_row_key(row), []).append(row)

    matched: List[Dict[str, Any]] = []
    unmatched_a: List[str] = []
    used_b: set = set()
    differences: List[Dict[str, Any]] = []
    seen_diff = set()
    caveats: List[str] = []

    def add_diff(group: str, field: str, va: Any, vb: Any) -> None:
        marker = (group, field, repr(va), repr(vb))
        if marker in seen_diff:
            return
        seen_diff.add(marker)
        differences.append({"group": group, "field": field, "a": va, "b": vb})

    for row_a in rows_a:
        key = _row_key(row_a)
        bucket = index_b.get(key)
        if not bucket:
            unmatched_a.append(_key_text(key))
            continue
        row_b = bucket.pop(0)
        used_b.add(id(row_b))

        for field, group in _FIELD_GROUP.items():
            va, vb = row_a.get(field), row_b.get(field)
            if va != vb:
                add_diff(group, field, va, vb)

        filename = row_a.get("model_filename")
        sa = sha_a.get(str(filename))
        sb = sha_b.get(str(filename))
        if sa and sb and sa != sb:
            add_diff("model", "sha256", sa, sb)
        elif sa is None or sb is None:
            which = []
            if sa is None:
                which.append("a")
            if sb is None:
                which.append("b")
            msg = "model sha256 missing on side %s; matched by filename/type/size only" % "/".join(which)
            if msg not in caveats:
                caveats.append(msg)

        avg_a, avg_b = row_a.get("avg_ts"), row_b.get("avg_ts")
        sd_a, sd_b = row_a.get("stddev_ts"), row_b.get("stddev_ts")
        matched.append({
            "test": test_label(row_a),
            "model_filename": filename,
            "a_avg_ts": avg_a,
            "a_stddev_ts": sd_a,
            "b_avg_ts": avg_b,
            "b_stddev_ts": sd_b,
            "delta_pct": _fmt_delta(avg_a, avg_b),
        })

    if matched:
        for field in ("driver_version", "gpu_names", "os", "cpu_model"):
            va, vb = _env_value(a, field), _env_value(b, field)
            if va is not None and vb is not None and va != vb:
                add_diff("hardware", field, va, vb)
            elif (va is None) != (vb is None) and field in ("driver_version", "gpu_names"):
                side = "a" if va is None else "b"
                msg = "%s missing in the environment on side %s" % (field, side)
                if msg not in caveats:
                    caveats.append(msg)
    if a.get("environment") is None:
        caveats.append("environment not recorded on side a")
    if b.get("environment") is None:
        caveats.append("environment not recorded on side b")

    unmatched_b = [_key_text(_row_key(r)) for r in rows_b if id(r) not in used_b]

    differing_groups = sorted({d["group"] for d in differences})
    if not matched:
        verdict = "not-comparable"
        reason = "no test with the same model and workload (n_prompt / n_gen / n_depth) on both sides"
    elif not differing_groups:
        verdict = "identical-setup"
        reason = "every matched test has the same setup on both sides"
    elif len(differing_groups) == 1:
        verdict = "single-variable"
        reason = "matched tests differ only in: %s" % differing_groups[0]
    else:
        verdict = "not-comparable"
        reason = "matched tests differ in several groups at once: %s" % ", ".join(differing_groups)

    return {
        "verdict": verdict,
        "reason": reason,
        "differing_groups": differing_groups,
        "differences": differences,
        "caveats": caveats,
        "matched": matched,
        "unmatched_a": unmatched_a,
        "unmatched_b": unmatched_b,
        "rows_a": len(rows_a),
        "rows_b": len(rows_b),
    }


def render_compare_markdown(result: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("### llama-receipt compare")
    lines.append("")
    lines.append("**Verdict:** `%s` — %s" % (result["verdict"], result["reason"]))
    lines.append("")
    if result["differences"]:
        lines.append("| group | field | a | b |")
        lines.append("|---|---|---|---|")
        for d in result["differences"]:
            lines.append("| %s | %s | `%s` | `%s` |" % (
                d["group"], d["field"], _cell(d["a"]), _cell(d["b"])))
        lines.append("")
    if result["matched"]:
        lines.append("| test | a t/s | b t/s | delta |")
        lines.append("|---|---:|---:|---:|")
        for m in result["matched"]:
            delta = "" if m["delta_pct"] is None else "%+.1f%%" % m["delta_pct"]
            lines.append("| %s | %s | %s | %s |" % (
                m["test"], _num(m["a_avg_ts"]), _num(m["b_avg_ts"]), delta))
        lines.append("")
    if result["unmatched_a"] or result["unmatched_b"]:
        lines.append("Unmatched tests: %d in a, %d in b" % (
            len(result["unmatched_a"]), len(result["unmatched_b"])))
        lines.append("")
    if result["caveats"]:
        for caveat in result["caveats"]:
            lines.append("- caveat: %s" % caveat)
    return "\n".join(lines).rstrip() + "\n"


def _num(value: Any) -> str:
    if isinstance(value, (int, float)):
        return "%.2f" % value
    return "—"


def _cell(value: Any) -> str:
    if value is None:
        return "—"
    text = str(value).replace("|", "\\|").replace("`", "'")
    return text if len(text) <= 60 else text[:57] + "..."
