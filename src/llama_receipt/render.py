"""Render a receipt as a compact Markdown block for a README, an issue or a post."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def _esc(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _num(value: Any, digits: int = 2) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return ("%." + str(digits) + "f") % value
    return "—"


def _gib(num_bytes: Any, digits: int = 2) -> Optional[str]:
    if isinstance(num_bytes, (int, float)) and num_bytes > 0:
        return ("%." + str(digits) + "f GiB") % (num_bytes / (1024.0 ** 3))
    return None


def _flash(value: Any) -> str:
    if value in (-1, "-1", None):
        return "auto"
    if value in (1, True, "1", "on", "true"):
        return "on"
    if value in (0, False, "0", "off", "false"):
        return "off"
    return str(value)


def _gpu_line(gpu: Dict[str, Any]) -> str:
    parts = [str(gpu.get("name") or "GPU")]
    if gpu.get("driver_version"):
        parts.append("driver %s" % gpu["driver_version"])
    peak, total = gpu.get("vram_peak_mib"), gpu.get("vram_total_mib")
    if peak is not None and total is not None:
        parts.append("peak VRAM %.0f / %.0f MiB" % (peak, total))
    elif total is not None:
        parts.append("%.0f MiB VRAM" % total)
    return " · ".join(parts)


def _hardware_line(env: Optional[Dict[str, Any]]) -> str:
    if not isinstance(env, dict):
        return "not recorded"
    parts: List[str] = []
    for gpu in env.get("gpus") or []:
        parts.append(_gpu_line(gpu))
    if env.get("cpu_model"):
        parts.append(str(env["cpu_model"]))
    if env.get("ram_gib"):
        parts.append("%s GiB RAM" % env["ram_gib"])
    os_bits = " ".join(str(x) for x in (env.get("os"), env.get("os_release")) if x)
    if os_bits:
        parts.append(os_bits)
    return " · ".join(parts) if parts else "not recorded"


def render_markdown(receipt: Dict[str, Any]) -> str:
    lines: List[str] = ["### llama-bench receipt", ""]
    env = receipt.get("environment")
    models = receipt.get("models") or []
    tests = receipt.get("tests") or []
    rows = receipt.get("llama_bench") or []
    first_row = rows[0] if rows else {}

    for model in models:
        filename = model.get("filename")
        model_tests = [t for t in tests if t.get("model_filename") == filename]
        row0 = next((r for r in rows if r.get("model_filename") == filename), first_row)

        headline = "**Model** `%s` — %s" % (filename, model.get("model_type") or "?")
        size = _gib(model.get("size_bytes"))
        if size:
            headline += " · %s" % size
        if model.get("n_params"):
            headline += " · %.2f B params" % (model["n_params"] / 1e9)
        if model.get("bits_per_weight") is not None:
            headline += " · %.2f bits/weight" % model["bits_per_weight"]
        lines.append(headline)

        if model.get("sha256"):
            lines.append("**File** sha256 `%s`" % model["sha256"])
        else:
            lines.append("**File** sha256 not recorded")
        gguf = model.get("gguf")
        if isinstance(gguf, dict):
            bits = []
            if gguf.get("architecture"):
                bits.append(str(gguf["architecture"]))
            if gguf.get("context_length"):
                bits.append("trained ctx %s" % gguf["context_length"])
            if gguf.get("block_count"):
                bits.append("%s layers" % gguf["block_count"])
            heads = gguf.get("head_count")
            kv_heads = gguf.get("head_count_kv")
            if heads and kv_heads and not isinstance(kv_heads, list):
                bits.append("%s KV heads / %s heads" % (kv_heads, heads))
            if gguf.get("sliding_window"):
                bits.append("sliding window %s" % gguf["sliding_window"])
            if gguf.get("full_attention_interval"):
                bits.append("full attention every %s layers" % gguf["full_attention_interval"])
            if gguf.get("expert_count"):
                bits.append("%s experts" % gguf["expert_count"])
            if bits:
                lines.append("**GGUF** " + " · ".join(bits))

        build_commit = row0.get("build_commit") or "?"
        build_number = row0.get("build_number")
        engine = "llama.cpp build %s" % build_number if build_number is not None else "llama.cpp"
        engine += " (`%s`)" % build_commit
        if row0.get("backends"):
            engine += " · %s" % row0["backends"]
        lines.append("**Engine** " + engine)
        lines.append("**Hardware** " + _hardware_line(env))

        kv = "K %s / V %s" % (row0.get("type_k") or "?", row0.get("type_v") or "?")
        kv += " · flash-attn %s" % _flash(row0.get("flash_attn"))
        ngl = row0.get("n_gpu_layers")
        if ngl is not None:
            kv += " · ngl %s" % ngl
        if row0.get("n_batch") is not None and row0.get("n_ubatch") is not None:
            kv += " · batch %s/%s" % (row0.get("n_batch"), row0.get("n_ubatch"))
        reps = sorted({t.get("reps") for t in model_tests if t.get("reps") is not None})
        if reps:
            kv += " · %s reps" % "/".join(str(r) for r in reps)
        lines.append("**Settings** " + kv)
        lines.append("")

        lines.append("| test | avg t/s | ± stddev | CV | reps |")
        lines.append("|---|---:|---:|---:|---:|")
        for t in model_tests:
            cv = t.get("cv_pct")
            lines.append("| %s | %s | %s | %s | %s |" % (
                _esc(t.get("test")),
                _num(t.get("avg_ts")),
                _num(t.get("stddev_ts")),
                ("%.1f%%" % cv) if cv is not None else "—",
                t.get("reps") if t.get("reps") is not None else "—",
            ))
        lines.append("")

    tool = receipt.get("tool") or {}
    footer = "llama-receipt %s" % (tool.get("version") or "?")
    if receipt.get("schema"):
        footer += " · %s" % receipt["schema"]
    if receipt.get("generated_at"):
        footer += " · generated %s" % receipt["generated_at"]
    if receipt.get("label"):
        footer += " · %s" % _esc(receipt["label"])
    lines.append("<sub>%s</sub>" % footer)
    return "\n".join(lines).rstrip() + "\n"
