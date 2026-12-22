"""Completeness checks for a receipt: what is missing for the number to mean something.

Levels:
  error - a field the community's benchmark-method write-ups treat as required
          is absent; without it the number cannot be compared to anything.
  warn  - present but weak (few repetitions, large spread, no peak VRAM sample).
  info  - worth knowing, not a defect.
"""

from __future__ import annotations

from typing import Any, Dict, List

_GPU_BACKENDS = ("CUDA", "VULKAN", "METAL", "ROCM", "HIP", "SYCL", "OPENCL", "MUSA")


def _finding(level: str, code: str, message: str) -> Dict[str, str]:
    return {"level": level, "code": code, "message": message}


def _rows(receipt: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = receipt.get("llama_bench")
    return rows if isinstance(rows, list) else []


def check_receipt(receipt: Dict[str, Any]) -> List[Dict[str, str]]:
    findings: List[Dict[str, str]] = []
    if not isinstance(receipt, dict):
        return [_finding("error", "E_RECEIPT", "receipt is not a JSON object")]

    schema = receipt.get("schema")
    if not isinstance(schema, str) or not schema.startswith("llama-receipt/"):
        findings.append(_finding("error", "E_SCHEMA", "missing or unknown schema marker (expected llama-receipt/v1)"))

    rows = _rows(receipt)
    if not rows:
        findings.append(_finding("error", "E_ROWS", "no llama-bench rows in the receipt"))
        return findings

    source = receipt.get("source") or {}
    if not source.get("command"):
        findings.append(_finding(
            "warn", "W_NO_COMMAND",
            "exact command line not recorded; flags not present as fields cannot be reconstructed"))

    # --- engine -------------------------------------------------------------
    if any(not row.get("build_commit") for row in rows):
        findings.append(_finding(
            "error", "E_BUILD",
            "llama.cpp build commit is missing (llama-bench records build_commit); "
            "a number without a build is not comparable to a later one"))
    elif any(row.get("build_number") is None for row in rows):
        findings.append(_finding("warn", "W_BUILD_NUMBER", "build_number missing"))

    backends = sorted({str(row.get("backends") or "?") for row in rows})
    gpu_backend = any(any(tok in b.upper() for tok in _GPU_BACKENDS) for b in backends)

    # --- environment / hardware --------------------------------------------
    env = receipt.get("environment")
    if not isinstance(env, dict):
        findings.append(_finding(
            "error", "E_ENV",
            "environment not recorded (OS, CPU, GPU, driver); convert with `--env` or capture with `wrap`"))
    else:
        gpus = env.get("gpus") or []
        if gpu_backend:
            if not gpus:
                findings.append(_finding(
                    "error", "E_GPU",
                    "GPU backend %s but no GPU details were captured (nvidia-smi not available?)" % backends))
            elif not any(g.get("driver_version") for g in gpus):
                findings.append(_finding("error", "E_DRIVER", "GPU driver version missing"))
            elif not any(g.get("vram_peak_mib") is not None for g in gpus):
                findings.append(_finding(
                    "warn", "W_NO_PEAK",
                    "peak VRAM was not sampled; full GPU residency is not verified"))
        elif not env.get("cpu_model"):
            findings.append(_finding("warn", "W_CPU", "CPU model not recorded"))
        if not env.get("ram_gib"):
            findings.append(_finding("warn", "W_RAM", "system RAM not recorded"))

    # --- model identity -----------------------------------------------------
    models = receipt.get("models") or []
    if not models:
        findings.append(_finding("error", "E_MODEL", "no model information in the receipt"))
    for model in models:
        name = model.get("filename") or model.get("model_type") or "?"
        if not model.get("sha256"):
            findings.append(_finding(
                "error", "E_MODEL_SHA",
                "model %s: sha256 not recorded; two '%s' files from different publishers are not "
                "the same file" % (name, model.get("model_type") or name)))
        if model.get("bits_per_weight") is None:
            findings.append(_finding(
                "info", "I_BPW",
                "model %s: bits per weight not computed (model_size or model_n_params missing)" % name))

    # --- test definitions ---------------------------------------------------
    for row in rows:
        label = row.get("n_prompt", "?"), row.get("n_gen", "?"), row.get("n_depth", "?")
        if any(v is None for v in label):
            findings.append(_finding(
                "error", "E_WORKLOAD",
                "a row has no n_prompt/n_gen/n_depth; the workload being measured is unknown"))
            break
        if not row.get("type_k") or not row.get("type_v"):
            findings.append(_finding(
                "error", "E_KV", "KV cache type (type_k/type_v) missing; context cost depends on it"))
            break

    # --- statistical strength ----------------------------------------------
    tests = receipt.get("tests") or []
    no_samples = 0
    few_reps = 0
    high_spread = 0
    for t in tests:
        reps = t.get("reps")
        if reps is None:
            no_samples += 1
        elif reps < 3:
            few_reps += 1
        cv = t.get("cv_pct")
        if cv is not None and cv > 5.0:
            high_spread += 1
    if no_samples:
        findings.append(_finding("warn", "W_NO_SAMPLES", "%d test(s) have no per-repetition samples" % no_samples))
    if few_reps:
        findings.append(_finding("warn", "W_FEW_REPS", "%d test(s) have fewer than 3 repetitions" % few_reps))
    if high_spread:
        findings.append(_finding("warn", "W_SPREAD", "%d test(s) have a spread above 5%% of the mean" % high_spread))

    # --- coverage -----------------------------------------------------------
    if tests and all((t.get("n_depth") or 0) == 0 for t in tests):
        findings.append(_finding(
            "info", "I_DEPTH0",
            "all tests are at depth 0; the numbers do not show behaviour once the KV cache is loaded"))

    return findings


def has_errors(findings: List[Dict[str, str]]) -> bool:
    return any(f["level"] == "error" for f in findings)


def summarize(findings: List[Dict[str, str]]) -> Dict[str, int]:
    counts = {"error": 0, "warn": 0, "info": 0}
    for f in findings:
        counts[f["level"]] = counts.get(f["level"], 0) + 1
    return counts
