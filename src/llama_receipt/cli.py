"""Command line interface for llama-receipt."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

from . import __version__
from .check import check_receipt, has_errors, summarize
from .compare import compare_receipts, render_compare_markdown
from .emit import BenchParseError, build_receipt, parse_bench_output
from .env import GpuSampler, attach_peaks, capture_environment
from .render import render_markdown


# --------------------------------------------------------------------------- io

def _write_json(path: str, obj: Any) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def _write_text(path: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        obj = json.load(fh)
    if not isinstance(obj, dict):
        raise ValueError("%s does not contain a receipt object" % path)
    return obj


def _default_md_path(json_path: str) -> str:
    stem, _ext = os.path.splitext(json_path)
    return stem + ".md"


def _print_summary(receipt: Dict[str, Any], json_path: str, md_path: Optional[str]) -> None:
    findings = check_receipt(receipt)
    counts = summarize(findings)
    where = json_path + (" + " + md_path if md_path else "")
    sys.stderr.write(
        "llama-receipt: %d test(s), %d model(s) -> %s\n"
        % (len(receipt.get("tests") or []), len(receipt.get("models") or []), where)
    )
    sys.stderr.write(
        "llama-receipt: completeness: %d error(s), %d warning(s), %d info\n"
        % (counts.get("error", 0), counts.get("warn", 0), counts.get("info", 0))
    )
    for finding in findings:
        if finding["level"] == "error":
            sys.stderr.write("  ERROR [%s] %s\n" % (finding["code"], finding["message"]))
    if counts.get("error", 0):
        sys.stderr.write("llama-receipt: run `llama-receipt check %s` for the full list\n" % json_path)


# ------------------------------------------------------------------- subcommands

def cmd_wrap(ns: argparse.Namespace) -> int:
    cmd = list(ns.cmd or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        sys.stderr.write("llama-receipt: wrap needs a command after `--`\n")
        return 2

    environment = capture_environment()
    sampler: Optional[GpuSampler] = None
    if not ns.no_sample and environment.get("gpus"):
        sampler = GpuSampler(interval=ns.sample_interval)
        sampler.start()

    started = time.time()
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
        )
    except FileNotFoundError:
        sys.stderr.write("llama-receipt: command not found: %s\n" % cmd[0])
        return 127
    except OSError as exc:
        sys.stderr.write("llama-receipt: could not run %s: %s\n" % (cmd[0], exc))
        return 126
    duration_s = time.time() - started

    sampler_note = None
    if sampler is not None:
        sampler.stop()
        attach_peaks(environment, sampler.peaks_mib)
        if sampler.samples == 0:
            sampler_note = "nvidia-smi did not return any VRAM samples during the run"
    if proc.returncode != 0:
        sys.stderr.write("llama-receipt: wrapped command exited with code %d\n" % proc.returncode)

    try:
        parsed = parse_bench_output(proc.stdout or "")
    except BenchParseError as exc:
        sys.stderr.write("llama-receipt: %s\n" % exc)
        tail = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()][-8:]
        if tail:
            sys.stderr.write("--- last lines of the command's stdout ---\n")
            sys.stderr.write("\n".join(tail) + "\n")
        return proc.returncode if proc.returncode else 2

    def on_hash(path: str, size: Optional[int]) -> None:
        gib = (size or 0) / (1024.0 ** 3)
        sys.stderr.write("llama-receipt: hashing %s (%.2f GiB)...\n" % (path, gib))

    extra_warnings = [sampler_note] if sampler_note else []
    receipt = build_receipt(
        parsed["rows"],
        source_kind="wrapped",
        command=cmd,
        environment=environment,
        hash_models=not ns.no_hash,
        prelude_lines=parsed["prelude_lines"],
        label=ns.label,
        warnings=extra_warnings,
        on_hash=on_hash if not ns.no_hash else None,
    )
    receipt["source"]["duration_s"] = round(duration_s, 1)
    receipt["source"]["format"] = parsed["format"]

    md_path = None if ns.no_md else (ns.md or _default_md_path(ns.out))
    _write_json(ns.out, receipt)
    if md_path:
        _write_text(md_path, render_markdown(receipt))
    _print_summary(receipt, ns.out, md_path)
    return proc.returncode


def cmd_from_json(ns: argparse.Namespace) -> int:
    try:
        with open(ns.bench, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError as exc:
        sys.stderr.write("llama-receipt: cannot read %s: %s\n" % (ns.bench, exc))
        return 2
    try:
        parsed = parse_bench_output(text)
    except BenchParseError as exc:
        sys.stderr.write("llama-receipt: %s: %s\n" % (ns.bench, exc))
        return 2

    rows = parsed["rows"]
    filenames: List[str] = []
    for row in rows:
        name = str(row.get("model_filename") or "")
        if name not in filenames:
            filenames.append(name)

    model_paths: Dict[str, str] = {}
    if ns.models:
        for fname, path in zip(filenames, ns.models):
            model_paths[fname] = path
        if len(ns.models) > len(filenames):
            sys.stderr.write("llama-receipt: more --model paths than models in the JSON; extras ignored\n")

    warnings: List[str] = []
    environment = None
    if ns.env:
        environment = capture_environment()
        warnings.append(
            "environment captured on the machine running from-json (--env); "
            "only valid if this is where the benchmark ran"
        )
    else:
        warnings.append(
            "environment not recorded (converted from JSON without --env); "
            "OS, CPU, GPU and driver are unknown"
        )

    def on_hash(path: str, size: Optional[int]) -> None:
        gib = (size or 0) / (1024.0 ** 3)
        sys.stderr.write("llama-receipt: hashing %s (%.2f GiB)...\n" % (path, gib))

    receipt = build_receipt(
        rows,
        source_kind="from-json",
        command=None,
        environment=environment,
        model_paths=model_paths or None,
        hash_models=not ns.no_hash,
        prelude_lines=parsed["prelude_lines"],
        label=ns.label,
        warnings=warnings,
        on_hash=on_hash if not ns.no_hash else None,
    )
    receipt["source"]["format"] = parsed["format"]
    receipt["source"]["input"] = os.path.abspath(ns.bench)

    md_path = None if ns.no_md else (ns.md or _default_md_path(ns.out))
    _write_json(ns.out, receipt)
    if md_path:
        _write_text(md_path, render_markdown(receipt))
    _print_summary(receipt, ns.out, md_path)
    return 0


def cmd_check(ns: argparse.Namespace) -> int:
    try:
        receipt = _read_json(ns.receipt)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        sys.stderr.write("llama-receipt: cannot read receipt %s: %s\n" % (ns.receipt, exc))
        return 2
    findings = check_receipt(receipt)
    if ns.json:
        print(json.dumps(findings, indent=2, ensure_ascii=False))
    else:
        for f in findings:
            label = {"error": "ERROR", "warn": "WARN ", "info": "INFO "}.get(f["level"], f["level"])
            print("%s [%s] %s" % (label, f["code"], f["message"]))
        counts = summarize(findings)
        print("")
        print("%s: %d error(s), %d warning(s), %d info" % (
            "FAIL" if counts.get("error") else "PASS",
            counts.get("error", 0), counts.get("warn", 0), counts.get("info", 0)))
    return 1 if has_errors(findings) else 0


def _print_compare_human(name_a: str, name_b: str, result: Dict[str, Any]) -> None:
    print("a: %s" % name_a)
    print("b: %s" % name_b)
    print("")
    print("verdict: %s — %s" % (result["verdict"], result["reason"]))
    print("")
    if result["differences"]:
        print("differences (%d):" % len(result["differences"]))
        for d in result["differences"]:
            print("  [%s] %s: a=%r  b=%r" % (d["group"], d["field"], d["a"], d["b"]))
        print("")
    if result["matched"]:
        print("matched tests (%d):" % len(result["matched"]))
        for m in result["matched"]:
            delta = "" if m["delta_pct"] is None else "  (%+.1f%%)" % m["delta_pct"]
            print("  %-22s a=%s ± %s   b=%s ± %s%s" % (
                m["test"], _n(m["a_avg_ts"]), _n(m["a_stddev_ts"]),
                _n(m["b_avg_ts"]), _n(m["b_stddev_ts"]), delta))
        print("")
    if result["unmatched_a"] or result["unmatched_b"]:
        print("unmatched: %d test(s) only in a, %d only in b" % (
            len(result["unmatched_a"]), len(result["unmatched_b"])))
        for item in result["unmatched_a"]:
            print("  only in a: %s" % item)
        for item in result["unmatched_b"]:
            print("  only in b: %s" % item)
        print("")
    if result["caveats"]:
        print("caveats:")
        for caveat in result["caveats"]:
            print("  - %s" % caveat)


def _n(value: Any) -> str:
    return ("%.2f" % value) if isinstance(value, (int, float)) else "—"


def cmd_compare(ns: argparse.Namespace) -> int:
    try:
        receipt_a = _read_json(ns.a)
        receipt_b = _read_json(ns.b)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        sys.stderr.write("llama-receipt: cannot read receipts: %s\n" % exc)
        return 2
    result = compare_receipts(receipt_a, receipt_b)
    if ns.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        _print_compare_human(ns.a, ns.b, result)
    if ns.md:
        _write_text(ns.md, render_compare_markdown(result))
    if result["verdict"] == "not-comparable":
        return 1
    if ns.strict and result["caveats"]:
        return 1
    return 0


def cmd_render(ns: argparse.Namespace) -> int:
    try:
        receipt = _read_json(ns.receipt)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        sys.stderr.write("llama-receipt: cannot read receipt %s: %s\n" % (ns.receipt, exc))
        return 2
    text = render_markdown(receipt)
    if ns.out:
        _write_text(ns.out, text)
        sys.stderr.write("llama-receipt: wrote %s\n" % ns.out)
    else:
        sys.stdout.write(text)
    return 0


# ------------------------------------------------------------------------ parser

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llama-receipt",
        description="Turn llama-bench output into a checkable benchmark receipt "
                    "(model hash, build, driver, flags, depth, spread) and check "
                    "whether two runs are comparable.",
    )
    parser.add_argument("--version", action="version", version="llama-receipt %s" % __version__)
    sub = parser.add_subparsers(dest="command_name")

    # wrap
    p = sub.add_parser(
        "wrap", help="run llama-bench (or any command that prints its JSON) and capture a receipt",
        usage="llama-receipt wrap [options] -- COMMAND [ARGS...]",
    )
    p.add_argument("-o", "--out", default="receipt.json", help="receipt JSON path (default: receipt.json)")
    p.add_argument("--md", default=None, help="markdown path (default: the JSON path with .md)")
    p.add_argument("--no-md", action="store_true", help="do not write the markdown block")
    p.add_argument("--no-hash", action="store_true", help="skip the sha256 of the model file(s)")
    p.add_argument("--no-sample", action="store_true", help="do not sample nvidia-smi VRAM peaks")
    p.add_argument("--sample-interval", type=float, default=1.0, help="VRAM sampling interval in seconds")
    p.add_argument("--label", default=None, help="free-text label stored in the receipt")
    p.add_argument("cmd", nargs=argparse.REMAINDER, help="command to run (put it after `--`)")
    p.set_defaults(func=cmd_wrap)

    # from-json
    p = sub.add_parser("from-json", help="build a receipt from an existing llama-bench JSON file")
    p.add_argument("bench", help="llama-bench -o json output (file)")
    p.add_argument("-o", "--out", default="receipt.json", help="receipt JSON path (default: receipt.json)")
    p.add_argument("--md", default=None, help="markdown path (default: the JSON path with .md)")
    p.add_argument("--no-md", action="store_true", help="do not write the markdown block")
    p.add_argument("--env", action="store_true",
                   help="capture this machine's environment (only if the benchmark ran here)")
    p.add_argument("--no-hash", action="store_true", help="skip the sha256 of the model file(s)")
    p.add_argument("--model", action="append", dest="models", default=None,
                   help="path to a model file, in order of first appearance (repeatable)")
    p.add_argument("--label", default=None, help="free-text label stored in the receipt")
    p.set_defaults(func=cmd_from_json)

    # check
    p = sub.add_parser("check", help="list missing or weak provenance fields in a receipt")
    p.add_argument("receipt")
    p.add_argument("--json", action="store_true", help="print findings as JSON")
    p.set_defaults(func=cmd_check)

    # compare
    p = sub.add_parser("compare", help="say whether two receipts can be compared, and list differences")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--json", action="store_true", help="print the result as JSON")
    p.add_argument("--md", default=None, help="also write a markdown comparison to this path")
    p.add_argument("--strict", action="store_true", help="exit 1 when there are caveats")
    p.set_defaults(func=cmd_compare)

    # render
    p = sub.add_parser("render", help="render a receipt as a markdown block")
    p.add_argument("receipt")
    p.add_argument("--out", default=None, help="write to this file instead of stdout")
    p.set_defaults(func=cmd_render)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
