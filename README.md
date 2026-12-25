# llama-receipt

[![ci](https://github.com/Jwto826/llama-receipt/actions/workflows/ci.yml/badge.svg)](https://github.com/Jwto826/llama-receipt/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![dependencies: none](https://img.shields.io/badge/dependencies-none-brightgreen.svg)](#install)

**Turn `llama-bench` output into a checkable receipt** — model SHA-256, GGUF
architecture facts, llama.cpp build, GPU + driver, flags, context depth,
repetition spread — and tell whether two benchmark runs are actually
comparable.

Zero dependencies (Python 3.9+, standard library only). No account, no server,
no upload. Two files you can commit: `receipt.json` and `receipt.md`.

---

## Why

Local-LLM numbers are everywhere and rarely comparable. A tok/s figure without
the quant, the context depth, the KV-cache type, the engine build and the exact
model file does not say what was measured:

- the Local AI Arena methodology puts it plainly: *"A source that does not state
  the quantisation and the context length it used is not usable here, because a
  tok/s figure without those is not comparable to anything"* — and notes that
  most of its own corpus comes from `llama-bench`, whose runs are a fixed
  512-token prompt and 128-token generation
  ([methodology](https://localaiarena.com/methodology/));
- a practical benchmarking write-up lists what every result must record: the
  same GGUF verified by checksum, the engine commit hash, the flags, whether
  the model really sat on the GPU, five repetitions with the spread
  ([How to Benchmark Your Own Machine Fairly](https://sameralqaisi.me/local-llms-hardware/hardware-benchmarked/my-benchmark-method-how-to-compare-machines-fairly/));
- a request to give `llama-bench` an `--upload` path to a shared results
  database was closed as stale, with the note that there is "no centralized or
  reliable platform for collecting and comparing `llama.cpp` benchmark results
  across diverse hardware configurations"
  ([ggml-org/llama.cpp#14791](https://github.com/ggml-org/llama.cpp/issues/14791)).

`llama-bench -o json` already records a lot (build, model type, batch, KV
types, depth, samples). What it does not record is the model file's SHA-256,
the GPU driver, the OS, the peak VRAM, or the command line that produced the
result — and its stdout has been known to carry non-JSON device lines before
the JSON ([#15554](https://github.com/ggml-org/llama.cpp/issues/15554)).

`llama-receipt` fills that gap on your own machine: it wraps the run, hashes the
model file, reads a few architecture facts out of the GGUF header, samples
`nvidia-smi` for peak VRAM, normalizes the rows and writes a receipt. Then:

- `check` tells you what is still missing or weak before you publish the number;
- `compare` tells you whether two receipts are comparable, or which settings
  changed (and whether more than one thing changed at once).

It is deliberately not another leaderboard website. It is the file you own.

## Install

```bash
python -m pip install .          # gives you the `llama-receipt` command
```

or run it from a checkout without installing:

```bash
PYTHONPATH=src python -m llama_receipt --help
```

## Quick start

```bash
# 1. Run llama-bench under `wrap` (note -o json; wrap parses the JSON it prints).
llama-receipt wrap --out receipts/qwen3-8b-q4_k_m.json -- \
  llama-bench -m models/Qwen3-8B-Q4_K_M.gguf \
    -p 512 -n 128 -d 0,4096,16384 \
    -ctk q8_0 -ctv q8_0 -fa 1 -r 3 -o json

# 2. See what the receipt still lacks.
llama-receipt check receipts/qwen3-8b-q4_k_m.json

# 3. Compare two runs (here: the only change is the KV-cache type).
llama-receipt compare receipts/qwen3-8b-q4_k_m.json receipts/qwen3-8b-f16kv.json
```

Something already ran, and you have its JSON?

```bash
llama-receipt from-json bench.json --model models/Qwen3-8B-Q4_K_M.gguf
```

`from-json` does **not** claim hardware by default; pass `--env` only when the
JSON was produced on the machine you are running it on.

### What `wrap` prints (example)

With the example JSON that llama.cpp's own `llama-bench/README.md` publishes,
`from-json` renders:

| test | avg t/s | ± stddev | CV | reps |
|---|---:|---:|---:|---:|
| pp512 | 7100.00 | 140.34 | 2.0% | 5 |
| tg128 | 118.88 | 1.04 | 0.9% | 5 |

See [`examples/`](examples/) for the full files. (Those numbers are upstream's
RTX 4080 run, not this author's; the example exists to show the format and
what `check` flags when provenance is missing.)

## Commands

| command | what it does |
|---|---|
| `wrap [options] -- CMD...` | Runs `CMD` (typically `llama-bench ... -o json`), captures its JSON, environment, model SHA-256, GGUF header, peak VRAM and command line. Writes `receipt.json` + `receipt.md`. Exit code is the wrapped command's. Options: `-o/--out`, `--md`, `--no-md`, `--no-hash`, `--no-sample`, `--sample-interval`, `--label`. |
| `from-json BENCH` | Builds a receipt from an existing llama-bench JSON/JSONL file. Options: `-o/--out`, `--md`, `--no-md`, `--model PATH` (repeatable, in order of first appearance), `--env`, `--no-hash`, `--label`. |
| `check RECEIPT` | Lists missing or weak provenance fields (`ERROR` / `WARN` / `INFO`). `--json` for machine-readable output. Exit 1 when there is an error. |
| `compare A B` | Matches tests by model + workload, compares the setup groups, prints differences and a delta table. Verdict: `identical-setup`, `single-variable`, or `not-comparable`. `--json`, `--md PATH`, `--strict`. Exit 1 on `not-comparable` (or on caveats with `--strict`). |
| `render RECEIPT` | Prints the markdown block (or writes it with `--out`). |

## What ends up in a receipt

Schema `llama-receipt/v1` (see `src/llama_receipt/emit.py` for the annotated
shape and [`examples/`](examples/) for a full file):

```json
{
  "schema": "llama-receipt/v1",
  "generated_at": "2026-12-23T00:00:00Z",
  "tool":   {"name": "llama-receipt", "version": "0.1.0"},
  "label":  "qwen3-8b q8_0 kv",
  "source": {"kind": "wrapped", "command": ["llama-bench", "..."], "prelude_lines": 0},
  "environment": {
    "os": "Windows", "os_release": "11", "cpu_model": "...", "cpu_cores": 16,
    "ram_gib": 32.0, "python": "3.12.x",
    "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 5060 Ti",
              "vram_total_mib": 16311.0, "driver_version": "566.36",
              "vram_peak_mib": 15120.0}]
  },
  "models": [{"filename": "models/...gguf", "path": "...", "exists": true,
              "size_bytes": 5061985472, "file_size_bytes": 5061985472,
              "sha256": "…64 hex…", "model_type": "qwen3 8B Q4_K - Medium",
              "n_params": 8150000000, "bits_per_weight": 4.968,
              "gguf": {"architecture": "qwen3", "context_length": 40960,
                       "block_count": 36, "head_count": 32,
                       "head_count_kv": 8, "key_length": 128,
                       "sliding_window": null, "…": "…"}}],
  "tests": [{"test": "pp512 @ d4096", "kind": "pp", "avg_ts": 6872.48,
             "stddev_ts": 138.67, "cv_pct": 2.02, "reps": 3,
             "type_k": "q8_0", "type_v": "q8_0", "flash_attn": 1, "...": "..."}],
  "warnings": ["..."],
  "llama_bench": ["... the original llama-bench rows, verbatim ..."]
}
```

- **Model identity:** SHA-256 of the actual file (not the file name), size,
  parameter count, bits per weight computed from `model_size` and
  `model_n_params`, and a whitelisted summary of the GGUF metadata
  (architecture, trained context length, block count, head counts, sliding
  window, `full_attention_interval`, expert counts, `kv_lora_rank`, vocab
  size). Reads the header only.
- **Environment:** OS, CPU, RAM, Python, and each NVIDIA GPU with driver and
  a peak-VRAM sample taken while the benchmark ran.
- **Rows:** every original llama-bench row is kept verbatim under
  `llama_bench`; `tests` is the normalized view.
- **Warnings:** things the tool noticed (noise before the JSON, model file not
  found, fewer than 3 repetitions, spread above 5% of the mean, flash attention
  left at `auto`, no peak-VRAM sample).

## What `check` looks for

Errors (the receipt is incomplete without them):

- `E_SCHEMA`, `E_ROWS` — not a receipt / no llama-bench rows
- `E_ENV` — no environment (OS, CPU, GPU, driver) recorded
- `E_GPU`, `E_DRIVER` — a GPU backend (`CUDA`, `Vulkan`, `Metal`, `ROCm`, ...)
  but no GPU details / no driver version
- `E_BUILD` — no llama.cpp build commit
- `E_MODEL`, `E_MODEL_SHA` — no model information / no SHA-256 of the model file
- `E_KV` — KV-cache type missing
- `E_WORKLOAD` — `n_prompt` / `n_gen` / `n_depth` missing

Warnings: no command line recorded, no peak-VRAM sample, fewer than 3
repetitions, no per-repetition samples, spread above 5%, CPU/RAM not recorded,
and `W_STDDEV_MISMATCH`: `samples_ns` has two or more values but the reported
`stddev_ns` is missing, non-finite, negative, or disagrees with the two-pass
sample standard deviation of `samples_ns` by more than 1%. `llama-bench`'s
one-pass `stdev()` subtracts two large similar sums, so it can overflow or lose
precision and print a wildly wrong `stddev_ns` or `NaN`
([ggml-org/llama.cpp#22300](https://github.com/ggml-org/llama.cpp/issues/22300));
the raw samples are kept verbatim, so the spread can be recomputed from them.
Info: all tests at depth 0, bits/weight not computable.

## What `compare` does

Tests are matched by model (`filename`, `model_type`, `model_size`) and
workload (`n_prompt`, `n_gen`, `n_depth`). Matched tests are then compared
field by field, grouped:

| group | fields |
|---|---|
| `engine` | `build_commit`, `build_number`, `backends` |
| `hardware` | `gpu_info`; from the environment: `driver_version`, `gpu_names`, `os`, `cpu_model` |
| `model` | `model_type`, `model_size`, `model_n_params`, `sha256` |
| `kv_cache` | `type_k`, `type_v` |
| `offload` | `n_gpu_layers`, `n_cpu_moe`, `split_mode`, `main_gpu`, `no_kv_offload`, `devices`, `tensor_split`, `tensor_buft_overrides` |
| `parallel` | `n_batch`, `n_ubatch`, `n_threads`, `cpu_mask`, `cpu_strict`, `poll` |
| `kernels` | `flash_attn`, `use_mmap`, `use_direct_io`, `repack`, `fit_target`, `fit_min_ctx`, `embeddings`, `no_op_offload`, `no_host` |

Verdicts:

- `identical-setup` — no group differs; the delta table shows run-to-run noise.
- `single-variable` — exactly one group differs; the deltas are attributable to
  that group, and the difference table names the fields.
- `not-comparable` — two or more groups differ at once (confounded), or no test
  matches on both sides.

```
verdict: single-variable — matched tests differ only in: kv_cache

differences (2):
  [kv_cache] type_k: a='f16'  b='q8_0'
  [kv_cache] type_v: a='f16'  b='q8_0'

matched tests (4):
  pp512                  a=7100.00 ± 140.34   b=7500.00 ± 120.00  (+5.6%)
  ...
```

## What this tool does **not** tell you

- **It does not benchmark anything itself.** The numbers are `llama-bench`'s;
  per its README they exclude tokenization and sampling time.
- **It does not prove the model stayed on the GPU.** Peak VRAM is sampled
  once a second from `nvidia-smi` — a hint that should roughly match the
  model + KV cache budget, not a residency check. Other processes on the same
  GPU also show up in that number.
- **It cannot know what else was running.** Close the browser, keep the power
  profile steady, and say so in the label.
- **A receipt cannot make a bad experiment good.** One prompt length or one
  repetition is still one prompt length or one repetition; `check` says so, it
  does not fix it.
- **`compare` does not know your intent.** Two deliberate changes at once are
  still reported as confounded.
- **GGUF facts are read, not validated.** The reader reads GGUF v2/v3 metadata
  (little-endian), stops before the tokenizer arrays, and never loads tensors.
  It is not a file validator and does not estimate VRAM for hybrid /
  sliding-window / MLA models — it records the metadata so someone else can.
- **Only NVIDIA GPUs are sampled** (`nvidia-smi`). Other GPUs leave the GPU
  fields empty and `check` will say so.

## Development

```bash
python -m unittest discover -s tests -v      # 76 tests, stdlib only
```

Layout:

```
src/llama_receipt/
  cli.py      wrap / from-json / check / compare / render
  emit.py     parse llama-bench output, hash models, build receipt.json
  gguf.py     minimal GGUF v2/v3 metadata reader
  env.py      OS / CPU / RAM / nvidia-smi capture and peak-VRAM sampler
  check.py    completeness rules
  compare.py  comparability rules and delta table
  render.py   markdown block
tests/        unittest suite + fixtures (llama.cpp README example JSON, ...)
examples/     a generated receipt (upstream's documented example run)
```

CI runs the suite on Python 3.9, 3.11 and 3.13.

## Related work

- [`enmanuelmag/llm-server-benchmark`](https://github.com/enmanuelmag/llm-server-benchmark)
  — a fuller pip framework (installs llama.cpp, fingerprints, strict compare).
- [`vramladder.com/bench`](https://vramladder.com/bench/) — llama-bench wrapper
  that uploads your run to a public website.
- [`moriyasujapan/llm-depth-bench`](https://github.com/moriyasujapan/llm-depth-bench),
  [`Entrpi/llama-benchy`](https://github.com/Entrpi/llama-benchy) — depth/
  context sweeps against a server endpoint.
- [`zcag/local-llm-bench` pitfalls](https://github.com/zcag/local-llm-bench/blob/main/docs/pitfalls.md)
  — the traps (prefix cache, timeouts) that make local numbers lie.

`llama-receipt` is the zero-dependency, offline, file-based piece: it produces
a receipt you own and can commit next to the numbers.

## License

[MIT](LICENSE)
