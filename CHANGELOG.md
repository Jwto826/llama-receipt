# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `check`: new warning `W_STDDEV_MISMATCH`. When `samples_ns` has two or more
  values and the reported `stddev_ns` is missing, non-finite, negative, or
  disagrees with the two-pass sample standard deviation of `samples_ns` by more
  than 1%, `check` says so with the recomputed value. This catches rows where
  `llama-bench`'s one-pass `stdev()` overflowed or lost precision and printed a
  wildly wrong `stddev_ns` or `NaN`
  ([ggml-org/llama.cpp#22300](https://github.com/ggml-org/llama.cpp/issues/22300)).
- Test fixture from the numbers in ggml-org/llama.cpp#22300 (reported
  `stddev_ns` 3722529745 vs two-pass 148894758) plus edge cases (matching
  spread, single sample, missing `samples_ns`, missing / `NaN` / negative
  `stddev_ns`); 76 unit tests.

## [0.1.0] - 2026-12-23

First public release.

### Added

- `llama-receipt wrap -- llama-bench ... -o json`: runs the command, captures its
  llama-bench JSON (array, single object or JSONL, even with device-info noise
  before it), records the environment (OS, CPU, RAM, NVIDIA GPU + driver via
  `nvidia-smi`, peak VRAM sampled during the run), the SHA-256 of each model
  file, a whitelisted summary of the GGUF header (architecture, trained
  context, layers, heads, sliding window, hybrid-attention metadata), the full
  command line, and writes `receipt.json` + `receipt.md`.
- `llama-receipt from-json`: build a receipt from an existing llama-bench JSON
  file (`--env` captures the current machine; off by default so a converted
  file never claims hardware it was not produced on).
- `llama-receipt check`: lists missing or weak provenance fields with
  `ERROR` / `WARN` / `INFO` levels and exits 1 on errors.
- `llama-receipt compare A B`: matches tests by model + workload and reports
  `identical-setup`, `single-variable` (differences confined to one group:
  engine, hardware, model, kv_cache, offload, parallel, kernels) or
  `not-comparable`; prints a side-by-side delta table; optional markdown.
- `llama-receipt render`: markdown block for a README, an issue or a post.
- Receipt schema `llama-receipt/v1` (documented in the README and in
  `src/llama_receipt/emit.py`).
- 69 unit tests (stdlib `unittest`), GitHub Actions CI on Python 3.9 / 3.11 /
  3.13.

### Notes

- Zero runtime dependencies; Python 3.9+. No network access, no telemetry,
  nothing is uploaded.
- Model hashing reads the whole file (a 4–20 GB GGUF takes seconds); pass
  `--no-hash` to skip it.
- The VRAM peak is a 1-second `nvidia-smi` sample, a hint rather than proof of
  full GPU residency.
