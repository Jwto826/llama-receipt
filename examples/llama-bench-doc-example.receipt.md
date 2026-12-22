### llama-bench receipt

**Model** `models/Qwen2.5-7B-Instruct-Q4_K_M.gguf` — qwen2 7B Q4_K - Medium · 4.36 GiB · 7.62 B params · 4.91 bits/weight
**File** sha256 not recorded
**Engine** llama.cpp build 5163 (`8cf427ff`) · CUDA
**Hardware** not recorded
**Settings** K f16 / V f16 · flash-attn auto · ngl -1 · batch 2048/512 · 5 reps

| test | avg t/s | ± stddev | CV | reps |
|---|---:|---:|---:|---:|
| pp512 | 7100.00 | 140.34 | 2.0% | 5 |
| tg128 | 118.88 | 1.04 | 0.9% | 5 |

<sub>llama-receipt 0.1.0 · llama-receipt/v1 · generated 2026-12-22T16:09:49Z</sub>
