# Examples

`llama-bench-doc-example.receipt.*` were produced by:

```bash
llama-receipt from-json ../tests/fixtures/llama_bench_doc_example.json \
  -o llama-bench-doc-example.receipt.json \
  --md llama-bench-doc-example.receipt.md
```

The benchmark numbers in that fixture are the example JSON published in
llama.cpp's `tools/llama-bench/README.md` (upstream's run on an RTX 4080,
llama.cpp build 5163 / `8cf427ff`), not a run of this project's author. Because
the conversion had no model file and no environment, `check` reports the two
things that are genuinely missing: the model SHA-256 and the machine details.
That is the point of the tool: it says what a number does not tell you.
