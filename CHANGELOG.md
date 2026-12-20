# Changelog

## v0.1.0 - Experimental

- Run dense, hybrid and mixture-of-experts decoders on SpacemiT K3. Use a persistent chat session, image input or JSONL decision requests.
- Estimate memory before loading weights. Select compact KV for eligible long MoE chat sessions. Keep FP16 for reference checks.
- Build without network access after you install the system packages. Download model files separately.
- Compare nine models with llama.cpp SPACEMIT0. See [results and limits](benchmarks/README.md).

An A100 read mismatch remains unexplained. Real-document tests stop at 64K. This release does not guarantee memory stability or accuracy on other inputs.
