# Changelog

## Unreleased

- Restore [compact KV snapshots](docs/server.md) after a text worker restart. Use the same KV mode when you save and restore. Disk storage stays off by default.

- Keep two nested text checkpoints. Add optional [FP16 disk snapshots](docs/server.md) for text workers. Enable verified drafts for compatible G16 MoE models with compact KV. See the [K3 measurements](benchmarks/results/v1.30/README.md).

- Verify greedy drafts with compact KV on supported dense and hybrid models. Prefer longer matches for repeated text. See the [K3 results](benchmarks/results/v1.23/README.md).

- Reuse compact KV for text requests with `cache_prompt: true`. Skip NextN when most recent tokens fall outside its first prediction window. See the [measurements and limits](benchmarks/results/v1.16/README.md).

- Use verified drafts for regular token sequences in greedy text generation. The decoder commits only the tokens that match its own greedy choices.
- Enable experimental NextN prediction for compatible Qwen3.5 models with `K3_NEXTN=1`. It is off by default. See [requirements and costs](docs/optimization.md#verified-prediction).
- Share key and value tiles between query pairs during four-row verification on K3. This does not accelerate single-token attention.
- Compare six decoders with llama.cpp SPACEMIT0 and measure cached requests with 32000 reused tokens. See the [integration results](benchmarks/results/integration/README.md). The v1.x labels identify benchmark cycles, not releases.

## v0.1.0 - Experimental

- Run dense, hybrid and mixture-of-experts decoders on SpacemiT K3. Use a persistent chat session, image input or JSONL decision requests.
- Estimate memory before loading weights. Select compact KV for eligible long MoE chat sessions. Keep FP16 for reference checks.
- Build without network access after you install the system packages. Download model files separately.
- Compare nine models with llama.cpp SPACEMIT0. See [results and limits](benchmarks/README.md).

An A100 read mismatch remains unexplained. Real-document tests stop at 64K. This release does not guarantee memory stability or accuracy on other inputs.
