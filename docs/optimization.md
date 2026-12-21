# Optimization

Prefill processes a block of input tokens. Decode usually produces one token at a time. These stages have different costs. Use the prefill and decode results separately.

## What the engine changes

- **Weight projection:** The A100 code reuses the SDK's packed weight panels. It uses RVV and IME2 paths for eligible matrix projections. Single-row decode can fuse a projection with attention or SwiGLU. Eligible Q6_K and Q8_0 output heads can return exact greedy candidates instead of writing all logits. Earlier input batches do not need a vocabulary projection at all.
- **Text requests:** Without a grammar, the worker uses greedy selection on the last prompt batch as well as during decode. For non-MoE models with a split output head, it can keep two short prompt graphs in the first attention bucket (2 to 32 tokens each). This reuses scratch and graph structure, not answers or conversation history.
- **Greedy verification:** On supported dense and hybrid models, the engine can test up to three predicted tokens from earlier text in the current turn. It emits only tokens that match greedy selection and commits only the matching prefix. It uses ordinary decode near boundaries where the batch would change the reduction order or exceed the reply limit. MoE, compact KV and sampled chat do not use this path.
- **Draft lookup:** The worker searches the last 8192 tokens of the current request. CLI chat searches the current turn. A match needs three tokens in the last 256 tokens and four farther back. After two distant drafts with no accepted prediction, the rest of the reply uses only the recent window.
- **Strict JSON:** During decode, test the greedy token first. On a split head, compute the full scores only if the grammar rejects this token. Reuse the normalized row without advancing the sequence. Check the best 50 tokens, then up to 1024, then the full vocabulary. Equal scores use the first allowed token in vocabulary order.
- **KV storage:** Compact KV keeps older key and value tiles in INT8 and keeps recent rows in FP16. It reduces state and read traffic. It does not reduce the number of token pairs in full attention. It can change logits. See [Memory](memory.md) for requirements and defaults.

## Measured results

The table shows selected v0.1 medians in tokens/s, SDK `SPACEMIT0` → screened k3-llm. Both engines used the same GGUF and tokens, FP16 KV, and a 512-slot context. Each median uses three runs after warm-up. Decode used 16 forced tokens after a 256-token prefill. It did not time token selection or chat output.

| Model | 256-token prefill | 16-token decode |
|---|---:|---:|
| SmolLM2 135M | 1946 → 2701 | 93.14 → 147.27 |
| Qwen3.5 2B | 232 → 360 | 16.08 → 17.72 |
| LFM2 8B-A1B | 84 → 261 | 21.97 → 23.50 |
| MiniCPM5 15B-A2.5B | 130 → 165 | 13.00 → 14.11 |

A faster kernel does not always reduce total latency. For MiniCPM-OCR, the encoder took 3.590 → 1.984 s. The full new-process run took 8.98 → 9.22 s with screened startup. See the [benchmark results](../benchmarks/README.md) for the full comparison and decode ranges.

## Long input and experimental paths

For the measured MiniCPM5 input of 63,171 tokens, time to first token was 1246.9 s with FP16 and 1254.4 s with compact KV. The next six turns took 50.73 and 13.39 s, respectively. Each mode had one run. Keep the prefix in the same process for follow-up questions. Do not expect compact KV to improve the first read. Full attention reads a growing prefix for each token, so approximately four times as many token pairs are visible when input length doubles.

The prefill profile found that softmax and probability packing used 56% of the time in one synthetic D128 tiled attention case on one A100. Four kernel changes were rejected. The best change tested on the full model lowered a deep-prefix batch from 4.441 to 4.354 s, about 2%, below the 5% acceptance threshold. The release keeps the original kernels. See the [long-context results and profiles](../benchmarks/results/v0.1/context.md).

`K3_Q41_CORRECT=1` adds FP16 offset corrections to eligible Q4_K projections. `K3_Q6_DIRECT=1` keeps eligible Q6_K projections in six bits instead of using the SDK's requantized layout. The latter saves weight memory but can slow prefill. Both can change arithmetic. Use `replay` to check repeatability, not to claim equivalence to the SDK. Use default settings for the FP16 reference comparisons.
