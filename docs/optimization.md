# Optimization

Prefill processes a block of input tokens. Decode usually produces one token at a time. These stages have different costs. Use the prefill and decode results separately.

## What the engine changes

- **Weight projection:** The A100 code reuses the SDK's packed weight panels. It uses RVV and IME2 paths for eligible matrix projections. Single-row decode can fuse a projection with attention or SwiGLU. Eligible Q6_K and Q8_0 output heads can return exact greedy candidates instead of writing all logits. Earlier input batches do not need a vocabulary projection at all.
- **Text requests:** Without a grammar, the worker uses greedy selection on the last prompt batch as well as during decode. For non-MoE models with a split output head, it can keep two short prompt graphs in the first attention bucket (2 to 32 tokens each). This reuses scratch and graph structure, not answers or conversation history.
- **Greedy verification:** The engine can test up to three predicted tokens from earlier text on supported dense and hybrid models and on compatible G16 MoE models with compact KV. It commits only the prefix that matches greedy selection. It uses ordinary decode near boundaries where the batch would change the reduction order, compress another KV tile or exceed the reply limit. In-place mixed KV and sampled chat do not use this path.
- **MoE:** For `cpm15` with compact KV, the verifier shares attention and dense projections across four rows. It routes each row separately because batched expert projections changed logits after rejection. This helps repeated records, not general prose. LFM2 MoE stays on single steps.
- **Draft lookup:** The worker searches the last 8192 tokens of the current request. CLI chat searches the current turn. A match needs three tokens in the last 256 tokens and four farther back. Prefer the longest match up to 32 tokens. Use the most recent match for ties. After two distant drafts with no accepted prediction, the rest of the reply uses only the recent window.
- **Periodic drafts:** If lookup fails, greedy chat can predict a short pattern from three consecutive periods of up to 16 tokens each. Each position must stay constant or change by one token ID in the same direction. At least one position must change. Token IDs need not have a semantic order. The decoder verifies each prediction. This helps some regular sequences, not general prose.
- **Strict JSON:** During decode, test the greedy token first. On a split head, compute the full scores only if the grammar rejects this token. Reuse the normalized row without advancing the sequence. Check the best 50 tokens, then up to 1024, then the full vocabulary. Equal scores use the first allowed token in vocabulary order.
- **KV storage:** Compact KV keeps older key and value tiles in INT8 and keeps recent rows in FP16. It reduces state and read traffic. It does not reduce the number of token pairs in full attention. It can change logits. See [Memory](memory.md) for requirements and defaults.

For four-row attention with 256 values per head and four query heads per KV head, the split kernel can stage one 64-token KV tile in each A100's local memory. Both query pairs reuse the tile. The kernel keeps separate softmax sums and accumulators for each pair. This reduces reads during [deep verification](../benchmarks/results/v1.11/README.md), not single-token decode.

With [prompt caching](server.md), compact KV can reuse the encoded prefix across requests. The worker restores the recent FP16 rows even if the previous answer overwrote them. Compare a cached request with a cold request in the same KV mode. Compact KV can change logits relative to FP16.

## Verified prediction

Set `K3_NEXTN=1` before you start greedy chat or a text worker. Check for `NextN: verified drafts` at startup. The tested `qwen2` file needs about 47 MB of extra weights and 512 KiB of prediction KV. Allow additional graph scratch. Use the same setting for the memory planner.

After four output tokens, the worker can use NextN when lookup and periodic prediction fail. It starts with the normalized output of the main decoder. It feeds the guessed token and the normalized NextN output back into the predictor. The first prediction searches the first 16384 token IDs. Later predictions search the first 8192. The worker skips the third prediction when the two highest reader scores for the second prediction differ by less than 2. This is a heuristic, not a probability.

The worker skips NextN if at least three of the last four token IDs fall outside the first prediction window. This can reduce wasted work on some languages. It can also skip good predictions. See the [coverage tests](../benchmarks/results/v1.16/README.md).

The main decoder verifies the draft against the full vocabulary and accepts only the matching prefix. After three consecutive NextN drafts with no accepted prediction, the worker stops using NextN for the rest of the reply. Lookup and periodic prediction stay available. See the [adaptive draft measurements](../benchmarks/results/v1.10/README.md).

NextN uses a separate 256-row KV window. Two rows are temporary. It does not process the full prompt. A miss costs extra work. Leave this option off for untested workloads. See the [single prediction](../benchmarks/results/v1.8/README.md) and [three predictions](../benchmarks/results/v1.9/README.md) measurements.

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
