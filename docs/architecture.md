# Architecture

k3-llm is a command-line inference engine for the SpacemiT K3. It uses the pinned SpacemiT llama.cpp SDK for GGUF metadata, tokenization, GGML and the `SPACEMIT0` backend. It builds its own inference graphs. The SDK reference builds a separate graph; it does not run the k3-llm decoder.

## Text execution

1. [`k3.sh`](../k3.sh) resolves a catalog model or passes a GGUF path to the executable. It sets the backend and worker configuration. [`src/main.cpp`](../src/main.cpp) selects the command and formats its input.
2. The [decoder](../src/engine/decoder.cpp) checks model metadata and tensor shapes. It maps the GGUF file and uploads the inference weights in the backend layout. It keeps the mapping for embedding lookups and releases consumed file pages. The engine checks that the decoder graph can run on one backend. It does not silently split an unsupported graph across backends.
3. Prefill processes up to 128 input tokens per batch. Intermediate batches update sequence state without projecting the vocabulary. Decode normally processes one token at a time. The engine reuses graph and scratch allocations while their shapes remain compatible. With compact KV, the full state-only prefill batch has its own reusable graph.
4. Sequence state belongs to one conversation, not to one graph. It includes key and value (KV) data for attention layers and history for ShortConv or Gated DeltaNet layers when present. Chat appends each turn to the existing prefix. `/continue` resumes a reply without a new prompt. `/reset` clears the logical sequence and recurrent history. It does not reload the model.

The [A100 kernels](../src/kernels/) provide weight projection, attention and vision operations for supported tensor layouts. Greedy chat can reduce the vocabulary projection to exact candidates and verify a short token draft on eligible models. See [Optimization](optimization.md). Sampled chat uses full logits instead.

## Decision and vision execution

- **Decision:** `decide` reads one text or JSON request per line and returns answers by question ID, without text generation. It uses the SDK's System One templates and label rules. The bidirectional decision models use a separate encoder. Some models pack several questions into one pass and project only their requested labels. Other supported decision models use the causal decoder.
- **Vision:** `vision` uses the matching MTMD projector to encode an image. The engine appends the image embeddings and question to a causal decoder with multi-axis rotary positions (M-RoPE). The image occupies context slots. The image position coordinates and the number of occupied slots are not the same. The vision check compares decoder results with shared embeddings; it is not an independent pixel-to-embedding check.

The standard build uses the regular SDK allocator. The screened build uses the pinned SDK's private allocator and workspace interfaces for diagnostic memory screening. See [Memory](memory.md) for coverage and limits. The [X100 backend](../src/x100/) is a separate, explicit diagnostic path.
