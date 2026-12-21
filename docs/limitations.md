# Limitations

## Platform and model support

- v0.1 is experimental. The release matrix covers one 32 GiB SpacemiT K3 with the pinned SDK and runtime. It does not qualify other boards, software versions, or worker counts. This release does not measure GPU, NPU or CPU model performance.
- A catalog entry is not a release test. The v0.1 matrix covers `smol135`, `qwen2`, `lfm3`, `lfm8`, `cpm15`, `omni`, `d12`, `mini`, and `ocr`. Custom GGUFs must match the supported architecture, tensor types and shapes, and rotary position configuration. Experimental NextN prediction requires one compatible Qwen3.5 MTP block, a shared output head and FP16 or compact KV. Only `qwen2` was tested. It does not run arbitrary projection biases, RoPE scaling, or arbitrary sliding-attention models. `lfm3` uses FP16 KV. Its optional sliding KV ring can change logits after wrap; its full-attention layers still keep the full prefix.
- Chat uses plain ChatML, not a general Jinja renderer. Use one turn per line. It keeps a single sequence without automatic history eviction. Leave room for the template and generated tokens. Reset starts a new conversation; continue does not shorten the existing one.
- Decision requests are text-only JSONL. A choice question can return only one label. The bidirectional encoders have a limit of 16,384 input tokens, and the SDK templates can shorten content to fit their budgets. Vision requires an image, a supported causal M-RoPE model, and a matching projector. It does not accept audio or video.

## Accuracy and test scope

- [FP16 KV reference comparisons](../benchmarks/results/v0.1/accuracy.md) require finite, bit-identical logits. They establish agreement only on the checked inputs, not correct answers. The decision reference for `omni` and `d12` corrects the SDK's missing left convolution padding. The vision logit check uses the same image embeddings for both decoders. The encoder timing and replies use one test image, not an OCR accuracy corpus.
- `replay` checks repeatability and greedy selection, not agreement with an independent engine. Compact KV changes arithmetic. Matching answers in a small test does not make it equivalent to FP16. The document tests used one continuous conversation per mode and model at each length. MiniCPM5 missed two of seven exact-answer checks at the longer input in both modes; correct content did not always match the requested format.
- The real document tests stopped at roughly 64K tokens because prefill took too long. The 128K figures cover memory sizing and decode against a zero-filled KV prefix, not a 128K document, retrieval quality, or first-read speed. A large allocation alone does not show that the model can use the whole window accurately.

## Operational safety

The cause of earlier intermittent read mismatches is unknown. Successful diagnostics and page screening are not hardware qualification. The tests do not cover all memory accesses. Stop and discard results after a memory check failure. Do not rely on these outputs for safety-critical decisions. See [Memory](memory.md), [Troubleshooting](troubleshooting.md) and the [published benchmark results](../benchmarks/README.md).
