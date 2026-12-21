# Memory

## Plan a context

Build the screened executable and install the catalog model before planning. Run from the project root:

```bash
./k3.sh plan qwen2 65536
K3_KV8=fp16 ./k3.sh plan cpm15 65536
K3_WORKERS=screened K3_KV8=fp16 ./k3.sh chat cpm15 65536
```

`plan` reads GGUF metadata without loading the inference weights. It lists installed catalog models when called without a model ID. For `mini` and `ocr`, it includes the catalog projector. A custom GGUF path plans text only. Use the same model, context, KV mode and memory percentage for planning and inference. The plan describes screened execution, not the RSS of the standard build.

- `fits=yes` means the requested window is within the model and CLI limits and fits the current budget estimate. It does not check page placement, operational compatibility, or answer quality. `sized_context` shows the context used for sizing if the request exceeds a model or CLI limit. Inference does not silently shorten the window.
- `weights` and `state` are byte counts. `required_MiB` includes weights in backend format, state, estimated temporary allocations and 64 MiB of SDK workspace, with rounding to 128 MiB. This is the minimum when no pages must be excluded. `max_context` holds the selected KV mode fixed. Check `kv=` and run `plan` again if you change the requested window or mode.
- `K3_MEMORY_PERCENT` accepts 1–100 and defaults to 80. The budget is the smaller of that share of Linux `MemAvailable` and `MemAvailable` minus 2 GiB, with a minimum of zero. The reserve remains in effect at 100%. Screening also checks free pages before each batch. The budget includes rejected candidate pages, but it is not a process RSS cap. `check` can need two model copies; `plan` estimates a single run.

Measured minimum screening allocations in MiB, FP16 → compact. These are not peak RSS or guarantees that the pool can be allocated.

| Model | 32K window | 64K window | 128K window |
|---|---:|---:|---:|
| Qwen3.5 2B | 1920 → 1792 | 2304 → 1920 | 3072 → 2432 |
| MiniCPM5 15B-A2.5B | 10624 → 10240 | 11520 → 10624 | 13312 → 11648 |

## Select a KV mode

| Setting | Effect |
|---|---|
| `K3_KV8=fp16` | Keeps key and value data in FP16. Use this for the original reference arithmetic. |
| `K3_KV8=compact` | Stores old 64-row tiles in scaled INT8 and uses a 384-row FP16 ring for recent or in-flight rows. Saves reserved state. Requires eight A100s and supported G2/G4/G8/G16 geometry with at least two KV heads in every attention layer. G16 supports 64- and 128-wide heads. Context need not be tile-aligned. |
| `K3_KV8=1` | Uses experimental in-place INT8 for eligible single-token decode on aligned G2/G4 shapes. Restores rows for later prefill and does not reduce reserved memory. Do not use it for `cpm15`. |

Both INT8 modes can change logits. Only compact supports [verified drafts](optimization.md#verified-prediction). Compare outputs within the same KV mode. By default, greedy `chat` and `plan` select compact for full-attention MoE with 16 query heads per KV head, 128-wide heads and at least two KV heads in each layer, on all eight A100s at windows of 8192 tokens or more. This selects compact for `cpm15`. The threshold is a tested window, not a measured speed crossover. Other text models, sampled chat and reference checks default to FP16. See the [historical KV comparisons](../benchmarks/results/v0.1/context.md#kv-mode-selection).

With `cache_prompt: true`, the worker saves one token prefix and up to two checkpoints of recurrent state. In compact mode, allow up to `2 × 192 × 4 × head width × KV heads` extra bytes per attention layer for recent FP16 keys and values. The worker reuses the host allocations until exit. It does not copy the INT8 prefix. A [disk snapshot](server.md) can use up to 64 MiB of temporary host memory on restore and up to 128 MiB of disk space during replacement.

## Understand the memory checks

`auto` runs preflight and checks selected decoder allocations. It reserves address space for the full KV cache and checks new rows before use. Resident memory can grow as the conversation grows. `screened` faults in the full KV allocation at startup. It selects 2 MiB blocks with A100 reads, tests the selected pool, and checks workspace and decoder buffers. The external reference and projector buffers are not individually guarded. Neither mode tests every access.

`K3_SCREEN_MIN_GIB` is an optional diagnostic floor for screened mode only. It is an absolute physical address, not a DDR channel or rank. It excludes a block if any of its base pages are below the floor. Only the `dd` subprocess reads page placement with `sudo -n`; run inference as your regular user. The 20 GiB floor in the release tests was measured on that board. Do not copy it as a safe value for other boards. It can prevent allocation. The floor is checked at allocation and does not pin pages. In the output, `below_min_MiB` counts address exclusions and `read_failed_MiB` counts eligible blocks that failed selection. These counts are separate.

**Stop on an admission failure or unstable reads.** A mismatch in the selected pool or a guarded buffer prevents inference. In one rejected series, the selected pool failed a six-reader check after all nine short probes passed. Keep the log and reject the measurement series. Do not disable checks or select fewer workers to continue. A clean reread, a clean probe, and a restart do not establish reliable memory. See [Troubleshooting](troubleshooting.md).
