# Command-line reference

Run `./k3.sh help` for the full command list. The examples below use the repository root. A model argument is a [catalog ID](models.md) or a compatible GGUF path. Quote paths that contain spaces. Context and reply limits are in tokens. Unless a command specifies otherwise, the defaults are `4096` for context and `2048` for the maximum reply.

## HTTP server

Run `./k3.sh server MODEL` with a catalog ID. Use [server mode](server.md) for chat, image input and the separate System One decision API. The server requires uv and a local Python interpreter.

## Chat

```text
./k3.sh {chat|chat-sample} MODEL [context] [max_reply]
```

Enter one user turn per line. Blank lines do not send a turn. The process keeps the history. Enter `/continue` to resume a reply that reached the reply limit. Enter `/reset` to clear the history. If the context is full, reset the conversation or start a new process with a larger context. Use end-of-file to exit. Put a long document on one input line if it must be one turn.

`chat` uses greedy decoding. `chat-sample` uses temperature `0.1`, top-k `50` and repetition penalty `1.1` over the last `64` committed tokens. The sampling seed is `42`. `/reset` restarts it. The CLI uses ChatML, not a general Jinja template renderer.

## Decision

```bash
./k3.sh decide omni 1024 < benchmarks/inputs/inputs.jsonl
./k3.sh check-decision omni 1024 < benchmarks/inputs/inputs.jsonl
```

Send one System One JSON request per line. Each request contains only `state` and `questions`. The state can be text or JSON. Media is not supported. `questions` maps question IDs to question objects:

```json
{"state":"Please refund my order.","questions":{"refund":{"type":"noul","instructions":"Is a refund requested?"}}}
```

Use `noul` for a binary decision. For `choice`, set `criteria` to an object that maps labels to descriptions. Multiple selection is not supported. For `score`, set `criteria` to an array of 2 to 10 ordered levels. Output is JSON keyed by question ID. The CLI returns decisions without generating a chat reply. For decision encoders, the rendered prompt must fit the requested context and the 16,384-token encoder limit. SDK templates can shorten input to fit their own budgets. `check-decision` compares logits with the SDK reference.

## Vision and OCR

```bash
./k3.sh vision mini benchmarks/inputs/clk1902.png 'Read the clock. Reply only with the displayed time in HH:MM format.' 2048 32
./k3.sh vision ocr benchmarks/inputs/clk1902.png 'Text Recognition:' 2048 32
./k3.sh vision MODEL.gguf PROJECTOR.gguf IMAGE QUESTION
```

The catalog IDs `mini` and `ocr` select the matching projector. When you supply a GGUF path, also supply the projector path. Use a crop of the relevant area for OCR. `check-vision` accepts the same arguments and checks image and decode logits against the SDK reference. It does not generate an answer.

## Memory and KV cache

```bash
./k3.sh build-screened
./k3.sh plan all 8192
./k3.sh plan cpm15 65536
```

`plan` reads metadata, not weights. `all` includes installed catalog models. For a catalog vision model, the estimate includes the projector. A bare GGUF path is planned as text only. `fits` refers to the requested context. `sized_context` accounts for native or CLI limits. `max_context` is an estimate for the reported KV mode, not a guarantee of physical placement or answer quality. `plan` does not change the context of a later command.

| Setting | Effect |
|---|---|
| `K3_WORKERS=auto` | Default for `chat`, `chat-sample`, `decide` and `vision`. Tests A100 reads and checks selected buffers. Requires userspace Zicbom with 64-byte blocks. |
| `K3_WORKERS=screened` | Requires `build-screened`. Tests physical memory blocks and allocates the full KV cache at startup. This is an explicit mode, not a fallback for a failed probe. Do not use for `compare`, `reference` or `reference-greedy`. |
| `K3_WORKERS=1` through `8` | Selects a fixed A100 worker count without the automatic preflight probe. Checks and measurements generally default to `8`. |
| `K3_WORKERS=x100` | Diagnostic mode. Requires `build-x100`. Some features, including decision encoders, require A100. |
| `K3_NEXTN=1` | Enable experimental verified NextN drafts for compatible Qwen3.5 text models. Use eight A100 workers and FP16 or compact KV. Try `K3_KV8=compact K3_NEXTN=1 ./k3.sh chat qwen2 4096`. Off by default. |
| `K3_MEMORY_PERCENT=1..100` | Limits the screened memory budget to a share of Linux `MemAvailable`. Default `80`; at least 2 GiB remains reserved for Linux. This is not an RSS limit. |
| `K3_SCREEN_MIN_GIB` | Optional screened physical address floor. Use only with measurements on your board. It requires `sudo -n` for the physical page lookup. It does not pin pages and can prevent allocation. |

Stop on a memory error. These checks do not cover every allocation or memory access. In particular they do not guard every SDK reference or projector buffer.

`chat` and `plan` select compact INT8 KV automatically for eligible full-attention MoE models with 16 query heads per KV head, head width 128 and at least two KV heads per layer, with eight A100 workers and a context of at least 8192 tokens. `cpm15` is the tested model. Other chat models, `chat-sample` and reference checks default to FP16. Check `kv=` in the plan and startup output. Set `K3_KV8=fp16` to force FP16, or `K3_KV8=compact` to request compact KV on a supported graph. Compact KV saves state memory but can change logits. It supports verified drafts on eligible dense, hybrid and G16 MoE models, including `cpm15`. The experimental setting `K3_KV8=1` disables drafts and reduces decode read traffic on supported graphs but does not reduce reserved RAM. Do not use it for `cpm15`.

## Checks and measurements

- `check MODEL [context]` compares logits and token selection with the SDK. Use it for a new text GGUF. The screened check budgets for two copies of the model. For large models such as `cpm15`, use `replay` for a single-process stability check and run the reference separately.
- `replay MODEL [context]` checks repeatability, greedy choices and all scores recovered after single-token decode. It does not check agreement with the SDK.
- `compare MODEL [context]` runs `reference`, `bench` and `check`. Its context defaults to `512`.
- `bench` and `reference` time fixed tokens. `bench-greedy` and `reference-greedy` include greedy token selection. Use context `512` or larger for measurements.

See the [accuracy results](../benchmarks/results/v0.1/accuracy.md) and [context results](../benchmarks/results/v0.1/context.md) for tested cases and limits.
