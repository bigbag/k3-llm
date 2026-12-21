# k3-llm

Run GGUF models locally on the **SpacemiT K3** RISC-V processor. k3-llm builds its own inference graph and uses RVV and IME2 kernels on eight K3 A100 cores. It uses the SpacemiT llama.cpp SDK for model services, tensor operations and the reference implementation.

**Experimental v0.1.0** · [Get started](docs/getting-started.md) · [Models](docs/models.md) · [Benchmarks](benchmarks/README.md) · [Limitations](docs/limitations.md)

## Build and test

Run `make` for help. The Makefile calls `k3.sh` for native builds. Use `make build` on K3. Install `uv` and Python 3.10 or later for Python commands. These commands use the standard library and run offline.

- `make test`: run [portable checks](CONTRIBUTING.md) and HTTP tests. No board or model is necessary.
- `make test-k3`: after the build, install `qwen2`, `mini` and `omni` with `./k3.sh models MODEL`. Run this target on K3 to test chat, clock images, JSON output and System One decisions. It does not open a port.
- [Server mode](docs/server.md): use `./k3.sh server mini` for image questions or `./k3.sh server omni` for decisions. Use the current source build, not the v0.1.0 binaries.

## Performance on K3

### k3-llm vs. llama.cpp SPACEMIT0

This table compares the latest tested k3-llm build with llama.cpp SPACEMIT0 from the pinned SDK. Both engines compute full logits for the same input tokens. Higher rates are better.

| Model | Prompt: SDK | Prompt: k3-llm | Decode: SDK | Decode: k3-llm |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 135M | 1944.82 | 2746.13 | 93.52 | 142.91 |
| Qwen3.5 2B | 231.55 | 363.01 | 16.12 | 17.71 |
| LFM3 1.7B | 386.17 | 528.90 | 18.23 | 20.50 |
| LFM2 8B MoE | 84.20 | 263.36 | 22.01 | 23.48 |
| MiniCPM5 15B MoE | 127.69 | 166.63 | 12.89 | 14.12 |

**Latest measurements:** [v1.37](benchmarks/results/v1.37/README.md#sdk-throughput) · [Raw runs](benchmarks/results/v1.37/data/) · [Earlier results](benchmarks/README.md)

Rates are tokens per second, median of three runs after warm-up. Both engines used the same weights, 32 GiB K3, SDK 0.2.7, FP16 KV, 512 slots, 256 prompt tokens and 16 fixed decode tokens. The test excludes model load, token selection, NextN and prompt reuse. The [greedy comparison](benchmarks/results/integration/README.md) includes token selection and can skip work on the output vocabulary. Do not compare rates across these tests.

Do not use short-prompt rates to estimate long-document latency. The first read of 63,171 tokens took **about 21 minutes** on MiniCPM5. For repeated questions, keep the chat process open. See the [32K and 64K results](benchmarks/results/v0.1/context.md).

### Optimization history

The version numbers below identify test cycles, not binary releases. Except for restart tests, each comparison uses a warm worker and its own control. Do not add the gains.

- [v1.31–v1.37: compact restarts](benchmarks/results/v1.37/README.md). A Qwen worker reused 2048 tokens after restart. The request took 6.00 instead of 9.61 seconds. The first save took 11.51 seconds. [Disk snapshots](docs/server.md) are optional.
- [v1.24–v1.30: prompt reuse and MoE](benchmarks/results/v1.30/README.md). Returning to a shorter Qwen prompt saved about 74%. An optional [FP16 disk snapshot](docs/server.md) cut a separate 2026-token request from 7.64 to 4.34 seconds after restart. The first save cost extra time. MiniCPM5 with compact KV saved about 18% on repeated records.
- [v1.17–v1.23: compact verification and repeated records](benchmarks/results/v1.23/README.md). With `K3_KV8=compact K3_NEXTN=1`, Qwen took 18–38% less time on three requests than v1.16 with compact KV alone. Without NextN, longer matches saved 9–10% on repeated fields in FP16. Ordinary prose did not benefit from longer matches.
- [v1.12–v1.16: compact prompt reuse and NextN](benchmarks/results/v1.16/README.md). With compact KV and `cache_prompt: true`, a Qwen3.5 2B follow-up reused 3968 tokens. It took 345 ms instead of 10.91 s. The first read still took about 11 s. Separately, skipping some NextN predictions saved 5.26% on one Chinese prompt but added 1.84% on one Japanese prompt.
- [v1.11: deep verification](benchmarks/results/v1.11/README.md). Shared KV tiles reduced the time for four perfect draft checks by 10.37% at a synthetic depth of 65536. The gain on cached requests was below 0.4% at 4K and 3.41–4.38% at 32K.
- [v1.10: adaptive prediction](benchmarks/results/v1.10/README.md). With `K3_NEXTN=1`, the Qwen3.5 2B worker took 2.30 instead of 3.45 seconds for a 64-token Python reply. The Chinese request was slower with prediction. This option is off by default. See [verified prediction](docs/optimization.md#verified-prediction).
- [v1.6: periodic sequences](benchmarks/results/v1.6/README.md). Verified drafts reduced time for a 64-token sequence from 1.51 to 1.06 seconds on MiniCPM-V. They did not speed up ordinary prose.
- [v1.5: short replies](benchmarks/results/v1.5/README.md). After a change in prompt length, a one-token reply took 177 instead of 192 ms on Qwen3.5 2B and 84 instead of 98 ms on MiniCPM-V. The worker can keep one extra small graph. The gain was less than 3% for 24-token replies.
- [v1.4: strict JSON](benchmarks/results/v1.4/README.md). A MiniCPM-V clock image with a JSON schema took 1.66 instead of 1.79 seconds. Text requests with conflicting format instructions improved by 14% on Qwen and 35% on MiniCPM-V.
- [v1.3: repeated text](benchmarks/results/v1.3/README.md). Qwen copied a distant passage in 2.33 instead of 3.55 seconds. The worker verifies draft tokens before it commits them.
- [v1.2: follow-up questions](benchmarks/results/v1.2/README.md). With 384 cached tokens, a Qwen follow-up took 282 instead of 1322 ms. See [cache rules](docs/server.md) and [execution paths](docs/optimization.md).

On the [v1.1 server workload](benchmarks/results/v1.1/README.md), the median request time fell from 2.23 to 1.36 seconds for adjacent image pairs and from 6.30 to 2.14 seconds for a strict JSON scene description. This compares two k3-llm builds, not the SDK. Image order in model answers was unreliable.

## Quick start

Use Bianbu on K3 with GCC 15, IME2 support and `spacemit-onnxruntime`. Install the [system dependencies](docs/getting-started.md) first. The build uses local archives. The model download needs network access. Check the model license before you download weights.

```bash
git clone https://github.com/bigbag/k3-llm.git
cd k3-llm
./k3.sh build
./k3.sh models qwen2
./k3.sh chat qwen2 4096 256
```

Enter one question per line. Use `/continue` after a reply limit, `/reset` for a new conversation and Ctrl-D to exit. For a smaller first download, use `smol135` instead of `qwen2` in both commands.

To try verified prediction, exit chat and run `K3_NEXTN=1 ./k3.sh chat qwen2 4096 256`. Look for `NextN: verified drafts` at startup. The main model checks each prediction. On the tested Python request, this reduced latency by 34%. On the Chinese request, it increased latency by 2%. Compare [your workload](benchmarks/results/integration/README.md#qwen35-2b-worker-latency) before you enable it by default.

> **Memory checks:** An earlier run detected an A100 read mismatch after nine short probes passed. The cause is unknown. Stop if a check fails. Do not disable checks or accept results from that run. See the [failure record](benchmarks/results/v0.1/context.md) and [diagnostic procedure](docs/troubleshooting.md).

## Choose a workload

| Task | Tested examples | Run after model setup |
| --- | --- | --- |
| Chat | SmolLM2, Qwen3.5, LFM3, LFM2 MoE, MiniCPM5 | [Two turns](examples/chat.sh) |
| Read and correct a fact | Qwen3.5 | [Maintenance log](examples/long-context.sh) |
| Select a label | LiquidAI Omni and d1 | [JSONL classification](examples/decision.sh) |
| Read an image | MiniCPM-V, MiniCPM-OCR | [Clock image](examples/vision.sh) |

The [catalog](docs/models.md) lists exact IDs and model files. Support depends on architecture, tensor layout and quantization. A GGUF extension alone does not establish compatibility.

## Documentation

- [CLI and environment](docs/cli.md) · [Memory planning and KV formats](docs/memory.md)
- [Hardware](docs/hardware.md) · [Execution graph](docs/architecture.md) · [Kernel optimizations](docs/optimization.md)
- [Accuracy checks](benchmarks/results/v0.1/accuracy.md) · [Test plan and results](PLAN.md) · [Release history](CHANGELOG.md)
- [Contribute and test](CONTRIBUTING.md) · [Report a security issue](SECURITY.md)

## License

Original code, documentation and benchmarks use the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). This is not the standard MIT license. Section 2 excludes Anthropic and related parties. Redistributors must keep the exclusion. See the [license source](https://github.com/the-shop/mitnc/blob/c60939f0d38bcd3368c16680de33d2cf96adb87a/LICENSE).

[Bundled dependencies](vendor/README.md) retain their own licenses. See [third-party notices](THIRD_PARTY.md) for SpacemiT, llama.cpp, GGML and other components. The repository does not include model weights.
