# k3-llm

Run GGUF models locally on the **SpacemiT K3** RISC-V processor. k3-llm builds its own inference graph and uses RVV and IME2 kernels on eight K3 A100 cores. It uses the SpacemiT llama.cpp SDK for model services, tensor operations and the reference implementation.

**Experimental v0.1.0** · [Get started](docs/getting-started.md) · [Models](docs/models.md) · [Benchmarks](benchmarks/README.md) · [Limitations](docs/limitations.md)

## Build and test

Run `make` for help. The Makefile calls `k3.sh` for native builds. Use `make build` on K3. Install `uv` and Python 3.10 or later for Python commands. These commands use the standard library and run offline.

- `make test`: run [portable checks](CONTRIBUTING.md) and HTTP tests. No board or model is necessary.
- `make test-k3`: after the build, install `qwen2`, `mini` and `omni` with `./k3.sh models MODEL`. Run this target on K3 to test chat, clock images, JSON output and System One decisions. It does not open a port.
- [Server mode](docs/server.md): use `./k3.sh server mini` for image questions or `./k3.sh server omni` for decisions. Use the current source build, not the v0.1.0 binaries.

## Performance on K3

### Current source builds

The [clean-build comparison](benchmarks/results/integration/README.md) includes token selection. After a 256-token prompt, Qwen3.5 2B reached 19.16 tokens/s versus 16.08 for llama.cpp SPACEMIT0. MiniCPM-V 1B reached 45.28 versus 32.14 in text mode. These tests use fixed inputs and no NextN.

The version numbers below identify test cycles, not binary releases. Each comparison uses a warm worker and its own control. Do not add the gains.

- [v1.11: deep verification](benchmarks/results/v1.11/README.md). Shared KV tiles reduced the time for four perfect draft checks by 10.37% at a synthetic depth of 65536. The gain on cached requests was below 0.4% at 4K and 3.41–4.38% at 32K.
- [v1.10: adaptive prediction](benchmarks/results/v1.10/README.md). With `K3_NEXTN=1`, the Qwen3.5 2B worker took 2.30 instead of 3.45 seconds for a 64-token Python reply. The Chinese request was slower with prediction. This option is off by default. See [verified prediction](docs/optimization.md#verified-prediction).
- [v1.6: periodic sequences](benchmarks/results/v1.6/README.md). Verified drafts reduced time for a 64-token sequence from 1.51 to 1.06 seconds on MiniCPM-V. They did not speed up ordinary prose.
- [v1.5: short replies](benchmarks/results/v1.5/README.md). After a change in prompt length, a one-token reply took 177 instead of 192 ms on Qwen3.5 2B and 84 instead of 98 ms on MiniCPM-V. The worker can keep one extra small graph. The gain was less than 3% for 24-token replies.
- [v1.4: strict JSON](benchmarks/results/v1.4/README.md). A MiniCPM-V clock image with a JSON schema took 1.66 instead of 1.79 seconds. Text requests with conflicting format instructions improved by 14% on Qwen and 35% on MiniCPM-V.
- [v1.3: repeated text](benchmarks/results/v1.3/README.md). Qwen copied a distant passage in 2.33 instead of 3.55 seconds. The worker verifies draft tokens before it commits them.
- [v1.2: follow-up questions](benchmarks/results/v1.2/README.md). With 384 cached tokens, a Qwen follow-up took 282 instead of 1322 ms. See [cache rules](docs/server.md) and [execution paths](docs/optimization.md).

On the [v1.1 server workload](benchmarks/results/v1.1/README.md), the median request time fell from 2.23 to 1.36 seconds for adjacent image pairs and from 6.30 to 2.14 seconds for a strict JSON scene description. This compares two k3-llm builds, not the SDK. Image order in model answers was unreliable.

### v0.1 baseline against the SDK

The largest gain was in prompt processing. On LFM2 8B MoE, k3-llm read a short prompt 3.10 times as fast as llama.cpp SPACEMIT0. The gain in decode was 7%.

| Model | Prompt: SDK | Prompt: k3-llm | Decode: SDK | Decode: k3-llm |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 135M | 1945.55 | 2700.86 | 93.14 | 147.27 |
| Qwen3.5 2B | 232.02 | 360.34 | 16.08 | 17.72 |
| LFM3 1.7B | 389.06 | 523.41 | 18.20 | 20.46 |
| LFM2 8B MoE | 84.19 | 261.37 | 21.97 | 23.50 |
| MiniCPM5 15B MoE | 129.64 | 165.10 | 13.00 | 14.11 |

All rates are tokens per second. Each value is the median of three runs after warm-up. The test used a 32 GiB board, SDK 0.2.7, FP16 KV, a 512-token window, 256 prompt tokens and 16 fixed decode tokens. It excludes model load and token selection. See the [raw runs](benchmarks/results/v0.1/text.csv) and [method](benchmarks/methodology.md).

Do not use short-prompt rates to estimate long-document latency. The first read of 63,171 tokens took **about 21 minutes** on MiniCPM5. For repeated questions, keep the chat process open. See the [32K and 64K results](benchmarks/results/v0.1/context.md).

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
