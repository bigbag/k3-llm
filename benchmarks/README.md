# k3-llm benchmarks — K3 with 32 GiB

See the [latest five-model comparison](../README.md#k3-llm-vs-llamacpp-spacemit0) for k3-llm and llama.cpp SPACEMIT0.

See [v1.31–v1.37](results/v1.37/README.md) for compact worker restarts, deep prefill, weight layouts and a separate draft model.

See [v1.24–v1.30](results/v1.30/README.md) for shorter follow-ups, FP16 worker restarts, MoE verification and the limits of four-bit activation tests.

See [v1.17–v1.23](results/v1.23/README.md) for compact draft verification, repeated records, greedy SDK comparisons, memory traffic, MoE and deep prefill.

See [v1.12–v1.16](results/v1.16/README.md) for compact prompt reuse, NextN coverage, rejected kernel changes and the original five-model comparison without token selection.

See the [integration audit](results/integration/README.md) for six greedy comparisons with SPACEMIT0, NextN on and off, and cached requests with 32000 reused tokens.

See [v1.11 deep verification](results/v1.11/README.md) for shared KV tiles on the K3 A100 cores.

See [v1.10 adaptive NextN](results/v1.10/README.md) for code and multilingual requests with and without prediction.

See [v1.9 NextN chains](results/v1.9/README.md) for three verified predictions versus one.

See [v1.8 verified NextN](results/v1.8/README.md) for Qwen3.5 code, prose and control requests.

See [v1.7 decode traffic](results/v1.7/README.md) for weight reads, rejected schedules and the cost of draft verification.

See [v1.6 greedy generation](results/v1.6/README.md) for Python, prose, periodic sequences and rejected A100 kernel changes.

See [v1.5 short text requests](results/v1.5/README.md) for first-token selection, graph reuse and A100 reader counts.

See [v1.4 strict JSON](results/v1.4/README.md) for vocabulary selection, image requests and replay checks.

See [v1.3 execution paths](results/v1.3/README.md) for distant copy, forced decode and rejected hardware changes.

See [v1.2 worker and hardware measurements](results/v1.2/README.md) for text reuse, generation, JSON and hardware limits.

See [v1.1 persistent inference](results/v1.1/README.md) for adjacent image pairs and strict JSON output.

## v0.1

[Repeat the benchmarks](methodology.md) · [Correctness](results/v0.1/accuracy.md) · [Long context and prefill profile](results/v0.1/context.md) · [Plan and release checks](../PLAN.md)

These are results from the original v0.1 test cycle. The publication build did not produce these results. Use the [methodology](methodology.md#reproduction-limits) to distinguish repeatable workloads from historical evidence.

## Stage 1 — Baseline comparison, 20 December 2026

In each pair, the first result is for llama.cpp SPACEMIT0. The second is for k3-llm in screened mode. The test system used Bianbu 4.0.9, Linux 6.18.3-generic, GCC 15.2.0, SDK 0.2.7 (`a6d4a241a9e875d96d299738b2e7bb471d520a7b`), and SPINE 0.7.5. The host used cores 0–7 at 2 GHz. The eight A100 cores used cores 8–15 at 1.8 GHz. The frequency governor was `userspace`. For repeated measurements, each result is the median of three runs after one warm-up run. Each range gives the minimum and maximum. The CSV files contain all individual measurements.

## Text

The context was 512 tokens. The tests used FP16 KV and prefill steps of up to 128 tokens. Decode used 16 forced tokens and did not time token selection. Both engines used the same tokenization of `Report 1: the local sensor is working normally.\n` and the numbered lines that followed. Runs for each engine were grouped, not alternated. Load time was measured once per process. It includes setup and screened checks. The file cache was not necessarily cold. RSS is the process peak after the second series, not the size of the weights. In [text.csv](results/v0.1/text.csv), all rows for a process show the same load time.

| Model | PP128 tokens/s | PP256 tokens/s | TG16 after 256, tokens/s | Load time, s | RSS, MiB |
|---|---:|---:|---:|---:|---:|
| SmolLM2 135M | 1968 → 3082 | 1946 → 2701 | 93.14 → 147.27 | 1.10 → 1.43 | 218 → 304 |
| Qwen3.5 2B | 227 → 363 | 232 → 360 | 16.08 → 17.72 | 18.61 → 4.98 | 1934 → 1702 |
| LFM3 1.7B | 384 → 532 | 389 → 523 | 18.20 → 20.46 | 24.89 → 4.29 | 1516 → 1518 |
| LFM2 8B-A1B | 84 → 262 | 84 → 261 | 21.97 → 23.50 | 74.10 → 11.51 | 5621 → 5567 |
| MiniCPM5 15B-A2.5B | 128 → 165 | 130 → 165 | 13.00 → 14.11 | 135.82 → 30.84 | 9903 → 9803 |

TG16 after 256, SDK → k3-llm ranges: SmolLM 93.01–93.23 → 147.14–147.58; Qwen 16.07–16.10 → 17.71–17.72; LFM3 18.17–18.22 → 20.46–20.47; LFM2 21.97–22.04 → 23.50–23.51; MiniCPM5 12.99–13.00 → 14.11–14.15. All 60 final token IDs matched the corresponding IDs from the other engine. In each process, the final logits matched the warm-up run. This test did not compare all logits between engines.

## Decision and vision

[Decision](results/v0.1/decision.csv): The context was 1024 tokens. Each engine used one process per model. Compute time excludes JSON processing and tokenization. For Omni, the time for two questions is the sum of two calls. For d1-2B, it is the time for one batch. The reference uses the left-padding correction from `check-decision`. These are not measurements of the uncorrected SDK. All JSON outputs matched, including probabilities. The first case calls for a refund. The second does not and selects the `technical` team.

| Model | One question, ms | Two questions, ms |
|---|---:|---:|
| Omni 600M | 95.79 → 47.35 | 209.52 → 102.25 |
| d1-2B | 182.40 → 143.18 | 276.73 → 203.30 |

[Vision](results/v0.1/vision.csv): Each run used a new process. The warm-up run warmed only the file cache. The context was 2048 tokens. The reply limit was 12 tokens. The input was the [19:02 image](inputs/clk1902.png). `wall_s` includes process startup, loading, prefill, reply generation, and process exit. The SDK uses its own MTMD without replacing any kernels. Both engines gave the same replies in all runs. OCR returned `19:02`. MiniCPM-V identified the time, but the token limit cut off the rest of its reply. One synthetic example does not measure overall OCR quality.

| Model | Encoder time, s | Total process time, s |
|---|---:|---:|
| MiniCPM-V 4.7 | 1.657 → 0.889 | 20.08 → 7.77 |
| MiniCPM-OCR | 3.590 → 1.984 | 8.98 → 9.22 |

OCR takes longer with a new screened process. The faster encoder does not save enough time to offset the longer load time, which includes screened memory checks. The 15 screened runs rejected 0 MiB. Nine A100 probes found no errors after the workload. These results do not rule out board instability.

