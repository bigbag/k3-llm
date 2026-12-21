# v1.5 — short text requests on K3

Compare the local v1.4 worker (`base`), greedy prompt selection (`first`) and the combined worker (`cache`). This is not a release or a comparison with llama.cpp. Use the standard build on one 32 GiB board, SDK 0.2.7, SPINE 0.7.5, eight A100 workers and host cores 0-7. See the [plan](../../../PLAN.md) and [raw results](data/).

## Request latency

Use a persistent worker without a listening socket. Run each model separately. Exclude startup and trial 0. The table gives median milliseconds for three complete requests. All cases disable prompt history reuse. The worker still reuses graph structure.

```bash
for m in qwen2 mini; do
    taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/turns.py "$m" decode 1024
done
```

| Model | Case | Base | First | Combined |
|---|---|---:|---:|---:|
| Qwen3.5 2B | Short | 183.71 | 176.87 | 177.00 |
| Qwen3.5 2B | Same shape, different text | 183.69 | 176.90 | 177.25 |
| Qwen3.5 2B | Ordinary, 24 output tokens | 1398.56 | 1391.65 | 1382.37 |
| Qwen3.5 2B | Short after shape change | 191.69 | 185.35 | 177.47 |
| MiniCPM-V 1B | Short | 89.65 | 83.49 | 83.47 |
| MiniCPM-V 1B | Same shape, different text | 89.51 | 83.34 | 83.45 |
| MiniCPM-V 1B | Ordinary, 24 output tokens | 621.30 | 613.73 | 607.60 |
| MiniCPM-V 1B | Short after shape change | 98.04 | 91.68 | 83.67 |

The short prompts had 19 input tokens and one output token. The ordinary prompt had 22 input tokens. The temporary `prof` build timed plan destruction and construction. A change between these shapes cost about 6–7 ms. Do not use `prof` for acceptance.

Keep greedy selection for the first token. On MiniCPM-V, the short case improved by 6.9%. Keep one extra small graph. On the same model, this cut the changed-shape case by another 8.7% relative to `first`. The combined change reduced this case by 7.4% on Qwen and 14.7% on MiniCPM-V. The measured ranges did not overlap. The 24-token responses hit the length limit. These timings do not show a 5% gain for ordinary sustained generation.

## A100 schedule

Run `taskset -c 0-7 ./k3.sh bench-greedy MODEL 512` for each model. Use 16 forced steps after each prompt. Compare the combined worker with a temporary build (`alt`) that changed the reader limit for candidate selection only: six to four for compact panels, four to six for dense panels. Keep the full projection unchanged. The reported rate uses total time for three runs after warm-up. Each row includes 68 choices checked against full output.

| Model | Input tokens | Original tokens/s | Alternate tokens/s |
|---|---:|---:|---:|
| Qwen3.5 2B | 128 | 19.19 | 18.18 |
| Qwen3.5 2B | 256 | 19.22 | 18.21 |
| MiniCPM-V 1B | 128 | 45.00 | 44.47 |
| MiniCPM-V 1B | 256 | 45.13 | 44.64 |

Reject the change. The standalone memory read rate did not predict the best reader count for the projection. This test does not establish a hardware limit.

## Checks and cost

The temporary `edge` driver ran `replay` and compared the next token and position with independent cold full-output passes. It used prompt lengths 19, 22, 19, 32, 33, 32, 1, 128, 129, 150, 256, 257 and 150. The second 19-token input had different content. All 39 comparisons passed on Qwen, MiniCPM-V and MiniCPM-OCR. Replay reported no changed logits. All 48 recovered decode vectors matched full output.

With the decode plan still present, device scratch rose from 5.25 to 8.81 MB on Qwen and from 4.95 to 8.19 MB on MiniCPM-V when the 22-token graph joined the 19-token graph. This excludes host graph metadata. A 33-token prompt evicted the spare. OCR used ordinary output and did not keep a spare.

All worker replies, token counts and stops matched the control. The four K3 flows, sampling check and final nine memory probes passed. These probes cannot exclude intermittent memory faults.
