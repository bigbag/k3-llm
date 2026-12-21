# v1.2 — K3 worker and hardware measurements

Start: `82fd37b`. This is a local test cycle, not a release. Use the standard build, SDK 0.2.7, SPINE 0.7.5 and 32 GiB K3. The host used cores 0–7. The default worker used eight A100 cores. See the [plan](../../../PLAN.md) and [raw measurements](data/).

## Worker requests

Times are medians in milliseconds for three requests after warm-up. They include the local API and worker, not model load or HTTP transport. The prefix control sends the same conversation without reuse. The generation and vision controls use the step 2 build before draft verification and grammar selection changed. Compare each answer, input count, output count and stop reason with its control. All matched. This checks equivalence on the test inputs, not answer quality.

| Request | Control | Optimized |
|---|---:|---:|
| [Qwen3.5 follow-up](data/qwen2.prefix.csv), 384 tokens reused | 1322 | 282 |
| [LFM3 follow-up](data/lfm3.prefix.csv), 384 tokens reused | 1278 | 548 |
| [Qwen3.5 copy](data/gen.opt.csv), 39 output tokens | 2274 | 1269 |
| Qwen3.5 ordinary generation, 24-token limit | 1397 | 1396 |
| Qwen3.5 strict JSON | 1552 | 1057 |
| [MiniCPM-V strict JSON](data/vision.opt.csv) | 2145 | 1787 |
| MiniCPM-V new image | 1153 | 1142 |
| MiniCPM-V adjacent pair | 1351 | 1349 |

Keep the prefix checkpoint, verified drafts and grammar shortlist. LFM3 reached the eight-token limit. The Qwen JSON answer named the task instead of the city. The ordinary and image controls show no material speed change. See the [text](data/gen.base.csv) and [image](data/vision.base.csv) controls. The prefix test used a short document, not 8192 input tokens.

Run each command separately from the project root. Trial 0 in the text CSV is warm-up. The vision driver omits warm-up from its CSV.

```bash
for m in qwen2 lfm3; do
    taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/turns.py "$m" prefix 8192
done
taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/turns.py qwen2 generate 2048
taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/server.py
```

## Hardware limits and rejected changes

Use `./k3.sh bench MODEL 512` for unsplit timing. Divide total tokens by total time for three measured runs after warm-up. PP256 reads 256 input tokens. TG16 uses 16 fixed tokens. These are not worker request times.

| Qwen3.5 configuration | PP256 tokens/s | TG16 tokens/s |
|---|---:|---:|
| [llama.cpp SPACEMIT0](data/qwen2.sdk) | 231.30 | 16.06 |
| [4 workers](data/qwen2.4) | 222.51 | 17.70 |
| [6 workers](data/qwen2.6) | 264.76 | 17.77 |
| [8 workers](data/qwen2.8) | 358.38 | 17.89 |

The checked [2 GiB reads](data/pre) reached about 30 GB/s with four workers and 22 GB/s with eight. The [scratch test](../../scripts/scratch.cpp) measured [864 GB/s](data/scratch) of aggregate local reads plus writes and a 0.437 microsecond grid barrier. The [register test](data/tops) reached 58.855 effective TOPS for 2:4 sparse INT4, or 29.428 TOPS for nonzero operations. None of these tests measures memory traffic during inference. Split graph profiles include synchronization overhead.

- LFM2 MoE: [four workers](data/lfm8.4) reduced PP256 from 264.59 to 78.19 and TG16 from 23.61 to 21.92. Worker count also changes kernel selection.
- Six readers instead of four for single-row gate/up and down projections reduced TG16 from 17.89 to 17.35 for Qwen, 20.40 to 19.95 for LFM3 and 37.39 to 37.09 for MiniCPM-V. See the `*.ffn6` logs.
- The [MTMD callback](data/encoder) recorded 896 ms across 709 operations. Projections used 426 ms, custom attention 294 ms and seven CONCAT operations 2.5 ms. The last column is microseconds. Splitting large Q8 projections along K to fit more rows in local scratch did not improve [new image latency](data/vision.slice.csv). All nine replies matched. Keep the original kernels.

The callback and rejected kernels were temporary builds. The raw records do not contain their source. The tests do not establish a hardware maximum or a gain for long-context decode.

## Combined checks

All four [K3 flows](data/final.flows) passed. The [sampling check](data/final.sampling) matched the SDK. With a 2048-token window, [Qwen](data/qwen2.final.csv) and [LFM3](data/lfm3.final.csv) gave identical warm and cold results. The [vision check](data/final.vision) matched all 248094 logits after the prompt and after one decode step. It shares the image embeddings with the reference. All nine [final memory probes](data/final.post) passed. These checks do not exclude intermittent memory errors.
