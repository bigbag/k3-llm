# v1.7 — decode weight traffic

Keep the [v1.6 worker](../v1.6/README.md). Neither scheduling change met the 5% target. Use one 32 GiB K3, host cores 0–7, eight A100 workers, SDK 0.2.7 and SPINE 0.7.5. The [logs](data/) include temporary experiments, not new runtime options.

## Work per token

The probe requested 24 tokens about a compass. It counted 25 head calls, including prompt selection. Sum the non-head panel bytes once per step. For each reader, multiply the tile count by the high stride. Add both strides for every exact refinement. Sum over readers and divide by the call count. Use decimal MB. The split vocabulary head shares storage with the embedding table on Qwen. Do not count the table a second time.

| Model | Body MB | Mean head MB | Baseline greedy TG16, tokens/s after PP256 | Estimated logical GB/s |
|---|---:|---:|---:|---:|
| [Qwen3.5 2B](data/qwen2.probe) | 1000.1 | 291.4 | 19.31 | 24.9 |
| [MiniCPM-V 1B](data/mini.probe) | 345.7 | 147.3 | 45.27 | 22.3 |

The last column combines two workloads. It is not a DRAM counter. Cache reuse, other weights, KV, activations and writes can change physical traffic. The [checked read test](data/pre) reached 30.13 GB/s with four readers and 23.28 with eight. The body panels represent 1.37 billion and 0.50 billion weights. At two operations per weight, the body alone requires about 0.053 and 0.045 TOPS at these rates. Do not equate these useful operations with the [register-only IME2 test](../v1.2/data/tops). This comparison cannot prove hardware saturation.

## Scheduling experiments

Run `taskset -c 0-7 ./k3.sh bench-greedy MODEL 512`. Start each Q4 reader at a different tile and wrap within its own range. With zero, one and two tiles of offset per lane, Qwen gave 19.31, 19.25 and 19.27 tokens/s. MiniCPM-V gave 45.27, 45.29 and 45.08. Reject both shifts.

Most exact refinements ran on reader zero. Distribute vocabulary tiles in groups of 32 across readers instead. Compare complete requests with `taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/turns.py MODEL sustained 1024`. Use the median of trials 1–3 in milliseconds. All 24 replies including warm-up matched in text, usage and stop reason. Each reply reached the 64-token limit.

| Request | [Qwen](data/qwen2.base.csv) | [Striped](data/qwen2.balance.csv) | [MiniCPM-V](data/mini.base.csv) | [Striped](data/mini.balance.csv) |
|---|---:|---:|---:|---:|
| Python | 3461 | 3456 | 1497 | 1497 |
| Prose | 3480 | 3466 | 1498 | 1489 |
| Sequence | 2322 | 2316 | 1064 | 1063 |

## Cost of verification

The temporary driver recorded a greedy continuation after 32 input tokens. After four more single steps, it timed the next 12 tokens. It supplied the correct prefix of each four-row draft and a wrong next ID for partial matches. It checked the next winner and position after each call. Divide the median time of trials 1–3 by 12. The first row is already known. One committed row means all predictions failed.

| Committed rows per call | [Qwen ms/token](data/qwen2.oracle) | [MiniCPM-V ms/token](data/mini.oracle) |
|---|---:|---:|
| Single step, no draft | 51.83 | 22.11 |
| 1 | 62.88 | 29.46 |
| 2 | 38.14 | 18.54 |
| 3 | 29.21 | 14.20 |
| 4 | 24.83 | 12.17 |

These are not generation speeds with a real predictor. For two committed rows, the 5% target leaves `2 × (0.95 × single − two)` ms for prediction: 22.19 on Qwen and 4.93 on MiniCPM-V. With only one prediction per call and zero prediction cost, the required hit rates are about 38% and 63%. A real predictor needs higher rates. This excludes prompt processing and does not measure NextN.

The retained worker passed [Qwen replay](data/qwen2.replay), [MiniCPM-V replay](data/mini.replay) and [nine final memory checks](data/end.post). Replay checks repeatability, not agreement with another engine.
