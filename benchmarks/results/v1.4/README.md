# v1.4 — strict JSON on K3

Compare `af3cdf4` with two local changes on one 32 GiB K3. Use SDK 0.2.7, SPINE 0.7.5, host cores 0–7 and eight A100 workers. See the [plan](../../../PLAN.md) and [measurements](data/). This is not a release.

## Worker latency

Times are median milliseconds for three trials after warm-up. The worker stays loaded. The timer includes the local API, not a listening socket or model load. The first six rows use text only. The guided prompt gives an example of the required JSON. The conflict prompt requests plain text, but the API requires JSON.

| Model and request | Control | Wider search | Wider search and deferred head |
|---|---:|---:|---:|
| Qwen3.5 2B, plain | 199.9 | 200.4 | 193.4 |
| Qwen3.5 2B, guided | 453.3 | 454.2 | 411.2 |
| Qwen3.5 2B, conflict | 926.7 | 809.3 | 793.4 |
| MiniCPM-V, plain | 104.9 | 105.4 | 97.4 |
| MiniCPM-V, guided | 229.4 | 229.4 | 191.8 |
| MiniCPM-V, conflict | 521.6 | 397.7 | 340.4 |
| MiniCPM-V, new image | 1142.3 | — | 1146.7 |
| MiniCPM-V, adjacent pair | 1349.0 | — | 1351.5 |
| MiniCPM-V, clock image and JSON | 1785.3 | — | 1662.8 |

The 24 text replies including warm-up and nine measured image replies matched in text, token counts and stop reason. The text script alternates plain and constrained requests. This can change graph reuse. Do not apply the plain result to ordinary sustained decode. Only one clock fixture was tested for image JSON.

## Decisions

1. The split graph measured 15.3 ms per [Qwen vocabulary projection](data/qwen2.ops) and 9.8 ms on [MiniCPM-V](data/mini.ops). These include dispatch. The separate grammar probe recorded one top-50 miss on each model. Full filtering took [141 ms](data/qwen2.prof.log) and [145 ms](data/mini.prof.log). The first allowed tokens ranked 108 and 288. Do not add these timings to the worker measurements.
2. Keep the intermediate 1024-token search. It reduced conflict latency by 12.7% on Qwen and 23.8% on MiniCPM-V. Rebuild from the original scores because the initial RVV filter need not retain the top 1024. Fall back to the full vocabulary if necessary.
3. Keep the deferred head. During constrained decode the A100 workers find the exact best token first. If it is invalid, a separate graph projects the same normalized row without replaying the decoder. This costs an extra projection on rejection. Compared with wider search alone, guided requests took 9.5% less time on Qwen and 16.4% less on MiniCPM-V. Frequent rejection can erase the gain.
4. The [image control](data/base.vision.csv) and [combined run](data/checked.vision.csv) show a 6.9% gain for strict JSON. Neither image control slowed by 3%. The [worker flows](data/flows), [sampling](data/sampling) and [final memory checks](data/end.post) passed. A pass cannot exclude intermittent memory errors.

## Repeat

Run from the project root. Use the current scripts with each build. Use `uv` and run one model at a time. The `base`, `wide` and `final` text CSV files are the control, intermediate and combined selections. `trial` is the preliminary deferred-head build. `checked` includes the additional replay comparison. The profiling and tied-score probes were temporary programs.

```bash
for model in qwen2 mini; do
    taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/selection.py "$model"
done
taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/server.py
for model in qwen2 mini smol135 ocr; do
    taskset -c 0-7 ./k3.sh replay "$model" 512
done
```

Replay compares 16 recovered vocabulary vectors per model with full decode, byte for byte. It checks that the second projection does not advance the sequence. This is an internal equivalence test, not an independent model-quality test. For the [Qwen](data/Qwen3.5-2B.mask) and [MiniCPM-V](data/MiniCPM-V.mask) boundary probes, use the SDK grammar to split valid and invalid token IDs. Put equal scores on the first two valid IDs. Put higher scores on rank minus one invalid IDs. Require the first valid ID at ranks 1, 50, 51, 108, 288, 1024, 1025 and 2049.
