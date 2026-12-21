# v1.24–v1.30 — prompt reuse and MoE verification

Use one 32 GiB K3, SDK 0.2.7, SPINE 0.7.5, host cores 0–7 and eight A100 workers. The [plan](../../../PLAN.md) sets the selection criteria. These labels identify experiments, not binary releases. The [data](data/) include temporary builds. `base` is `d81d5ee`, `final` adds the second checkpoint, `selected` adds compact G16 verification and `release` is the integrated build.

## Worker requests

Run `taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/turns.py MODEL CASE 1024`. Use `qwen2 branch` with `K3_KV8=fp16` and `compact`, and `cpm15 records` with `K3_KV8=compact`. Leave NextN off. Compare text, token counts and stop reasons. Use the median of trials 1–3 after trial 0. The last cold request in each branch test is an extra correctness check.

| Request | v1.23 ms | Integrated ms | Time saved |
|---|---:|---:|---:|
| Qwen, 716 back to 476 tokens, compact | [1349](data/base.compact.branch.csv) | [346](data/release.compact.branch.csv) | 74.36% |
| Qwen, 716 back to 476 tokens, FP16 | [1396](data/base.fp16.branch.csv) | [353](data/release.fp16.branch.csv) | 74.74% |
| MiniCPM5, status records | [3122](data/base.records.csv) | [2559](data/release.records.csv) | 18.02% |
| MiniCPM5, CSV | 3740 | 3047 | 18.53% |
| MiniCPM5, ordinary prose | 2416 | 2418 | −0.05% |

All 46 pairs matched. The [compact worker](data/release.compact.branch.log) reused 384 tokens on rewind. The two longer branches differed by less than 1% in both modes. The second checkpoint does not accelerate the first request.

## Restart with FP16 KV

Run `taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/restart.py`. Each request starts and stops a new Qwen worker. The test uses a warm filesystem cache, not a board reboot. Timing includes the model load and, when enabled, GGUF verification. The [worker](data/worker.restart) took 7636 ms without a snapshot and 4341 ms with one (43.15% less). The first save took 9563 ms. The file used 43794496 bytes. All requests used 2026 input tokens and returned the same one-token answer. Corrupt data, a different context and a changed prefix caused misses. See [storage and trust requirements](../../../docs/server.md).

Earlier standalone experiments used fixed tokens and compared the entire next-step logit vector by SHA-256. Restoring [512 tokens](data/restart) saved only 4%. At [2048 tokens](data/long), restart time fell from 7677 to 3428 ms. These are prototype results, not worker timings. The worker skips short prefixes and limits the file to 64 MiB.

## Fixed-input comparison

Run `./k3.sh reference-greedy MODEL 512` and `./k3.sh bench-greedy MODEL 512`. Both paths use FP16 KV, identical forced tokens and greedy selection. Use the rate over three timed runs after warm-up. Do not include model loading or interpret this as speculative generation. Both final winners matched at both prompt lengths.

| Model | SDK PP256 tok/s | k3-llm PP256 tok/s | SDK TG16 tok/s | k3-llm TG16 tok/s |
|---|---:|---:|---:|---:|
| [Qwen3.5 2B](data/qwen2.bench-greedy) | [232.62](data/qwen2.reference-greedy) | 364.00 | 16.09 | 19.09 |
| [MiniCPM5 15B MoE](data/cpm15.bench-greedy) | [129.24](data/cpm15.reference-greedy) | 167.06 | 12.92 | 15.12 |

## Correctness

- [Qwen SDK check](data/final.check): 42 exact comparisons with NextN enabled.
- [Qwen](data/qwen2.replay), [MiniCPM-V](data/mini.replay), [compact Qwen](data/qwen2.compact) and [compact MiniCPM5](data/cpm15.replay): 408 replay comparisons without drift. Both compact cases restored the shorter checkpoint after ring wrap. All four commit lengths matched the next single-step logits. These are within-mode comparisons, not equivalence between FP16 and compact KV.
- [Snapshot limits](data/snapshot.limits): a short prompt and an oversized state bypassed disk storage. Compact KV was refused.
- Four [worker flows](data/flows), [sampling](data/sampling) and [nine final memory checks](data/limits.post) passed. Short probes cannot rule out intermittent faults.

## Rejected experiments

- v1.25: batching expert projections changed logits after rejection on [MiniCPM5](data/cpm15.moe) and [LFM2](data/lfm8.moe). The SDK rejected [row concatenation](data/concat.failure). Concatenate along the feature axis and reshape. With separate routing, all four commit lengths matched single steps. LFM2 still took 8.08% longer on status records. Keep it on single steps. The MiniCPM5 [sustained controls](data/cpm15.selected.sustained.csv) ranged from 1.51% slower on Python to 1.49% faster on numbers than the [single-step worker](data/cpm15.final.sustained.csv).
- v1.26: switch from four rows to two after a NextN miss. [Prose](data/adaptive.sustained.csv) took 5.64% longer than the [control](data/final.sustained.csv). Varied words took 4.12% longer. Keep four rows.
- v1.27: `./k3.sh tops` gave [14.706 INT8, 29.428 INT4 and 58.870 sparse INT4 TOPS](data/ime) in registers. The last figure counts skipped zeros. Actual nonzero work was 29.435 TOPS. No model was pruned. Separately, replacing the two nibble passes with signed four-bit Q4 activations moved Qwen TG16 from [19.10](data/selected.i4) to [19.15](data/reduced.i4) tok/s but failed [13 SDK comparisons](data/reduced.check). Do not change precision.
- v1.28: write probabilities directly into IME2 panels instead of transposing eight rows together. Measure the final 128 tokens after a zero-filled prefix and one 128-token batch, at 16384 slots with compact KV. Discard [the first attempt](data/scatter-i4.depth): it included the experimental activation header. With normal precision, [direct stores](data/scattered.depth) took 449.3 ms versus [439.1 ms](data/gemv.depth). [All output bytes matched](data/depth.sha). This is not a retrieval test.
