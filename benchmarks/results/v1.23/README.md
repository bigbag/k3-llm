# v1.17–v1.23 — verified drafts and K3 memory traffic

Use one 32 GiB K3, SDK 0.2.7, SPINE 0.7.5, host cores 0–7 and eight A100 workers. Compare `4f77c03` (`base`, v1.16) with the selected worker (`final`). These labels identify experiments, not releases. The [data](data/) include rejected prototypes. The [plan](../../../PLAN.md) gives the acceptance criteria.

## Complete worker requests

Run `taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/turns.py MODEL CASE CONTEXT` from the project root. Use a fresh worker for each case. Report median milliseconds for trials 1–3 after trial 0. Compare the text, stop reason and token counts on all four trials. All 48 pairs matched. Matching the control does not establish task quality.

| Model and case | Request | v1.16 ms | Selected ms | Time saved |
|---|---|---:|---:|---:|
| Qwen, records | Status lines | 1560 | 1405 | 9.96% |
| Qwen, records | CSV | 1744 | 1585 | 9.11% |
| Qwen, records | Ordinary prose | 1763 | 1762 | 0.08% |
| MiniCPM-V, records | Status lines | 738 | 667 | 9.62% |
| MiniCPM-V, records | CSV | 903 | 811 | 10.14% |
| MiniCPM-V, records | Ordinary prose | 784 | 784 | −0.11% |
| Qwen, compact | Python | 5242 | 4279 | 18.38% |
| Qwen, compact | Compass | 2899 | 2276 | 21.50% |
| Qwen, compact | Numbers | 2972 | 1854 | 37.61% |
| Qwen, controls | Two tokens | 253 | 253 | −0.02% |
| Qwen, controls | Varied words | 2702 | 2204 | 18.42% |
| Qwen, controls | Strict JSON | 892 | 893 | −0.09% |

- `records 1024`: FP16, no NextN. Compare [Qwen control](data/qwen2.base.records.csv) and [selected](data/qwen2.final.records.csv), [MiniCPM-V control](data/mini.base.records.csv) and [selected](data/mini.final.records.csv). Prefer the longest suffix up to 32 tokens. On ties, choose the latest match. This helps when repeated fields have different values. The main decoder checks every proposal.
- `compact 2048` and `controls 1024`: set `K3_KV8=compact` on both versions. Add `K3_NEXTN=1` only on the selected worker. The old worker cannot verify compact drafts. This measures the combined change, not the effect of cache compression. Compare [control](data/base.compact.csv) and [selected](data/final.compact.csv), including [short controls](data/base.controls.csv) and [their results](data/final.controls.csv). The [worker log](data/final.compact.log) shows eight hits at 896 tokens. Python reads the prompt again each round because the preceding sequence checkpoint is longer. Compass and numbers reuse the prefix. Each request generates 48 tokens. Do not compare the three times as decode rates.
- The intermediate `ring` worker enabled compact verification before the suffix change. In `sustained 1024`, number sequences took 2329 vs 3493 ms on [Qwen](data/qwen2.ring.sustained.csv) and 1058 vs 1491 ms on [MiniCPM-V](data/mini.ring.sustained.csv). No NextN was needed. The [NextN run](data/qwen2.next.sustained.csv) took 2306 ms for Python vs [3483 ms](data/qwen2.base.sustained.csv). These short prompts do not exercise a large INT8 prefix. The [restore test](data/qwen2.next.restore.csv) compared a cached follow-up with a cold request in the same mode.

## SDK comparison

Run `./k3.sh reference-greedy MODEL 512` and `./k3.sh bench-greedy MODEL 512` with FP16 KV and no NextN. Use identical forced inputs. Include greedy selection, not model load. Rates are total tokens divided by total time for three runs after warm-up. The last tokens matched at both prompt lengths. This is not the full-logit benchmark in the v1.16 table.

| Model | SDK PP256 | k3-llm PP256 | SDK TG16 | k3-llm TG16 |
|---|---:|---:|---:|---:|
| Qwen3.5 2B | [233.08](data/qwen2.reference-greedy) | [360.85](data/qwen2.bench-greedy) | 16.05 | 19.07 |
| MiniCPM-V 1B, text | [557.87](data/mini.reference-greedy) | [767.54](data/mini.bench-greedy) | 32.03 | 45.07 |

## Rejected changes and limits

- v1.17: [perf](data/pmu) counted all work on cores 8–15 during the Qwen greedy benchmark, including startup. IPC was 0.34. L1 data load misses were 34.18% of loads. Generic cache misses and LLC misses were unavailable. No DDR counter was available. In the [read experiment](data/mixed), each phase used eight checked 2 GiB reads. Median GB/s with one disjoint X100 reader off/on/off/on: 23.25/19.35/23.23/19.32. Do not interpret checked reads as physical DDR traffic or a concurrent model benchmark.
- v1.18: simulate a three-bit first pass. Count N32 tiles with an upper bound at least as high as the true winning score. On a 24-token compass reply, [Qwen](data/qwen2.survival) retained 110701/194000 and [MiniCPM-V](data/mini.survival) retained 129213/193825. Even a separate fourth bit saves less than 3% of the [estimated whole-step panel bytes](../v1.7/README.md) on this input. This is a traffic estimate, not a timing.
- v1.21: the [LFM2 8B MoE trace](data/lfm8.routes) counted 108 Q8 calls at 128 rows. On average 26.1 of 32 experts were active and needed 76.8 M8 groups. Change the maximum rows per Q8 weight panel. Median PP256 rates for [8](data/lfm8.final), [16](data/lfm8.w2), [32](data/lfm8.group) and [64](data/lfm8.w8) rows were 262.31, 271.30, 272.24 and 270.33 tokens/s. The best time saving was 3.65% at PP256 and 4.35% at PP128. Keep the existing schedule.
- v1.22: compute all maxima before the probabilities on complete attention tiles. Use compact Qwen with 16128 zero prefix slots and two batches of 128 repeated sample tokens. Time only the second batch. Median [original](data/ring.depth) and [two-pass](data/panel.depth) times were 436.727 and 436.673 ms. The [final logit files](data/depth.sha) matched byte for byte. This test does not measure reading a 16K document.

## Checks

[Qwen FP16](data/final.check) matched the SDK in 42 comparisons. Replay reported zero drift in 510 checks: [Qwen FP16](data/qwen2.replay), [MiniCPM-V FP16](data/mini.replay), [Qwen compact](data/qwen2.compact), [MiniCPM-V compact](data/mini.compact) and [MiniCPM5 compact](data/cpm15.compact). On the two eligible compact models, compare all logits after committing one through four rows at position 384. Check that verification cannot cross the compression boundary. These comparisons use compact single steps, not FP16 as a reference. [Worker flows](data/flows), [sampling](data/sampling) and [nine final memory probes](data/end.post) passed. Short probes cannot exclude intermittent faults.
