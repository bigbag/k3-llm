# v1.31–v1.37 — first reads and compact restarts

Use one 32 GiB K3, host cores 0–7, eight A100 workers, SDK 0.2.7 and SPINE 0.7.5. The control is `962028a`. These are test cycles, not releases. See the [plan](../../../PLAN.md) and [data](data/). Only compact snapshots passed the selection criteria. They do not accelerate an unseen document or change ordinary generation.

## Restart a text worker

Run `K3_KV8=compact taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/restart.py`. Repeat with `K3_KV8=fp16`. Use Qwen3.5 2B and a 4096-token window. Each trial starts and stops a separate process with a warm filesystem cache. The control does not use a snapshot. The restore time includes model verification. Use medians of trials 1–3 after trial 0. The initial save is a single measurement. The two modes use different prompts and reply limits. Compare only within a row.

| KV | Input / output tokens | File bytes | First save, ms | Cold, ms | Restore, ms | Time saved |
|---|---:|---:|---:|---:|---:|---:|
| [Compact](data/compact.restart) | 2138 / 48 | 34409536 | 11511 | 9613 | 6003 | 37.55% |
| [FP16](data/fp16.restart) | 2026 / 1 | 43794496 | 9530 | 7606 | 4336 | 43.00% |

All replies matched their controls, including counts and stop reasons. Corruption and changes to the context, prefix or KV mode caused misses. The compact checkpoint at 2048 includes 1856 packed rows and 192 recent rows. The recent rows occupy slots 320–383 and 0–127. No unused slots go to disk. See [setup and privacy](../../../docs/server.md).

A separate diagnostic repeated the depth sample to 2049 tokens. It compared the final prompt logits and 66 more greedy steps from two processes. The [save](data/save.exact) and [restore](data/restore.exact) produced [identical bytes](data/exact.sha) for all 67 × 248320 scores. This checks compact against compact, not against FP16.

## First-read experiments

The temporary driver started with zero KV and recurrent state. It repeated five sample tokens over 256 positions at each depth. Measure all 256 positions, including final projection. Do not interpret these times as full document reads or retrieval accuracy. The separate split graph profile measured only the final 128 positions. Its callbacks synchronize operators and can prevent fusion. The share below is the sum of six GQA projection groups divided by all split times.

| End position | GQA share | [M128, ms](data/original.depth) | [New tile, ms](data/flash.depth) | [Adaptive, ms](data/adaptive.depth) |
|---|---:|---:|---:|---:|
| 4096 | 5.0% | 731.7 | 727.1 | 729.8 |
| 8192 | 9.2% | 769.4 | 765.5 | 767.6 |
| 16384 | 16.6% | 845.2 | 842.3 | 953.7 |
| 32768 | 28.2% | 996.7 | 994.6 | 1133.4 |

- v1.31–v1.32: traverse QK by key panel and pack full probability tiles without masked tails in TCM. [Output](data/flash.sha) matched the [control](data/original.sha). No median saved 1%.
- v1.33: switch to M64 at 16384 and above. Scratch fell from 26368256 to 19813120 bytes. The shorter batch cost 13–14% more time. The winner stayed the same, but [relative L2](data/changes) was 1.43% and 1.69%. Changing batch boundaries changes the compact compression frontier. This comparison does not isolate that effect from other batch arithmetic.
- v1.34: stream Q4 payloads separately from scales and zero points. Place both Q6 bit planes in each vocabulary tile. Keep SDK Q4 panels for prefill. [Logits](data/panels.check) matched. The extra copy used 455737344 bytes. Load took 2.08 instead of 1.72 seconds in one run. TG16 after PP256 fell from [19.09](data/base.greedy) to [18.21](data/panels.greedy) tokens/s.
- v1.35: load Qwen3.5 0.8B beside 2B. Check the vocabulary and token strings. After ordinary lookup and pattern prediction miss, propose three tokens on the same A100 team. Verify on 2B. Reset and replay the small model if it advanced beyond the accepted prefix. Stop after two resets. The extra weights used 610044544 bytes. The request times include replay, not model loading.

| 64-token request | [Control, ms](data/base.sustained.csv) | [Two models, ms](data/dual.sustained.csv) | [Accepted / proposed](data/dual.sustained.log) |
|---|---:|---:|---:|
| Python | 3476 | 3523 | 18 / 24 |
| Prose | 3496 | 3389 | 29 / 36 |
| Sequence | 2329 | 2318 | 18 / 18 |

All 12 responses matched. The largest saving was 3.06%. This rejects this serial schedule, not all possible draft models.

## Integration checks

- Compare `reference-greedy` and `bench-greedy` on `qwen2 512` with FP16 KV and no NextN. After 256 prompt tokens, greedy TG16 reached [16.05](data/sdk.greedy) tokens/s on SPACEMIT0, [19.09](data/base.greedy) on v1.30 and [19.11](data/final.greedy) on the final build. The last two used the same 1431688320 weight bytes and 27158784 state bytes. No material change from v1.30.
- Run `turns.py qwen2 branch 1024` with compact KV. All 17 replies matched between [v1.30](data/base.branch.csv) and [this build](data/final.branch.csv). The four warm medians differed by less than 0.2%. The last cold case is a single check.
- [SDK check](data/final.check): 42 exact comparisons. [FP16](data/fp16.replay) and [compact](data/compact.replay) replay: 204 comparisons without drift. Both used NextN. Replay tests repeatability within a mode.
- [Worker flows](data/flows), [sampling](data/sampling), [snapshot limits](data/limits) and [memory checks](data/end.post) passed. Short memory checks cannot rule out intermittent faults.

## SDK throughput

The v1.37 runs used the [v1.16 procedure](../v1.16/README.md#sdk-throughput) on the [same board](data/machine). See the [latest comparison](../../../README.md#k3-llm-vs-llamacpp-spacemit0). Use `reference` and `bench`, not their greedy variants. The [logs](data/) include a warm-up and three measured trials per prompt size. Compare the rates for the same model and prompt size, not across different tokenizers.

All five pairs matched on the final token at both prompt sizes. All ten logs reported zero replay drift. See [memory checks after MiniCPM5](data/cpm15.post).
