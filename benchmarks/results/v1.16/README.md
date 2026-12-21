# v1.12–v1.16 — generation and prompt reuse on K3

These labels identify test cycles, not releases. Compare `fc2bdb4` (`base`) with the local source on one 32 GiB K3. Use SDK 0.2.7, SPINE 0.7.5, host cores 0–7 and eight A100 workers. See the [plan](../../../PLAN.md) and [raw runs](data/). The standard build used the pinned SDK and reused unchanged objects from the integration build.

## Compact KV and long prompts

Use `cache_prompt: true` for adjacent text requests to the same worker. Before this change, compact KV bypassed the checkpoint even when the client requested it. The worker now retains the encoded prefix and saves the live ring rows with the recurrent state. See the [memory cost](../../../docs/memory.md#select-a-kv-mode).

Qwen3.5 2B received a 4028-token prompt and a 4047-token follow-up. It answered `Green` in one token. The new worker reused 3968 tokens. Times include local API processing but not model load or HTTP transport. The first and cold columns are single observations. The follow-up column gives the median and range of trials 1–3 after warm-up, in milliseconds.

| Worker | First request | Follow-up | Same follow-up without caching |
|---|---:|---:|---:|
| [Previous compact](data/base.restore.csv) | 10881 | 10905 (10905–10908) | 10907 |
| [Current compact](data/compact.restore.csv) | 11017 | 344.9 (344.8–345.3) | 11016 |
| [Current FP16](data/fp16.restore.csv) | 11270 | 344 (343–344) | 11155 |

This saves repeated work, not the first read. At 8192 slots the engine reported 77,475,456 state bytes in [compact mode](data/compact.restore.log) and 123,300,096 in [FP16](data/fp16.restore.log). These counts exclude the host checkpoint, weights and graph scratch. Compact KV can change logits relative to FP16.

With [384 reused tokens](data/compact.prefix.csv), the compact follow-up took 271 ms instead of 1271 ms without reuse. The [prefix test](data/compact.flow) also changed a word in the prefix. A first implementation did not restore the INT8 boundary and failed an assertion. After the fix, [compact replay](data/ring.replay) matched all 248320 logits at position 257 after filling 512 slots and overwriting part of the saved ring.

```bash
K3_KV8=compact uv run --offline --no-project python benchmarks/scripts/turns.py qwen2 restore 8192
K3_KV8=compact uv run --offline --no-project python benchmarks/scripts/turns.py qwen2 prefix 1024
K3_KV8=compact ./k3.sh replay qwen2 513
```

## Draft coverage

Run `K3_NEXTN=1 uv run --offline --no-project python benchmarks/scripts/turns.py qwen2 languages 1024`. Repeat with `sustained` and `coverage`. Compare the `base` and `final` CSV files. All 36 replies, token counts and stop reasons matched, including warm-up. The following medians exclude trial 0.

The worker skips NextN if at least three of the last four token IDs fall outside its first prediction window. The main decoder still uses the full vocabulary. On the [Chinese sky question](data/final.languages.csv), time fell from 2711 to 2569 ms (5.26%). The [Russian snow question](data/final.coverage.csv) took 2607 instead of 2712 ms. The Japanese moon question took 2647 instead of 2599 ms (+1.84%). Changes on [Python, prose and numbers](data/final.sustained.csv) were below 0.1%. Do not generalize these results to a language. NextN remains off by default.

## Rejected changes

The temporary variants are not runtime options. The logs record the tests, not the prototype sources.

- v1.12: moving one reader's search window to recent IDs increased [prose time](data/dynamic.sustained.csv) by 24.1%.
- v1.13: [128 launches per trial](data/dispatch) took about 21 µs each with a new stream (mode 0) and 9 µs with a retained stream (mode 1). Adding 256 grid barriers gave 121 µs total per launch (mode 2). The SDK already launches one grid per graph. The stream saving is small compared with a 52 ms step.
- v1.14: combining Q and K normalization broke [five comparisons](data/fused.check). Both the recurrent update and partial commit needed the actual token stride. The [corrected prototype](data/strided.check) matched the SDK. TG16 after PP256 changed from [19.05](data/selected.greedy) to [19.09](data/strided.greedy) tokens/s. Scratch in the SDK check rose from 4,854,720 bytes on the aligned build to 5,444,544 bytes with combined normalization.
- v1.15: reuse the 64 padding bytes in each compact Q6 tile for a 128-byte header boundary. [SDK checks](data/aligned.check) passed. [TG16](data/aligned.greedy) reached 19.08 tokens/s. Both builds used 1,431,688,320 weight bytes. Single load times were 1.747 and 1.730 s. Neither this change nor normalization justified a full request test.

## SDK throughput

See the [v1.16 logs](data/) and the [updated comparison](../../../README.md#k3-llm-vs-llamacpp-spacemit0). For each model, run the following commands in order. Use `smol135`, `qwen2`, `lfm3`, `lfm8` and `cpm15`. Leave NextN and KV overrides unset.

```bash
taskset -c 0-7 ./k3.sh reference qwen2 512
taskset -c 0-7 ./k3.sh bench qwen2 512
```

Use the `run=1` through `run=3` lines with `pp256` from each `.reference` and `.bench` file. Take the median of each rate, not the aggregate line. The benchmark forces the same 16 decode inputs. It excludes load and token selection. It does not measure chat latency, draft acceptance or the compact checkpoint.

## Checks

All five pairs agreed on the final token at both prompt sizes. No run reported replay drift. See [board settings](data/machine), [42 exact Qwen comparisons](data/final.check), [worker flows](data/flows), [sampling](data/sampling) and [final memory checks](data/end.post). Four replay runs gave 408 comparisons without drift: [Qwen FP16](data/qwen2.replay), [MiniCPM-V FP16](data/mini.replay), [Qwen compact](data/ring.replay) and [MiniCPM5 compact](data/cpm15.replay). Both compact runs matched after ring restoration. Replay checks repeatability, not agreement with another KV mode. Short probes cannot rule out intermittent memory faults.
