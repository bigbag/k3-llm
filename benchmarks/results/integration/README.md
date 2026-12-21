# Integration audit after v1.11

Use one [32 GiB K3](data/machine), host cores 0–7, eight A100 workers, SDK 0.2.7 and SPINE 0.7.5. Start in an empty build directory with the pinned archives. Run `./k3.sh build` and `./k3.sh build-screened`. The speed tests use the standard build. No CPU baseline or HTTP listener is involved.

## Greedy selection with fixed inputs

Use `taskset -c 0-7 ./k3.sh reference-greedy MODEL 512` and then `taskset -c 0-7 ./k3.sh bench-greedy MODEL 512`. Use the same installed GGUF, FP16 KV and forced tokens. Leave NextN off. Rates are tokens per second across three timed runs after warm-up. PP256 includes the first token selection. TG16 includes selection after each of 16 fixed inputs. These are not free-running replies. See the [raw logs](data/) for PP128 and load times. The SDK ran first. File cache state can affect load times. Do not compare startup from this order.

| Model | SDK PP256 | k3-llm PP256 | SDK TG16 | k3-llm TG16 | TG16 gain |
|---|---:|---:|---:|---:|---:|
| SmolLM2 135M | 1937.86 | 2764.83 | 92.62 | 143.07 | 54.47% |
| Qwen3.5 2B | 232.59 | 359.36 | 16.08 | 19.16 | 19.15% |
| LFM3 1.7B | 389.63 | 526.61 | 18.23 | 22.74 | 24.74% |
| LFM2 8B-A1B | 84.42 | 264.08 | 22.02 | 24.94 | 13.26% |
| MiniCPM5 15B-A2.5B | 129.87 | 167.08 | 12.95 | 15.14 | 16.91% |
| MiniCPM-V 1B, text only | 561.58 | 761.06 | 32.14 | 45.28 | 40.88% |

All 12 final token IDs matched across engines. Each engine also checked 68 choices per prompt length against its own full output. That is not a cross-engine comparison of every logit. The host connection timed out during MiniCPM5 loading. The board finished both runs under the same lock. The next command waited for the lock and checked both logs and memory before proceeding.

## Qwen3.5 2B worker latency

Run `taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/turns.py qwen2 GROUP CAPACITY`. Use the median milliseconds of trials 1–3. Exclude trial 0 and model loading. Include prediction, verification, misses and prompt processing. All 32 paired replies, including warm-up, matched in text, token counts and stop reason. All reached their token limit. These are timing comparisons, not code or language quality tests.

For `sustained` and `languages`, use 1024 slots. Compare the clean build with `K3_NEXTN` unset and `K3_NEXTN=1`. Both modes can use lookup and periodic drafts.

| Request | Output tokens | Off, ms | On, ms | Time saved |
|---|---:|---:|---:|---:|
| Python | 64 | 3495 | 2311 | 33.86% |
| Compass | 64 | 3515 | 2744 | 21.93% |
| Numbers | 64 | 2334 | 1915 | 17.97% |
| Russian | 48 | 2606 | 2581 | 0.95% |
| Chinese | 48 | 2654 | 2715 | −2.33% |
| C | 48 | 2690 | 1890 | 29.72% |

Keep NextN opt-in. One prompt per case does not predict the gain for a language. See the [prediction policy](../../../docs/optimization.md#verified-prediction).

For `deep`, use 32768 slots and `K3_NEXTN=1` in both builds. Compare the saved v1.10 control with the clean build. The first request took about 104 seconds. Each of the next seven requests reused 32000 tokens in [both](data/old.deep.log) [runs](data/new.deep.log). The repeated prefix produces nonzero KV but does not test retrieval. Each reply had 48 tokens.

| Request | [Previous kernel](data/old.deep.csv), ms | [Shared tile](data/new.deep.csv), ms | Time saved |
|---|---:|---:|---:|
| Python | 2738 | 2618 | 4.38% |
| Compass | 3642 | 3518 | 3.41% |

Both ranges were separate but neither request met the 5% target. The [synthetic gain](../v1.11/README.md) applies to verification only. Do not claim a 5% chat gain. The first read still dominates uncached latency. Single-token decode still reads most of the [weight panels](../v1.7/README.md) per step. These results do not prove a hardware limit.

## Checks

- `K3_NEXTN=1 ./k3.sh check qwen2 8192`: 42 exact [SDK comparisons](data/qwen2.check). `check-decision` with the two input records on `omni` and `d12` gave six exact comparisons. `check-vision` with the benchmark clock and the benchmark questions on `mini` and `ocr` gave four exact comparisons.
- `replay` at 512 on screened SmolLM2, Qwen and MiniCPM-V, plus `K3_KV8=compact` at 513 on Qwen and MiniCPM5: 510 checks without drift. Both compact runs matched full execution of the same compact model at 384, 385 and 512. This is not equivalence to FP16.
- [Worker flows](data/flows), [sampling](data/sampling) and [final memory probes](data/end.post) passed. Short probes cannot exclude intermittent faults.
