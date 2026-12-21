# v1.8 — verified NextN drafts on K3

Use `K3_NEXTN=1` for an opt-in experiment. The measured model was `qwen2` (Qwen3.5 2B) on one 32 GiB K3. The worker used FP16 KV, SDK 0.2.7, SPINE 0.7.5, eight A100s and host cores 0–7. No HTTP listener was necessary. This is not a comparison with llama.cpp.

## Complete worker requests

Compare the v1.6 control with the retained build (`late`). Use median milliseconds over three trials after warm-up. Include prompt processing, generation and reply handling. Exclude model load. All 24 replies including warm-up matched in content, usage and stop reason. The measured time ranges did not overlap for the first four rows.

| Request | Output tokens | Control | NextN | Time saved |
|---|---:|---:|---:|---:|
| Python binary search | 64 | 3457 | 2816 | 18.55% |
| Compass explanation | 64 | 3476 | 3074 | 11.57% |
| Number sequence | 64 | 2323 | 2202 | 5.21% |
| Multilingual words | 48 | 2697 | 2443 | 9.44% |
| Short answer | 2 | 252 | 252 | Within variation |
| Strict JSON | 13 | 887 | 885 | Within variation |

See the [main control](data/qwen2.base.csv), [main result](data/qwen2.late.csv), [extra control](data/extra.base.csv) and [extra result](data/extra.late.csv). The first four replies hit their limits. The JSON named the task instead of the city. Matching the control does not prove answer quality. These examples do not establish average throughput across languages or contexts.

Run these commands from the project root on the current build. Compare settings on the same board. The historical control used the previous binary. The extra controls originally ran in a separate driver with the same prompts and limits.

```bash
for case in sustained controls; do
    for enabled in 0 1; do
        K3_NEXTN=$enabled taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/turns.py qwen2 "$case" 1024
    done
done
```

With the option off, the [extra controls](data/extra.off.csv) matched the original replies. [Greedy TG16](data/off.greedy) gave 19.25 tokens/s after PP256. That benchmark uses fixed inputs and does not measure prediction. The [final memory scan](data/end.post) reported no errors.

## Selection and tradeoffs

The [last-state](data/qwen2.last.log) and [full-prompt](data/qwen2.full.log) probes ran the main model one token at a time. They compared each prediction with the next greedy token. Out of 61 positions per reply, the last state gave 54, 40 and 34 hits for code, prose and numbers. Full history gave 55, 44 and 49. These are not acceptance rates for the retained worker. A full prediction cost about 14 ms. The [full-history prototype](data/qwen2.whole.csv) replaced periodic lookup and increased sequence time to 3197 ms.

The [short-head prototype](data/qwen2.small.csv) retained lookup and periodic drafts. It searched the first 32768 vocabulary IDs for the draft only. The main model verified the complete four-row draft, including two filler tokens. The [immediate version](data/extra.final.csv) increased short-answer time to 288 ms. Delay prediction until after four emitted tokens. Use ordinary decode near context and reply limits. The [retained worker](data/qwen2.late.log) added 46497664 weight bytes and 524288 state bytes, excluding graph scratch. Models without the required NextN block do not gain this feature.

## Checks

A [temporary boundary test](data/edge) compared the final winner after 260 steps with an independent run without predictions. Prediction history wrapped to four rows. The main position remained 292. A reset discarded the hidden state. The [control CLI](data/base.chat) and [NextN CLI](data/late.chat) returned identical bytes for a 17-token reply, `/continue`, `/reset` and the repeated request. The CLI used a 65536-slot context, not a 65536-token prompt.

[Qwen replay](data/qwen2.replay) and [MiniCPM-V replay](data/mini.replay) each reported 102 checks without drift and 17 exact greedy winners. [Worker flows](data/flows) and [sampling](data/sampling) passed. The [raw data](data/) includes temporary drivers' output, not their source. Memory checks cannot exclude intermittent hardware faults.
