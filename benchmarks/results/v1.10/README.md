# v1.10 — adaptive NextN on K3

Use the same `qwen2` file, SDK 0.2.7, SPINE 0.7.5, FP16 KV, eight A100 workers and host cores 0–7 on one 32 GiB K3. The [v1.9 control](../v1.9/README.md) makes three NextN calls per chain. The new worker limits the search and can skip the last call. Both verify against the full vocabulary. The off control still supports lookup and periodic drafts. It is not a single-token benchmark.

## Complete worker requests

Median milliseconds from three trials after warm-up. Time includes prompt processing and token selection, not model loading. The last column compares the two NextN builds. Do not add these percentages to other test cycles.

| Request | Tokens out | NextN off | v1.9 | v1.10 | Time saved |
|---|---:|---:|---:|---:|---:|
| Python binary search | 64 | 3452 | 2395 | 2300 | 3.99% |
| Compass | 64 | 3472 | 2750 | 2731 | 0.69% |
| Numbers | 64 | 2319 | 1922 | 1907 | 0.78% |
| Arithmetic | 2 | 253 | 252 | 252 | 0.04% |
| Varied words | 48 | 2698 | 2183 | 2027 | 7.13% |
| Strict JSON | 13 | 889 | 887 | 886 | 0.10% |
| Russian | 48 | 2581 | 2869 | 2563 | 10.68% |
| Chinese | 48 | 2629 | 2969 | 2689 | 9.42% |
| C linked list | 48 | 2666 | 1953 | 1883 | 3.58% |

All 36 replies matched both controls in text, token counts and stop reason. The three gains above 5% had separate timing ranges. The Chinese request still took 2.29% longer than with NextN off. Keep the feature opt-in. Each language has only one prompt. These short, capped replies do not establish completion quality or performance for a language in general.

## Verification

The [SDK comparison](data/final.check) checked the main decoder after partial and full acceptance. The [rollover test](data/edge) checked 260 calls, draft bounds, reset and the final winner against a run without prediction. The [original](data/base.chat) and [new](data/final.chat) CLI replies matched for `/continue`, `/reset` and a repeated prompt. [Qwen](data/qwen2.replay) and [MiniCPM-V](data/mini.replay) replay reported no drift. All four [worker flows](data/flows), [sampling](data/sampling) and nine [final memory checks](data/end.post) passed.

## Repeat

Use the current script for both builds. Set `K3_NEXTN=1` for `base` and `final`. Unset it for `off`. The language off control used the v1.9 binary. The other off controls used the final binary.

```bash
for group in sustained controls languages; do
    taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/turns.py qwen2 "$group" 1024
done
```

The [data](data/) use `qwen2`, `extra` and `lang` for those groups. The [sustained trace](data/qwen2.profile.log) and [control trace](data/extra.profile.log) record `guess` followed by depth from zero, input count, token ID, best reader score, gap and microseconds. `keep` gives emitted count, committed rows including the known input, and the next token. Reader maxima do not provide a calibrated confidence score.

`half` used 16384 IDs for all predictions. `adapt` used 16384 then 8192, and skipped the last call for a gap below 2 on the second call. `gate` also stopped NextN after three consecutive drafts with no accepted prediction. The final build uses this policy. Only the predictor uses these limits. The [plan](../../../PLAN.md) records the selection criteria. Prototype traces are not runtime options.
