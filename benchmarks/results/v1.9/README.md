# v1.9 — three NextN predictions per verification

Compare the [v1.8 worker](../v1.8/README.md) with the local build on one 32 GiB K3. Both use `K3_NEXTN=1`, `qwen2` (Qwen3.5 2B), FP16 KV, eight A100 workers, SDK 0.2.7 and SPINE 0.7.5. This is not a comparison with llama.cpp or with prediction disabled.

## Complete requests

Run from the project root for each build. Use the same model file. Each script starts one worker without an HTTP listener. Trial 0 is warm-up. The table gives the median of trials 1–3 in milliseconds. Time includes the prompt and token selection, not model load. The 64-token requests reached the reply limit. They do not measure task completion or steady decode alone.

```bash
for group in sustained controls; do
    K3_NEXTN=1 taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/turns.py qwen2 "$group" 1024
done
```

| Request | Output tokens | v1.8 | v1.9 | Time saved |
|---|---:|---:|---:|---:|
| Python binary search | 64 | 2816 | 2395 | 14.97% |
| Compass explanation | 64 | 3074 | 2748 | 10.61% |
| Number sequence | 64 | 2206 | 1923 | 12.81% |
| Multilingual words | 48 | 2442 | 2185 | 10.55% |
| Arithmetic | 2 | 253 | 252 | 0.12% |
| Strict JSON | 13 | 886 | 887 | −0.12% |

All 24 replies matched in content, usage and stop reason. Timed ranges did not overlap for the first four requests. See the sustained [control](data/qwen2.base.csv) and [final](data/qwen2.final.csv) runs and the additional [control](data/extra.base.csv) and [final](data/extra.final.csv) runs.

## Why keep four rows?

The [two-row verifier](data/qwen2.pair.csv) removed the two filler rows. It matched the [SDK](data/pair.check) but saved only 4.87% on Python and 4.57% on prose. Neither passed the 5% gate. A [three-token chain before normalization](data/qwen2.raw.csv) improved code and prose but slowed the sequence. The pinned Qwen3.5 graph exports `h_nextn` after output normalization. Use that row for the first prediction and the normalized NextN output for each subsequent prediction. The [diagnostic run](data/qwen2.norm.log) logs output position, committed rows and prediction history. Only the uninstrumented build counts for acceptance.

The verifier checks all three predictions against the full vocabulary. Only the matching prefix advances the main state. The predictor reserves two temporary KV rows and replaces them with verified history on the next call. A poor prediction can still waste all three calls. Keep the option off by default. The [raw results](data/) include temporary experiments, not additional runtime modes.

## Checks

The [SDK comparison](data/final.check) checked the main decoder after partial and full acceptance. The temporary [rollover test](data/edge) made 260 three-token predictions with one committed input per call. After the window restarted, the prediction frontier was 6 and the main position was 292. The final winner matched a run without predictions. Reset removed the previous output.

The [control CLI](data/base.chat) and [final CLI](data/final.chat) produced identical bytes for a 17-token limit, `/continue`, `/reset` and a repeated request. The context capacity was 65536, not the prompt length. Replay reported zero drift on [Qwen](data/qwen2.replay) and [MiniCPM-V](data/mini.replay). All four [worker flows](data/flows), [sampling](data/sampling) and nine [final memory probes](data/end.post) passed. These tests do not establish a gain for other models or long prompts.
