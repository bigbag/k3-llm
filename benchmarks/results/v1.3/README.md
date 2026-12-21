# v1.3 — K3 execution paths

This local cycle compares the v1.2 worker with the final worker on one 32 GiB K3. Use the standard build, eight A100 workers, host cores 0–7, SDK 0.2.7 and SPINE 0.7.5. See the [plan](../../../PLAN.md) and [raw results](data/). No service was started. The rejected kernel variants and the instrumentation were temporary builds. Their logs are measurements, not build recipes.

## Worker requests

Keep the extended draft search. Qwen3.5 2B can reuse text farther back in the request. It still verifies each prediction. An extra matching token is required outside the recent window. Two distant drafts with no accepted prediction disable the extension for the rest of that generation call. This does not enable NextN. The worker does not retain the pre-norm hidden state and separate attention cache that the NextN graph needs.

Median milliseconds after warm-up, three trials. Compare [v1.2](data/base.draft.csv), [prototype](data/opt.draft.csv) and [final](data/final.draft.csv). All 20 final responses including warm-up matched the control in text, token counts and stop reason.

| Request | v1.2 | Final |
|---|---:|---:|
| Copy a distant notice | 3550 | 2327 |
| Unrelated question after the same document | 2285 | 2287 |
| Copy recent text | 1266 | 1267 |
| Ordinary generation | 1393 | 1395 |
| Strict JSON | 1052 | 1053 |

The distant request had 373 input tokens. Both replies hit the 48-token limit and continued past the requested notice. This measures latency, not instruction accuracy. The final range was 2327–2328 ms versus 3548–3592 ms. This is not a general decode speedup or an 8192-token performance test.

## Forced tokens

Qwen3.5 2B, FP16 KV, context 512. Rates are tokens per second over three runs after warm-up. PP256 reads 256 tokens. TG16 appends 16 fixed tokens. Greedy TG16 also selects a winner at each step. It does not use draft lookup. The reference is the pinned llama.cpp SPACEMIT0 backend, not upstream CPU code.

| Build | PP256 | TG16 | Greedy TG16 |
|---|---:|---:|---:|
| [SDK](data/sdk.reference) | 233.15 | 16.14 | [16.00](data/sdk.reference-greedy) |
| [v1.2](data/base.bench) | 363.16 | 17.76 | [19.09](data/base.bench-greedy) |
| [Final](data/final.bench) | 361.20 | 17.72 | [19.11](data/final.bench-greedy) |

Each build passed 68 greedy checks against its own full logits. Replay had no drift. This does not establish identical logits across engines. The [four worker flows](data/final.flows) and [nine final memory probes](data/final.post) passed.

## Rejected changes

- [DMA](data/dma): the allocation succeeded at 4 MiB. Direct reads, serial DMA and double buffering reached 20.09, 10.36 and 10.21 GB/s respectively on a checked vector sum. This is not model bandwidth. DMA requires suitable MMZ addresses. The worker uses host pages for weights.
- Dense projections: [three readers](data/qwen2.r3.bench) and [16-panel Q4 runs](data/qwen2.c16.bench) gave 17.22 and 17.73 TG16 versus [17.78](data/qwen2.control.bench). Greedy rates were 18.97 and 19.14 versus 19.17. Final full-logit vectors matched.
- MoE: two teams of four reduced TG16 from 23.59 to 23.51 on [LFM2](data/lfm8.teams.bench) and from 14.15 to 14.04 on [MiniCPM5](data/cpm15.teams.bench). Final vectors matched the original schedule.
- KV: the 4047-token follow-up reused 3968 tokens. [Four workers](data/kv.4.log) spent about 2.7 ms restoring keys. [Retaining tiles](data/kv.4keep.csv) reduced total time from 519 to 512 ms. [Eight workers](data/kv.8.csv) needed 352 ms and did not pack keys. Cold and cached answers matched. This test does not cover 64K.
- MiniCPM-V: [four rows per PV group](data/pv4.csv) versus [six with a four-row tail](data/visual.csv) gave 1150 ms in both cases for a new image. Embeddings matched byte for byte. Both builds wrote embeddings outside the encoder timer but inside the request timer.
- [Cluster overlap](data/overlap.csv): run one uncached image request while the host parses and validates another request with an uncompressed 1920 × 1080 PNG. Median combined time was 1183 ms serial and 1181 ms concurrent. The vision call took 1146 and 1159 ms respectively. The second image was decoded from base64, not run through the model. The server already does this work before the worker lock.

## Repeat the retained workloads

Run from each checkout after building and installing the same models. Use the current benchmark scripts for both builds. Exclude trial 0. Run one command at a time.

```bash
taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/turns.py qwen2 draft 2048
taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/turns.py qwen2 restore 8192
taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/server.py
taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/overlap.py
for mode in bench bench-greedy reference reference-greedy; do
    taskset -c 0-7 ./k3.sh "$mode" qwen2 512
done
```
