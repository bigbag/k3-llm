# v1.1 persistent inference on SpacemiT K3

Compare the [server baseline](https://github.com/bigbag/k3-llm/commit/93d4d100b91c481487f305bf9bc19d3858f3515a) with the optimized worker. This is not a comparison with llama.cpp. Keep both changes. All nine measured answers, input and output token counts and stop reasons matched. See [baseline.csv](baseline.csv) and [trial.csv](trial.csv). The answer column contains a JSON string.

| Request | Baseline ms, median (range) | Trial ms, median (range) | Latency change |
|---|---:|---:|---:|
| One new image | 1146 (1144–1152) | 1149 (1144–1154) | +0.23% |
| Two images, one shared with the last request | 2233 (2233–2370) | 1356 (1352–1489) | −39.29% |
| One image, strict scene JSON, cache off | 6302 (6291–6328) | 2142 (2133–2156) | −66.00% |

The first change reuses image embeddings only on an explicit cache request. The worker keeps two entries of up to 1 MiB each, keyed by the MTMD file digest. It applies the current image positions on every request. Each measured pair had one hit. The second change checks the maximum logit against the grammar. If the grammar permits this token, it must also win the full constrained search. Otherwise, the sampler still checks all tokens. The JSON case bypasses the image cache. The pair case does not use a grammar. The new-image ranges overlap.

## Limits

This test measures latency, not visual accuracy. MiniCPM-V reversed the two colors in the first two measured pairs and added unwanted text to the last answer. A separate two-image run with the SDK reference encoder and decoder returned blue then green for green then blue. It also reversed the opposite input. Do not infer event order from these answers. Keep the frame timestamps. The SDK also reported a projector `CONCAT` operation without SPACEMIT0 support. These results do not establish the speed of the entire capture pipeline or other models.

## Repeat

Board: 32 GiB, Bianbu 4.0.9, Linux 6.18.3-generic, GCC 15.2.0, SDK 0.2.7, SPINE 0.7.5. The userspace governor reported 2 GHz on X100 and 1.8 GHz on A100. Use the standard build, eight A100 workers with default checks, `mini` Q4_K_M and the matching Q8 projector. The window is 4096 tokens. Use the same [driver](../../scripts/server.py) for both checkouts. Save it outside the checkout as `$driver` before you change revisions. Set `K3_MODELS` to the same absolute model directory for both runs. From each checkout root:

```bash
./k3.sh build
./k3.sh verify mini
taskset -c 0-7 uv run --offline --no-project python "$driver" > requests.csv
LD_LIBRARY_PATH="$PWD/build/sdk/spine-runtime.riscv64.0.7.5/lib" taskset -c 0-7 build/a100 preflight
```

Run the baseline first. Use separate output files. Stop on memory errors. All nine post-run probes passed for each build. The driver uses one worker per build and calls the HTTP application directly. It includes JSON parsing, image staging, tokenization, inference and response construction. It excludes model load, socket I/O and client preparation. Each case has one unrecorded warm-up and three measurements. The color images are generated locally. The JSON case uses the [clock](../../inputs/clk1902.png). The trials use different color pairs and can generate different numbers of tokens. Compare corresponding rows, not just the medians.

`make test-k3` passed chat, decisions and vision, including a cached pair against uncached output. `check-vision mini` matched all 248094 logits at both the prompt and first decode step on the clock. That check shares image embeddings with the reference. It is not an independent check of the projector.
