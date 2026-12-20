# k3-llm plan for SpacemiT K3 with 32 GiB

## v1.1 — persistent inference

**Status: Step 3 complete. The v1.1 optimization cycle is closed.** See the [measurements and limits](benchmarks/results/v1.1/README.md). The server baseline is `93d4d10`. The version number identifies this work cycle, not a published release. The tests used one model at a time on eight A100 cores. They did not start services.

- [x] 1. Measure the full local request path without a listening socket. Use the same prompts, model, projector and 4096-slot context. Warm up first. Record three trials per case. Compare repeated image pairs, new images and strict JSON. Exclude startup.
- [x] 2. Test two changes. Reuse exact image embeddings across adjacent requests with bounded memory. Test the greedy winner against the JSON grammar before filtering the full vocabulary. Fall back to the exact full search on rejection.
- [x] 3. Keep each change only if median target latency falls by at least 5% beyond the run ranges. Require identical answers, token counts and stop reasons. Reject a regression above 3% outside run variation on new images. Stop on memory errors. Run portable checks, K3 chat, decision and vision flows and the vision reference. Publish raw timings, decisions and limits. Stop the cycle.

## v0.1

**Status: Step 5 complete. The v0.1 optimization cycle is closed.** See the [test report](#step-5-test-report). The goal is a reproducible local engine. Compare each supported model class with llama.cpp. Report limits as well as gains. These tests do not establish the maximum performance of K3. Do not change Cortex or its services.

## Work sequence

- [x] 0. Build the standard and screened engines. Support A100 RVV and IME2, dense and hybrid models, MoE, decision models, vision, OCR and compact KV. MiniCPM5 G16 uses four G4 groups per KV head. At 128K, compact KV reduced state from 3.51 to 1.84 GiB. Decode increased from 1.90 to 2.35 tokens/s with a zero-filled prefix. The real chat had only 3,704 input tokens and five answers. This is not a quality test at 128K.
- [x] 1. Record the [baseline for nine models](benchmarks/README.md). Use only llama.cpp SPACEMIT0 as the reference. Do not benchmark the CPU. Use the same GGUF files, tokens, batch sizes and context. Record load time, prefill at 128 and 256 tokens, decode for 16 tokens and peak memory. For decision models, record latency and labels. For vision, record encoder time and the answer. Report the median and range of three runs after warm-up. Record unsupported cases separately.
- [x] 2. Check [accuracy and stability](benchmarks/results/v0.1/accuracy.md). Check the SDK results, replay, batch changes, reset, repeated questions, reply limits and continuation. Check memory before and after the load and after an approved restart. Never restart the board without permission. Stop the series on a memory error. Save the evidence and reject the results. Do not disable checks for speed. The cause of earlier read errors is unknown.
- [x] 3. Compare [real documents at 32K and 64K](benchmarks/results/v0.1/context.md) on Qwen3.5 2B and MiniCPM5 15B. Use the same document for FP16 and compact KV. Check facts at the start, middle and end. Correct a fact and repeat the question. Record token counts, time to first token, decode time, memory use and answers. This stage used FP16 by default. Stop at 64K because the first read takes too long. Do not impose this limit on the engine.
- [x] 4. Measure [MiniCPM5 first read time](benchmarks/results/v0.1/context.md#step-4--minicpm5-first-read-time). Select at most two problems. Each must use at least 15% of the target time or prevent the model from fitting in memory. Test at most two changes per problem. Record the hypothesis, baseline, result and decision. Reject all four changes. Keep the original kernels.
- [x] 5. Freeze v0.1. Repeat the affected comparisons and the minimum matrix on a clean build. Verify the [build and run instructions](benchmarks/README.md) on K3. Publish compatibility, recommended modes, results and limits. If a test blocks release, mark the release as blocked. Do not start another optimization cycle.

The user approved a [memory planner](benchmarks/results/v0.1/context.md#memory-budget-and-isolation) in step 3. Estimate the memory budget before loading weights. Keep a reserve for the OS. Show the models and contexts that fit. Use the same calculation for `plan` and `screened`. Keep synchronization barriers and memory checks.

We rejected the entire first 32K series. The new series used a physical address floor of 20 GiB at allocation. This does not pin pages or prove that the board is free of errors. Keep memory estimates, synthetic depth and tested document length separate.

## Minimum test matrix

| Task | Model IDs | Checks |
|---|---|---|
| Dense and hybrid | smol135, qwen2, lfm3 | check, replay, greedy, repeated chat |
| MoE | lfm8, cpm15 | replay, greedy, full SDK logits in separate runs if two copies do not fit |
| Decision | omni, d12 | check-decision with one and multiple questions |
| Vision and OCR | mini, ocr | check-vision with a fixed image and projector |
| Compact KV | qwen2, cpm15 | replay at capacity 513, positions 384, 385 and 512, step 3 |

If the arithmetic is unchanged, require a bitwise match with the reference and no drift. Replay does not replace an independent reference. Compare INT8 KV answers with FP16. Investigate each loss. Report profiles with different arithmetic separately.

## Step 5 test report

Clean build: `build/round/freeze.3IkfpE` on K3. The screened runs used a 20 GiB address floor. All nine models passed the matrix. The standard build also passed 15 SmolLM2 checks.

| Check | Result |
|---|---|
| Full FP16 logit vectors | 84 exact SDK matches plus 15 exact matches with the saved MiniCPM5 reference |
| Replay and greedy selection | 714 comparisons without drift and 119 exact selections |
| Compact KV | Both fill paths matched at all six boundary cases |
| Chat | All ten outputs matched the saved runs at reply limits of 4 and 16 tokens |
| Decision and vision | Six exact decision checks and four exact vision checks |
| Final memory checks | Nine preflight checks and four locality checks passed |

These checks establish agreement for the test inputs. They do not establish answer quality for other inputs. We did not repeat the long document runs. Step 4 did not change the engine. The [first read of a long document](benchmarks/results/v0.1/context.md) remains slow on MiniCPM5.

The user requested a local SDK copy after the matrix started. We built both engines and the reference again in `build/round/offline.W8VHJs` without network access. Both private header checksums matched the original files. The build stopped before extraction when a test archive was missing or corrupt. With the local archives, `plan qwen2 65536` reported 2,304 MiB. A two-turn screened chat returned `42` twice and reused 27 tokens. This was a short chat with a 64K allocation, not another long document test. The binaries include absolute build paths. Do not expect identical binary hashes across directories.

## Approved follow-up: KV selection

The user requested a comparison of lower KV precision after step 5. The [KV tests](benchmarks/results/v0.1/context.md#kv-mode-selection) support compact KV for long greedy chat on full-attention G16 MoE with 128-wide heads. Other models keep FP16 by default. The original step 3 results describe the earlier policy.

## Stop criteria

Accept a change only if it meets at least one condition:

- The median for the full target task improves by at least 5% beyond run variation.
- Memory use decreases by at least 10%.
- A context length that did not fit before now fits.

Reject unexplained differences, new memory errors and slowdowns above 3% beyond variation on other main tasks. Keep the existing code if the result is unclear. A kernel benchmark alone is not sufficient. Do not repeat a rejected change without new evidence.

After step 4, fix only release blockers and complete step 5. Stop v0.1 optimization after step 5. New models, workload profiles, GPU or NPU work, DDR changes and further kernel changes require a separate user decision.
