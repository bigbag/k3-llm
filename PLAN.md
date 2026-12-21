# k3-llm plan for SpacemiT K3 with 32 GiB

## v1.5 — unconstrained generation

**Status: Step 4 complete. The local v1.5 cycle is closed.** See the [results and limits](benchmarks/results/v1.5/README.md). The control was the local v1.4 worker. Do not publish, change board settings or start services.

1. Measure graph construction and warm worker latency on Qwen and MiniCPM-V. Hypothesis: short prompts spend material time on full vocabulary output and rebuilding plans when the input shape changes.
2. Test exact greedy prompt selection and graph reuse. Check short replies, ordinary text and cache hits.
3. Measure steady decode separately. Test an A100 schedule based on the measured bottleneck. Do not trade accuracy for speed.
4. Check the combined changes, memory, worker flows, logits and controls. Save accepted and rejected results and stop.

Record the hypothesis before each test. Exclude warm-up and use at least three trials. Require at least 5% lower target latency outside variation, no unrelated slowdown above 3% outside variation, exact choices and unchanged replies, counts and stops. Do not use instrumented times for acceptance.

Step 1 complete. The [profile](benchmarks/results/v1.5/data/) shows about 6.5 ms per new prompt graph. MiniCPM-V took 90 ms for a short answer and 98 ms after a shape change.

Step 2: use the existing exact greedy path on the final text batch without a grammar. Then test a second short graph for alternating shapes. Do not retain a second large prompt graph.

Step 2 complete. Keep both changes. Short MiniCPM-V replies took 83.5 instead of 89.6 ms. After a shape change the combined gain was 14.7% on MiniCPM-V and 7.4% on Qwen. Ordinary responses improved by less than 3%.

Step 3: compare four and six A100 readers for greedy vocabulary bounds. The memory probe favors four readers, but more readers can hide arithmetic. Switch the compact and dense reader counts for selection only. Compare forced TG16 and exact choices.

Step 3 complete. Reject the reader change. After 256 tokens, Qwen fell from 19.22 to 18.21 tokens/s. MiniCPM-V fell from 45.13 to 44.64 tokens/s. All choices matched.

Step 4: compare alternating prompts, cache hits, batch and bucket boundaries with full output. Check replay, JSON, worker flows, scratch and memory. The cached graphs must not change the sequence state.

Step 4 complete. All 39 prompt checks and 48 recovered vectors matched. Worker flows, sampling and memory checks passed. Keep the two worker changes and the original A100 reader counts. Stop here.

## v1.4 — output selection on K3

**Status: Step 4 complete. The local v1.4 cycle is closed.** See the [results and limits](benchmarks/results/v1.4/README.md). The control was `af3cdf4`. Do not publish, start services or change board settings.

1. Measure time in the A100 vocabulary projection and X100 grammar selection separately. Hypothesis: rare full scans dominate JSON selection. Count rejected probes and record the rank of each fallback winner.
2. Test exact selection on Qwen and MiniCPM-V. Include a control where the first choice is valid and a case that rejects common tokens.
3. Test a projection change on the A100 cluster. Compare the complete model, not only the head.
4. Verify the combined worker, outputs, performance and memory. Record rejected paths and stop.

Record each hypothesis before the test. Use three measured trials after warm-up. Keep a change only with at least 5% lower target latency outside variation, no unrelated regression above 3% outside variation and unchanged replies, counts and stops. For kernel changes compare logits or exact greedy winners. Do not time instrumented builds for acceptance.

Step 1 complete. [Qwen](benchmarks/results/v1.4/data/qwen2.prof.log) and [MiniCPM-V](benchmarks/results/v1.4/data/mini.prof.log) rejected the top 50 once each. The SDK took 141 and 145 ms to filter the full vocabulary. Winners ranked 108 and 288. The split graph took 15.3 and 9.8 ms per full head. These are separate measurements.

Step 2: after a top-50 miss, partition the full array at 1024 and check that group in score and token order. Restore vocabulary order on a second miss. Check ties and the fallback with the SDK grammar. Compare complete worker replies with the original build.

Step 2 complete. Keep the wider probe. Conflict latency fell from 927 to 809 ms on [Qwen](benchmarks/results/v1.4/data/qwen2.wide.csv) and from 522 to 398 ms on [MiniCPM-V](benchmarks/results/v1.4/data/mini.wide.csv). Both vocabularies passed tied-score tests at ranks 1, 50, 51, 108, 288, 1024, 1025 and 2049.

Step 3: use the A100 split head to find the exact greedy token during constrained decode. If the grammar rejects it, run only the full projection on the saved normalized row. Do not advance KV twice. Compare guided and conflicting requests against step 2. Reject a regression on either model.

Step 3 complete. Guided JSON fell from 454 to 411 ms on [Qwen](benchmarks/results/v1.4/data/qwen2.final.csv) and from 229 to 192 ms on [MiniCPM-V](benchmarks/results/v1.4/data/mini.final.csv). No control regressed. Check the complete logit vectors before final acceptance.

Step 4: compare recovered logits with full decode after every single-token step in replay. Check split and ordinary projections, constrained image requests, grammar boundaries, sampling, worker flows and memory. Compare image requests with `af3cdf4`.

Step 4 complete. All 64 recovered logit vectors matched full decode. Image JSON latency fell by 6.9%. All four worker flows, sampling, grammar boundaries and memory checks passed. Keep both changes. Stop here.

## v1.3 — K3 execution paths

**Status: Step 8 complete. The local v1.3 cycle is closed.** See the [measurements and limits](benchmarks/results/v1.3/README.md). Keep only the extended draft lookup. The local v1.2 worker was the control. Do not publish, start services or change board settings.

1. Compare direct RVV reads, serial DMA and double buffering. Check address restrictions.
2. Test dense projection scheduling and measure the greedy head separately from full logits.
3. Test MoE scheduling on routed weights. Check a second model before changing the default.
4. Check MTP compatibility and measure draft selection on repeated and ordinary text.
5. Measure the cost of restoring packed keys and test a long follow-up.
6. Test a dominant vision operation and measure complete requests.
7. Measure X100 work in parallel with A100 work. Check contention.
8. Compare with v1.2 and the pinned llama.cpp SPACEMIT0. Check the combined worker. Record limits and stop.

Record the hypothesis before each step. Reject unsupported paths and changes that fail a short test. For acceptance, require at least three timed trials after warm-up, at least 5% lower target latency outside variation, no unrelated slowdown above 3% outside variation and unchanged results. Compare logits for retained kernels and answers, counts and stops for generation. Do not infer model speed from a microbenchmark.

Step 1: test whether DMA can hide transfer time during a vector checksum. SPINE 0.7.5 requires MMZ and local TCM, not ordinary heap buffers. Do not send model pointers to DMA.

Step 1 complete. [MMZ](benchmarks/results/v1.3/data/dma) succeeded at 4 MiB after larger allocations failed. Direct reads, serial DMA and double buffering gave 20.09, 10.36 and 10.21 GB/s. Reject staging. The SDK uses host pages for model weights.

Step 2: test three readers instead of four for dense streams, then longer Q4 gate and up runs. Measure Qwen PP256 and TG16 with full logits and greedy selection. Compare final vectors and all greedy choices.

Step 2 complete. Reject both schedules. Full TG16 was 17.78, 17.22 and 17.73 tokens/s for control, three readers and 16-panel Q4 runs. Greedy gave 19.17, 18.97 and 19.14. The output vectors matched.

Step 3: split even single-token Q4_K routes into two teams of four. Keep SDK barriers uniform. Compare TG16 and final logits with the original eight-way N split on LFM2 MoE and MiniCPM5.

Step 3 complete. Reject two teams. LFM2 (four routes) fell from 23.59 to 23.51 tokens/s. MiniCPM5 (16 routes) fell from 14.15 to 14.04. Final vectors matched.

Step 4: check the NextN graph contract against the Qwen worker. Test a four-token match beyond the recent 256 tokens. Limit the search to 8192 tokens and stop distant lookup after two misses on verification. Compare distant and local copy, ordinary answers and JSON with v1.2.

Step 4: keep adaptive lookup. Distant copy fell from 3550 to 2325 ms with the same 48-token truncated answer. Qwen2 has one NextN layer. The SDK graph needs the hidden state before the final norm and a separate attention cache. The worker skips that layer and returns only logits or winners. MTP is not a drop-in draft source. No MTP speed claim.

Step 5: Qwen2 G4 D256 bypasses key packing with eight workers. Measure restore time on a real follow-up with eight and four workers. In the four-worker case, test retaining complete FP16 tiles before the checkpoint. Let the SDK fallback restore them when necessary.

Step 5 complete. Reject tile retention. At 4047 tokens, four workers took 519 ms to answer, or 512 ms with retention. Eight workers took 352 ms without packed keys.

Step 6: test four rows per PV group instead of six to reduce register pressure on D72. Compare embeddings and complete MiniCPM-V requests with the original schedule.

Step 6 complete. Reject PV4. Embeddings matched, but new frames took 1150 ms in both builds.

Step 7: measure whether X100 can prepare a second large inline PNG during A100 vision inference. Compare serial and concurrent work. Check the first reply and the decoded bytes. The server already validates requests before the worker lock.

Step 7 complete. Preparing the next PNG in parallel reduced median total time from 1183 to 1181 ms. Keep the current server.

Step 8: confirm the distant copy gain in the final worker against v1.2. Expect no change in forced decode. Compare Qwen with the pinned SDK on the same forced tokens. Check worker flows and memory.

Step 8 complete. The final worker reduced distant copy time by 34.5%. The other request medians changed by less than 1%. Forced decode stayed near 17.7 tokens/s versus 16.14 for the SDK. All four worker flows and nine final memory probes passed. Stop here.

## v1.2 — use the K3 efficiently

**Status: Step 5 complete. The local v1.2 cycle is closed.** See the [results and limits](benchmarks/results/v1.2/README.md). Start from `82fd37b`. Work locally and in an isolated K3 directory. Do not publish, change services or adjust board settings. Use uv for Python. Run one board workload at a time.

1. Profile the baseline. Compare checked memory reads, local scratch traffic, operation groups and unsplit decode. Separate instrumentation cost from request time. Use the pinned SPACEMIT0 reference.
2. Plan and test exact text continuation in the worker. Compare a complete conversation with cold requests. Check changes to history and request isolation.
3. Plan and test generation changes. Measure prompt lookup on repetitive and ordinary text and grammar selection on strict JSON. Keep only changes with a measured benefit.
4. Use the profile to select hardware changes. Test the dominant costs first. Compare complete workloads, not just isolated instructions.
5. Check the retained changes together. Record raw results, failed trials and remaining limits. Stop after this review.

Before each step, record its hypothesis and controls. For a speed change, require at least 5% lower median target latency outside run variation after warm-up. Use at least three trials. Reject an unrelated slowdown above 3% outside variation. Compare answers, token counts and stops. Check logits for kernel changes. Do not trade accuracy for speed. Stop on memory errors. A speed target is not evidence of hardware saturation.

Step 1 hypothesis: decode time depends on weight traffic and synchronization. Use short profiles for Qwen3.5, LFM3, LFM2 MoE, MiniCPM5 and MiniCPM-V. Measure scaling on a representative model. Do not infer DRAM bandwidth from model file size.

Step 1 complete. See [raw profiles and rates](benchmarks/results/v1.2/data/). Qwen decode scaled poorly from four to eight workers. Prefill scaled well.

Step 2 hypothesis: a checkpoint at the last complete intermediate M128 batch avoids most repeated prefill without changing batch arithmetic. Compare warm and cold follow-ups, edits, short requests and a disabled cache. Only reuse exact token prefixes. Exclude destructive KV formats.

Step 2 complete. Keep the checkpoint. With 384 cached tokens, median follow-up time fell from 1322 to 282 ms on [Qwen](benchmarks/results/v1.2/data/qwen2.prefix.csv) and from 1278 to 548 ms on [LFM3](benchmarks/results/v1.2/data/lfm3.prefix.csv). LFM3 hit the eight-token cap; this is not a quality result.

Step 3 hypothesis: use the existing verified draft on repeated text. On a grammar rejection, try exact high scores in order before the full scan. Compare copied prose, ordinary generation and a constrained object with the [control](benchmarks/results/v1.2/data/gen.base.csv). Check MiniCPM-V scene JSON separately.

Step 3 complete. Keep both changes. [Text](benchmarks/results/v1.2/data/gen.opt.csv) and [vision](benchmarks/results/v1.2/data/vision.opt.csv) returned the same answers, usage and stops as the controls. Copy time fell from 2274 to 1269 ms. JSON fell from 1552 to 1057 ms for Qwen and from 2145 to 1787 ms for MiniCPM-V.

Step 4 hypothesis: fewer simultaneous weight streams can improve decode. Check four versus eight workers for routed LFM2. Test six instead of four readers inside large dense FFN projections while retaining all eight for prefill. Use the same forced tokens, compare complete PP256 and TG16 and reject small gains. Do not modify SDK synchronization.

Step 4 results so far: reject the four-worker MoE configuration and the six-reader FFN change. Both reduced decode throughput. Next, profile the MiniCPM-V encoder with the MTMD callback. Check the cost of the unsupported CONCAT before changing dispatch. Select a dominant operation only. Compare new image requests and verify the output.

The [split encoder](benchmarks/results/v1.2/data/encoder) spent 426 ms on projections, 294 ms on custom attention and 2.5 ms on CONCAT. Test K32-aligned slices for large Q8 projections. Keep all local M8 tiles in scratch for each slice to avoid streaming the same weights for each batch. Compare the complete new-image request against step 3.

Step 4 complete. Reject [K slicing](benchmarks/results/v1.2/data/vision.slice.csv). The median time for a new image was 1144 ms instead of 1142 ms. No hardware change met the threshold.

Step 5 hypothesis: all three worker changes can run together without changing answers or stops. Test the portable checks, K3 flows, warm and cold follow-ups, sampling and the SDK vision comparison. Check memory after the runs.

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
