# k3-llm plan for SpacemiT K3 with 32 GiB

## v1.31–v1.37 — first reads and generation

**Status: all seven steps and the [SDK table update](README.md#k3-llm-vs-llamacpp-spacemit0) complete.** Use `962028a` on an isolated K3. Do not publish or change services. Stop on memory errors. Require at least 5% less time outside variation, no unexplained regressions over 3%, and exact results for unchanged arithmetic. Use three trials after warm-up. Separate changes in precision.

1. Profile prefill operations at 4K through 32K. Separate synthetic depth from document reads.
2. Test Flash Attention scheduling in IME2 and TCM.
3. Compare adaptive prefill batches against 128 rows.
4. Test a K3 Q4/Q6 weight layout.
5. Test a smaller draft model and include the cost of misses.
6. Save compact KV across restarts. Verify the prefix and the continuation.
7. Compare with v1.30 and SPACEMIT0. Check memory, replay and worker flows. Record results and stop.

v1.31 complete. Compact attention rose from 5.0% to 28.2% in the [split profile](benchmarks/results/v1.37/data/original.depth). Test full-tile probability packing and panel-major QK.

v1.32 complete. Reject [panel-major QK](benchmarks/results/v1.37/data/flash.depth). Less than 1% saved with identical logits.

v1.33 complete. Reject [M64](benchmarks/results/v1.37/data/adaptive.depth) at 16K and 32K. It took longer and changed logits. Keep M128.

v1.34 complete. Reject separate Q4 metadata and per-tile Q6 bit planes. The [prototype](benchmarks/results/v1.37/data/panels.greedy) needed 456 MB more and reduced TG16 from 19.09 to 18.21 tokens/s.

v1.35 complete. Reject [Qwen 0.8B drafts](benchmarks/results/v1.37/data/dual.sustained.csv). Prose saved 3.06%. Python took 1.35% longer. Test compact snapshots with the live ring and both packed planes.

v1.36 complete. Keep optional [compact snapshots](benchmarks/results/v1.37/data/compact.restart). A restart took 6.00 instead of 9.61 seconds. All 67 rows of [continuation logits](benchmarks/results/v1.37/data/exact.sha) matched after a split ring restore.

v1.37 complete. Qwen greedy TG16 reached 19.11 tokens/s against 19.09 on v1.30 and 16.05 on SPACEMIT0. The [checks](benchmarks/results/v1.37/README.md#integration-checks) cover replay, SDK logits, worker requests and memory. The five-model comparison used the v1.16 method. All final tokens matched at both lengths. Stop here.

## v1.24–v1.30 — reuse and generation

**Status: all seven steps complete.** See the [results and limits](benchmarks/results/v1.30/README.md). Compare with `d81d5ee` on an isolated K3. Use the same 5% time and 3% regression gates, three trials after warm-up, exact output for unchanged arithmetic and separate precision experiments. Stop on memory errors. Do not publish or change services.

v1.24 complete. Keep two nested checkpoints. Returning to 476 tokens after 716 saved 74% in [compact](benchmarks/results/v1.30/data/final.compact.branch.csv) and [FP16](benchmarks/results/v1.30/data/final.fp16.branch.csv). All replies matched the control.

v1.25 complete. Batched experts changed logits after rejection. Route each row separately on compact G16 MiniCPM5. [Records](benchmarks/results/v1.30/data/cpm15.selected.records.csv) took 18–19% less time. Reject LFM2 MoE: one case took 8% longer.

v1.26 complete. Reject two-row verification after a NextN miss. [Prose](benchmarks/results/v1.30/data/adaptive.sustained.csv) took 5.64% longer.

v1.27 complete. Checked [IME2](benchmarks/results/v1.30/data/ime) sparse INT4 reached 58.87 dense-equivalent TOPS. Reject four-bit activations: 13 [logit mismatches](benchmarks/results/v1.30/data/reduced.check) and less than 1% gain.

v1.28 complete. Direct probability stores took 449 instead of 439 ms. The isolated run produced [identical logits](benchmarks/results/v1.30/data/depth.sha). Reject the change.

v1.29 complete. Keep opt-in FP16 disk snapshots. [Worker restarts](benchmarks/results/v1.30/data/worker.restart) with 2026 input tokens took 4.34 instead of 7.64 s. The first save took 9.56 s. Reject corrupt or incompatible data before restoring state.

1. v1.24: keep a second checkpoint on prefix extension. Compare shorter requests and changed branches with cold runs in both KV modes.
2. v1.25: test MoE verification against single steps, then measure complete requests if exact.
3. v1.26: choose verification width from acceptance. Include misses and short controls.
4. v1.27: check IME2 INT4 and sparse support. Compare packed projection cost and accuracy.
5. v1.28: test deep attention on K3. Compare the full output.
6. v1.29: test state reuse across process restarts. Require compatible weights and settings, bounded storage and correct continuation.
7. v1.30: compare with v1.23 and SPACEMIT0. Verify the worker, replay and memory. Save results and stop.

v1.30 complete. All 46 paired replies matched. The integrated build saved 74–75% on shorter returns and 18–19% on repeated MoE records. The [fixed-input comparison](benchmarks/results/v1.30/README.md#fixed-input-comparison), 42 SDK comparisons, 408 replay checks, worker flows, sampling and memory probes passed. Stop here.

## v1.17–v1.23 — generation, memory and long input

**Status: all seven steps complete.** See the [results and limits](benchmarks/results/v1.23/README.md). Compare with `4f77c03` on one isolated K3. No publication, service or board changes. Stop on a memory error. Use the existing gates: three trials after warm-up, at least 5% less time outside variation on a target, no unrelated regression above 3% outside variation. Require exact output when arithmetic is unchanged.

1. v1.17: check PMU coverage, IPC, cache misses and DDR. Compare eight A100 readers with and without concurrent X100 traffic.
2. v1.18: test a coarse rejection level before the exact vocabulary scan. Measure candidate survival before changing the layout.
3. v1.19: verify drafts with compact KV. Keep the same attention reduction order and tile boundary as single steps. Check partial commits and ring wrap.
4. v1.20: test a model-independent predictor without NextN. Include the cost of rejected predictions.
5. v1.21: measure expert reuse in MoE batches. Test grouping on a full model.
6. v1.22: test a different softmax and packing schedule for deep prefill. Check the full output.
7. v1.23: compare with the SDK and v1.16. Check replay, worker flows, memory and results. Stop here.

v1.17 complete. [PMU](benchmarks/results/v1.23/data/pmu) on cores 8–15 gave 0.34 IPC and 34.18% L1 data load misses over the full greedy benchmark. No DDR PMU or LLC misses available. One streaming X100 reader reduced checked A100 reads from 23.25 to 19.35 GB/s. These are not DRAM counters.

v1.18: simulate the top three weight bits, upper-bound the remaining bits, then refine surviving N32 tiles exactly. Measure survival at the true winning score. Reject if even ideal panel traffic cannot justify the extra level.

v1.18 complete. Reject a third level. At the exact winning score, 57% of Qwen and 67% of MiniCPM-V tiles survived on prose. With a separate fourth bit, the ideal savings on the v1.7 whole-step panel counts are under 3%, before any extra unpacking or reads.

v1.19: assign one compact decode job per draft row and KV split. Skip groups that cross a compression boundary. Test rejected rows, full acceptance, ring wrap, prompt reuse and complete replies against compact single steps.

v1.19 complete. Compact verification matched all four commit lengths after wrap on Qwen and MiniCPM-V. Sequence time fell 33% and 29%. With NextN, Qwen Python time fell 34%. Keep the change.

v1.20: choose the longest matching suffix up to 32 tokens instead of the most recent triple. Test repeated fields with different values, prose and code without NextN.

v1.20 complete. Keep longest suffix selection. Both models saved 9–10% on repeated fields. No control lost 1%.

v1.21: count routes per active expert in a real prefill. Test more M8 groups per weight panel where the input fits in TCM.

v1.21 complete. The LFM2 8B Q8 banks used about 26 of 32 experts per 128 tokens. Grouping up to 32 rows saved 3.6% at PP256. Neither 16 nor 64 rows improved on that. Keep the existing schedule.

v1.22: separate the maxima and probability passes on complete attention tiles. Use two adjacent 128-row batches after a synthetic prefix. Check every final logit, not only the winner.

v1.22 complete. Reject the extra pass. Both variants took 437 ms for the final 128 tokens at 16384 slots. All output bytes matched.

v1.23: compare the selected worker with v1.16 on compact history, FP16 records and controls. Compare fixed greedy inputs with SPACEMIT0. Check SDK logits, replay, memory and worker flows.

v1.23 complete. All 48 request pairs and 42 SDK comparisons matched. Five replay runs, four worker flows, sampling and memory checks passed. Keep compact verification and longest suffix lookup. Stop here.

## v1.12–v1.16 — generation and context on K3

**Status: all six steps complete.** See the [results and limits](benchmarks/results/v1.16/README.md). Control: `fc2bdb4`. No publication, service or clock changes.

1. v1.12: test a draft vocabulary window based on recent token IDs and a fallback to single steps. Keep full verification. Compare code, prose and multilingual replies.
2. v1.13: inspect the lifetime of the A100 team and measure synchronization and dispatch costs. Test whether keeping work on the device removes a material cost.
3. v1.14: identify redundant writes in the decoder. Test a fused operation against the original execution path.
4. v1.15: test a weight layout for IME2. Include packing cost and memory in the decision.
5. v1.16: measure long prefill, compact KV and prefix reuse. Test a change to eliminate repeated work. Keep arithmetic changes separate.
6. After v1.16, measure the five README models again against SPACEMIT0. Replace the old table with the measured rates. Keep the historical logs.

Use at least three timed trials after warm-up. Require at least 5% less time on a full target outside variation, no unrelated regression above 3% outside variation and exact outputs for unchanged arithmetic. Reject inconclusive changes. Check logs, SDK agreement, replay, worker flows and memory before closing the cycle.

v1.12: reject the moving vocabulary window. It added 24.1% to prose. Keep the coverage gate for final validation. It saved 5.13% on the Chinese sky question. The largest slowdown on three new prompts was 1.68%. See [measurements](benchmarks/results/v1.16/data/).

v1.13: SDK 0.2.7 launches one grid for a graph and synchronizes after each operation. Compare stream creation with a retained stream. Measure barriers separately. Do not remove synchronization between dependent operations.

v1.13 complete. Retaining the stream saved [12 microseconds per launch](benchmarks/results/v1.16/data/dispatch), small against a 52 ms single step. Leave the SDK intact.

v1.14: combine adjacent Q and K rows for the GDN normalization and scale. Share the two operations, not the reduction across rows. Check logits before measuring throughput.

v1.14 complete. The first prototype assumed contiguous Q and K inputs in the state update. It failed five comparisons. Using the actual row stride in both update paths fixed the mismatch. Reject the change: TG16 moved from 19.05 to 19.09 tokens/s.

v1.15: use the existing 64 bytes of SDK padding per compact K256 tile to align high-nibble loads to 128 bytes. Keep the low bit planes separate. Check SDK agreement, startup, allocation and greedy throughput.

v1.15 complete. Reject alignment. The [aligned run](benchmarks/results/v1.16/data/aligned.greedy) gave 19.08 instead of 19.05 tokens/s. Allocations were unchanged. Single load times were 1.730 and 1.747 s.

v1.16: save the live FP16 ring tail at an intermediate batch boundary. Keep the immutable INT8 prefix in place. Compare compact follow-ups with uncached compact responses, including after ring wrap and a change to the prefix. Measure FP16 separately.

v1.16 complete. The first restore failed because an unbraced assertion captured the restore branch. The corrected worker matched every logit after ring wrap. Compact follow-up time fell from 10905 to 345 ms. Keep compact checkpoints and the v1.12 coverage rule. The latter saved 5.26% on the Chinese sky question. All 36 generation requests matched.

Step 6: repeat `reference` and `bench` at 512 slots. Report the median of three PP256 and TG16 rates after warm-up. Keep the original exclusion of token selection. Do not substitute the separate greedy comparison.

Step 6 complete. Replaced the README table with the [five measured pairs](benchmarks/results/v1.16/README.md#sdk-throughput). All final tokens matched. The SDK check, replay, worker flows, sampling and memory probes passed. Stop here.

## Integration audit — K3 optimization

**Status: Step 4 complete.** See the [clean-build comparison and limits](benchmarks/results/integration/README.md). The user approved publication of the source and results after the audit. The v1.x labels identify test cycles, not releases. The publication restrictions below describe the original test runs.

1. Check the implemented paths and earlier acceptance records. Keep the original gates: exact results where arithmetic is unchanged; a measured gain of at least 5% outside variation or at least 10% less memory; no unrelated slowdown above 3% outside variation. Keep explicit exceptions for different KV arithmetic.
2. Build the standard and screened engines. Compare the current standard engine with llama.cpp SPACEMIT0 for dense, hybrid, MoE and vision decoder workloads. Use identical forced input, context and token selection. Check decisions and image paths independently.
3. Test the retained optional paths and the remaining critical costs on the integrated build. Check actual greedy requests and the long-context verification gain including misses, not just a perfect predictor. Investigate differences before accepting conclusions.
4. Verify the final source, archives, results and memory checks. Report measured gains and limits. Do not infer absolute hardware saturation from throughput.

Step 1 complete. The [earlier cycles](benchmarks/README.md) distinguish fixed-input throughput, real replies and synthetic depth. The [board](benchmarks/results/integration/data/machine) and pinned inputs match the test configuration. Use the greedy benchmark for both engines. Its rate is total tokens divided by total time across three timed runs, not the median.

Step 2 complete. Both builds succeeded. All six decoder pairs matched at the two reported final tokens. Image and decision comparisons were exact. See the [raw results](benchmarks/results/integration/data/).

Step 3: compare the previous and current kernel with NextN on the same cached 32K text, including prediction cost. Compare prediction on and off on short inputs. Check the screened build, compact KV boundaries, SDK results, replay and worker flows.

Step 3 complete. All 32 paired replies matched. The shared tile saved 3.41–4.38% on cached 32K requests, below the 5% task target. NextN saved 33.86% on the short Python input but cost 2.33% on the Chinese input. Keep it opt-in.

Step 4 complete. The [checks](benchmarks/results/integration/README.md#checks) cover both builds, 52 SDK comparisons, five replay runs, worker flows and memory. The results do not establish hardware saturation. Stop here.

## v1.11 — long-context verification

**Status: Step 4 complete.** Keep the shared tile for D256 G4 verification. See the [results and limits](benchmarks/results/v1.11/README.md). No publication, service or board changes.

1. Compare one-row decode and four-row verification at different depths. Use the same forced continuation in a synthetic prefix. Check actual winners and position. Do not claim prompt throughput or retrieval quality.
2. Test a change to the dominant deep attention path. Preserve the SDK reduction order. Compare with the original kernel at the same depths.
3. Check the selected build against v1.10. Require identical outputs, at least 5% less time outside variation for a target and no unrelated slowdown above 3% outside variation. Use three measured trials after warm-up.
4. Check memory and correctness. Save results and limits.

Step 1 complete. At 65536 slots the [control](benchmarks/results/v1.11/data/original.depth) took 1394 ms for 16 single steps and 766 ms for four perfect M4 checks. At 512 slots the times were 838 and 394 ms. The check excludes prediction.

Step 2: D256 G4 splits M4 into two pairs. Both traverse the same KV from DRAM and transpose the same K. Test one shared 64-token tile in local A100 memory. Keep the two pairs' softmax and PV states separate. Compare with the control at four depths.

Step 2 complete. The [shared tile](benchmarks/results/v1.11/data/tile.depth) saved 6.54% at 32768 and 10.44% at 65536 on M4. Check the retained implementation with nonzero KV, split and tile edges, partial commits, and a full worker request. Keep M1 unchanged.

Step 3 complete. The first integrated run had NextN loaded. Repeat without it to match the original driver. The [matched build](benchmarks/results/v1.11/data/aligned.depth) saved 6.75% and 10.37% at 32768 and 65536. State and graph scratch were unchanged. All 42 SDK comparisons were exact. The two cached requests saved less than 0.4%. Run the worker and memory checks.

Step 4 complete. All four [worker flows](benchmarks/results/v1.11/data/flows), [sampling](benchmarks/results/v1.11/data/sampling), [Qwen](benchmarks/results/v1.11/data/qwen2.replay) and [MiniCPM-V](benchmarks/results/v1.11/data/mini.replay) replay and nine [memory probes](benchmarks/results/v1.11/data/end.post) passed. Stop here.

## v1.10 — NextN cost and coverage

**Status: Step 4 complete.** Keep adaptive prediction opt-in. See the [results and limits](benchmarks/results/v1.10/README.md). No publication, service or board changes.

1. Measure time per prediction, winning IDs and acceptance by depth. Hypothesis: late guesses spend too much time on low-yield tokens.
2. Test smaller draft vocabulary prefixes and adaptive depth. Reject changes that lose time to extra verification. Never truncate the main vocabulary.
3. Compare the selected worker with v1.9 and prediction disabled. Include controls. Keep a change only for at least 5% less target time outside variation, no unrelated slowdown above 3% outside variation and exact replies, counts and stops. Use three trials after warm-up. Exclude instrumented builds from acceptance.
4. Verify accuracy and memory. Save the measurements and decision.

Step 1 complete. The [sustained trace](benchmarks/results/v1.10/data/qwen2.profile.log) recorded 164, 112 and 68 accepted guesses in 204 chains. The [controls](benchmarks/results/v1.10/data/extra.profile.log) gave 48, 32 and 12 in 68 chains. Each call took about 4 ms. No third guess matched when the two highest reader scores on the second call differed by less than 2. This gap is a heuristic, not a probability.

Step 2: compare a 16384-ID prefix with 32768. Then use 16384 for the first guess and 8192 for later guesses. Skip the last prediction for a small second-call gap. Replace an omitted token with the known input. Check both sets of requests.

Step 2a: the 16K prefix saved 5.19% on varied words but added 1.57% on prose. Adaptive depth saved 7.07% on varied words and 3.94% on Python. Check generalization before selection. Hypothesis: consecutive misses in text with high token IDs can make prediction slower than single steps. Stop NextN after three consecutive fully rejected chains in the same answer. Compare Russian, Chinese and a separate English code task with v1.9 and ordinary decoding.

Step 2 complete. On the [language cases](benchmarks/results/v1.10/data/lang.gate.csv), adaptive prediction with the miss limit reduced Russian time by 10.60% and Chinese time by 9.36% versus v1.9. Chinese still took 2.36% longer than with NextN off. Keep prediction opt-in. Compare the production build on all nine cases.

Step 3 complete. All 36 replies matched both controls. The final build reduced varied-word time by 7.13%, Russian by 10.68% and Chinese by 9.42% versus v1.9. Check rollover, SDK, CLI state, worker flows and memory.

Step 4 complete. SDK comparison, prediction rollover, CLI continuation and reset, replay, worker flows, sampling and memory checks passed. Stop here.

## v1.9 — NextN verification width

**Status: Step 4 complete.** Keep the normalized three-token chain as an opt-in. See [results and limits](benchmarks/results/v1.9/README.md). No publication, service or board setting changes.

1. Inspect the four-row verifier. Identify work on filler tokens.
2. Test a two-row plan for NextN. Keep four rows for lookup and periodic predictions. Check both rejection and acceptance against the SDK.
3. Compare Python, prose, sequence and controls. Keep a change only for at least 5% less target time outside variation, no unrelated slowdown above 3% outside variation and exact replies, counts and stop reasons. Use three trials after warm-up.
4. Verify the selected build and save the results.

Step 1 complete. NextN supplies one prediction. M4 processes two filler rows even when the head rejects the first prediction. Q41 already supports M2. The GDN journal size depends on the input length, but the commit loop uses a fixed bound.

Step 2 complete. The [SDK check](benchmarks/results/v1.9/data/pair.check) matched every logit after accepting one or two rows in M2 and one through four rows in M4. Compare complete requests with prediction enabled on both builds.

Step 3a: M2 alone saved 4.87% on Python and 4.57% on prose. Reject this version. Instead, test whether two more NextN calls can fill unused M4 rows. The pinned SDK passes the normalized output row as `h_nextn`. Compare this with the pre-normalization input used by v1.8. Discard speculative prediction KV before the next committed batch. Check exact replies and controls.

Step 3b complete. The raw chain slowed the sequence. The normalized chain improved all three sustained cases and varied text. All replies matched. Check the uninstrumented worker, rollover, reset, SDK, CLI and memory.

Step 4 complete. The final worker saved 14.97% on Python and 10.61% on prose. All 24 replies matched. SDK comparison, rollover, reset, continuation, replay, worker flows, sampling and memory checks passed. Stop here.

## v1.8 — NextN for ordinary generation

**Status: Step 4 complete.** Keep NextN opt-in. See the [measurements and limits](benchmarks/results/v1.8/README.md). No publication, service or clock changes.

1. Test the Qwen3.5 NextN block with shifted token embeddings, pre-normalization hidden rows, separate FP16 KV and the shared greedy head. Measure prediction cost.
2. Measure first prediction accuracy on Python and prose. Compare the budget with v1.7. Check whether prompt history matters.
3. Compare complete requests with the control. Require identical text, usage and stops, three trials after warm-up, at least 5% lower median latency outside variation and no unrelated regression above 3%. Reject a failing prototype.
4. Check the retained worker, memory and results. Record limitations.

Step 1 complete. The [pilot](benchmarks/results/v1.8/data/pilot.log) ran on SPACEMIT0. One prediction took about 14 ms. Test the last prompt state alone and the complete prompt. At this cost a one-token prediction needs about 77% hits for a 5% gain under the v1.7 cost model.

Step 2 complete. Of 61 teacher-forced predictions, the last state gave 54, 40 and 34 hits on code, prose and numbers. Full history gave 55, 44 and 49.

Step 3: compare full NextN with a 32768-token draft head. Use the complete vocabulary for every verification. Keep lookup and periodic drafts ahead of NextN in the short-head test. Measure a complete request, including draft KV updates.

The short head reduced Python to 2764 ms and prose to 3073 ms. Full NextN without periodic lookup delayed the sequence. Integrate only the short head as an opt-in for compatible models. Keep a separate 256-row KV window. Test continuation, reset, window rollover, low-predictability text and strict JSON. Compare the final build with the control.

Reject immediate prediction (`final` in the logs). The two-token answer took 288 instead of 252 ms. A failed guess pays for both prediction and M4 verification. Start NextN only after four emitted tokens. Do not retain the prompt's hidden rows. Repeat both request sets.

Step 3 complete. Delayed prediction reduced Python time by 18.55% and prose time by 11.57%. All 24 replies matched. The short answer took 252 ms in both builds.

Step 4 complete. The 256-row rollover, CLI continuation and reset, worker flows, replay, default greedy selection and memory checks passed. The screened source passed a syntax check only. Stop here.

## v1.7 — weight traffic during decode

**Status: Step 4 complete.** Keep local v1.6. See the [results and limits](benchmarks/results/v1.7/README.md). No service or clock changes.

1. Count loaded matrix panel sizes and exact vocabulary refinements. Measure projection time on ordinary generated tokens. Separate logical panel bytes from physical memory traffic.
2. Test an exact change to the main decode path based on the counters. Compare greedy output and complete requests on Qwen and MiniCPM-V.
3. Compare the demand for weight reads with measured board rates. Identify the limits of the comparison. Do not claim hardware saturation from logical bytes.
4. Check the selected configuration and save timings, failures, correctness and memory results.

Use three trials after warm-up for acceptance. Require at least 5% less target time outside variation and no unrelated regression above 3% outside variation. Keep exact replies, token counts and stop reasons. Never use probe timings to accept an optimization.

Step 1 complete. The [counters](benchmarks/results/v1.7/data/) give about 1000 MB of body panels and 291 MB of head reads per Qwen step. MiniCPM-V uses 346 and 147 MB. The vocabulary sweep takes about 11 and 5.5 ms respectively. Most exact refinements occurred on lane 0.

Step 2a: stagger the start of the four Q4 streams by one or two N32 tiles per reader. The first tile addresses often differ by a power-of-two multiple of the panel size. Check whether different address phases help. Keep the original contiguous token ranges for tie resolution.

Step 2a complete. Reject both shifts. After 256 input tokens, MiniCPM-V gave 45.27, 45.29 and 45.08 tokens/s. Qwen gave 19.31, 19.25 and 19.27 tokens/s.

Step 2b: distribute groups of 32 vocabulary tiles round-robin. This spreads exact refinements among readers without a shared queue. Restore first-ID tie order before the result leaves the kernel. Compare complete Python, prose and sequence requests.

Step 2b complete. Reject the striped vocabulary. All replies matched. The largest gain was 0.59%.

Step 3: compare the logical projection demand with checked reads. Measure how much time remains for a predictor that amortizes weight traffic across several committed tokens. Use the same greedy continuation and force rejection after one, two or three committed rows, then accept four. Exclude draft construction from the timing to measure the available time, not an actual speedup.

Step 3 complete. Logical panel rates were about 25 and 22 GB/s. A perfect second token leaves 22.19 ms per pair for prediction on Qwen and 4.93 ms on MiniCPM-V at the 5% target. These are budgets, not achieved gains.

Step 4 complete. All 24 paired requests matched. Verification positions and winners matched. Replay reported zero drift in 204 checks. All nine final memory checks passed. Stop here.

## v1.6 — sustained greedy generation

**Status: Step 4 complete.** See the [results and limits](benchmarks/results/v1.6/README.md). The control was `6686560`. No services or board settings changed.

1. Profile greedy generation on Python, prose and regular sequences. Count accepted draft tokens. Compare the cost of single steps and four-row verification. Hypothesis: short repeated patterns go unused, but incorrect drafts cost more than single steps.
2. Test an exact predictor for new text. Compare full replies, usage and stop reasons against the control. Do not change sampling or JSON.
3. Test an independent execution change based on the profile. Compare the whole request, not just a kernel.
4. Check accepted changes together with unrelated controls, replay, worker flows and memory. Record negative results and limits.

Run steps in sequence without approval pauses. Use at least three measured trials after warm-up. Require a 5% latency reduction outside variation on a target and no unrelated slowdown above 3% outside variation. Require exact greedy results. Do not use instrumented timings for acceptance.

Step 1 complete. In the [MiniCPM-V profile](benchmarks/results/v1.6/data/mini.probe.log), 760 single steps averaged 22.24 ms. Eight verification calls averaged 36.29 ms. None accepted an extra token. The 64-token sequence had a clear period but no constant three-token continuation.

Step 2: extrapolate a short periodic sequence only after three consistent periods. Token IDs are hints, never model results. Verify the draft before use. Compare Python, prose and sequences on both models.

Step 2 complete. Keep verified periodic drafts. The sequence fell from 3492 to 2323 ms on Qwen and from 1508 to 1064 ms on MiniCPM-V. The Python and prose medians changed by less than 0.1%.

Step 3: after the first accepted prediction, scan each upper-bound weight tile for the remaining three rows together. Keep per-row bounds in A100 TCM. Test whether local tile reuse saves enough time to offset wasted work after a partial rejection. Compare with step 2.

Step 3a complete. Reject the shared upper-bound scan. It saved 2.0% on Qwen and 2.3% on MiniCPM-V relative to step 2. The A100 has a 32 KiB data cache and a shared 1 MiB L2 per four cores. The Qwen compact high tile alone is 37,376 bytes.

Step 3b: target ordinary decode independently of draft acceptance. Use the A100 Zicbop extension to prefetch consecutive 608-byte Q4 panels in the single-row IME2 loop. Compare two lead distances with the default on forced greedy decode. Only test complete requests if the kernel improves throughput.

Step 3b complete. Reject both prefetch distances. After 256 tokens, Qwen fell from 19.27 to 19.09 and 19.03 tokens/s. MiniCPM-V fell from 45.23 to 44.22 and 43.96 tokens/s. The remote command timed out after five complete runs. Run six and the memory check completed separately.

Step 4: check the retained worker against single-step generation with no drafts. Include continuation, reset, period and vocabulary boundaries, exact replay and ordinary worker tests.

Step 4 complete. All 24 replies matched single-step generation. CLI continuation and reset, period boundaries, replay, flows, sampling and memory checks passed. Keep only the periodic draft change. Ordinary Python and prose generation still need a different approach.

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
