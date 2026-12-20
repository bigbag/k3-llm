# Step 3 — Long context on K3

## Accepted series with a 20 GiB isolation boundary

K3 run: `build/round/isolated.RcTWyB`. See the [measurements](context.csv) and [all answers](answers.csv). The `build/round/` paths in this report are historical board paths, not files in this release. The series used eight processes. Each process had a placement check and nine clean probes before and after the run. The first value is for FP16. The second is for compact. Times are in seconds, with one run per mode. RSS includes temporary pages used during screening, in addition to state and weights.

| Model | Input tokens | Time to first token | Next six turns | Exact answers |
|---|---:|---:|---:|---:|
| Qwen3.5 2B | 32176 | 103.6 → 102.0 | 3.84 → 2.01 | 7 → 7 |
| Qwen3.5 2B | 64970 | 241.6 → 241.1 | 6.25 → 2.55 | 7 → 7 |
| MiniCPM5 15B | 31243 | 401.3 → 401.8 | 25.98 → 7.57 | 6 → 6 |
| MiniCPM5 15B | 63171 | 1246.9 → 1254.4 | 50.73 → 13.39 | 5 → 5 |

In each pair, the text of all seven answers was identical. At 32K, MiniCPM5 first listed names instead of colors. It then named each color correctly in a separate answer. At 64K, both lists had the correct colors and order, but extra labels broke the required format. The correction and repeat passed. One document does not prove that the modes are equivalent. We kept FP16 for this step. The test stopped at 64K because of the time to read the document. The 128K results cover memory estimates and synthetic decode only. They do not cover a real document.

## KV mode selection

After step 5, we tested four KV formats on eight A100 workers. See the [312 recorded answers](kv-policy.csv). The original input files and logs were in `build/round/kvtest.LzpVc8` on K3. They are not in this release. The tests used screened memory with a 20 GiB floor and a 2 GiB system reserve. One allocation stopped before inference because too few pages were free. We released cached model files and kept both limits. Each completed run passed nine admission checks and nine checks after inference.

Each model and mode had four documents with six turns each. The documents contained routes, code, sensor data and delivery records. We checked four facts, a correction and a repeated question. The window was 8192 tokens. The first prompts had 1048 to 4000 tokens. All modes passed all 24 checks per model. The table gives total time in seconds for the 20 later turns, not the initial prompts. State excludes weights and scratch memory.

| Model | FP16 state, MiB | Compact state, MiB | FP16 time | Compact time |
|---|---:|---:|---:|---:|
| Qwen3.5 2B | 117.6 | 73.9 | 6.903 | 6.329 |
| MiniCPM5 15B | 231.9 | 126.8 | 13.459 | 9.659 |

The second test used a 65536-token window and short prompts. It included three identical copy requests, ordered lists, sums, comparisons and questions with missing data. We ignored spaces after commas in numeric lists. All other checks required exact text after trimming outer spaces. A wrong format counted as a failure.

| Model | FP16 | Compact | K8/V4 | K4/V4 |
|---|---:|---:|---:|---:|
| Qwen3.5 2B | 9/15 | 11/15 | 9/15 | 9/15 |
| MiniCPM5 15B | 10/15 | 10/15 | 11/15 | 11/15 |

Compact kept every correct FP16 answer. MiniCPM5 returned identical text in both modes. On Qwen, the median time to copy 39 tokens increased from 1.252 to 2.232 s. This test ended before the first INT8 tile. Compact disables draft verification even for short prompts. MoE does not use draft verification. MiniCPM5 took 3.047 and 3.051 s. Keep FP16 for Qwen by default. Use compact for long document follow-ups if copy speed is not important.

Select compact for greedy chat and memory estimates on the tested full-attention G16 MoE geometry from 8192 positions. This is the smallest window in the document comparison. It is not a measured crossover. Use `K3_KV8=fp16` for the original behavior. The [context script](../../scripts/context.py) sets each measured mode explicitly.

The INT4 tests used signed levels from -7 to 7 in byte storage. They tested rounding, not packed memory or speed. Both variants lost two correct Qwen answers relative to compact. Do not enable them by default.

An isolated IME2 `smt.vmadot` test used synthetic operands. It matched all 4096 scalar integer results for QK and all 4096 for PV. Quantizing the second operand introduced relative L2 errors of 0.005827 and 0.008656 against floating-point products. This is not an end-to-end accuracy or throughput measurement. Keep the existing attention kernels.

## Step 4 — MiniCPM5 first-read time

At 63,171 tokens, FP16 took 1246.9 s for the first read, excluding load time. Compact reduced the size of the state but did not reduce the work for full attention. Each of the 32 query heads in all 28 layers attends to the growing prefix. Two KV heads reduce storage, not the number of dot products. When the length doubles, the number of visible pairs increases by approximately four times. The work for projections and MoE is still linear in the length.

The control used the same M128 with a zero-filled prefix. It ran the full model with logits, FP16, and a window of 65536. Each prefix length had one warm-up and three measurements. The table gives medians in seconds for K3 run `build/round/prefill.GyS8MB`. At 62976 tokens, the batch took 3.67 s longer than with an empty cache. This accounts for 83% of the batch time. The measurement excludes the one-time graph build. It measures batch cost, not generation speed.

| Prefix | Baseline | Interleaved K8 |
|---:|---:|---:|
| 0 | 0.776 | 0.776 |
| 16384 | 1.746 | 1.723 |
| 32768 | 2.694 | 2.648 |
| 62976 | 4.441 | 4.354 |

The tiled D128 kernel had two bottlenecks. Each worker core processed two adjacent queries from G16, with M128 and 4096 keys. Timing on one A100 showed 56% for softmax and probability packing, 14% for QK, 25% for V preparation and PV, and 5% for K preparation. All four variants were rejected:

- Fully visible blocks without a variable-length mask: 4520 → 4597 µs. Distributing maximum, sum, and scaling operations across eight rows to overlap dependencies: 4569 → 4710 µs. Both variants were slower.
- Two sets of registers for K8: 4490 → 4320 µs. Interleaved reads and computation for four K8 blocks: 4531 → 4368 µs. On the full model, the last variant improved the batch time by only 2% at the longest prefix. This was below the 5% threshold. All 16 full vectors matched bit for bit. All nine control probes passed.

The microbenchmarks report the minimum of four passes after warm-up on synthetic data. They do not predict application speed. For interactive work, keep the conversation prefix that the model has already read. A smaller attention window would change access to the start of the document. It is not an equivalent optimization.

## Rejected first series, 20 December 2026

K3 boot ID: `4b5121dc-058e-40f0-9086-5349650572fe`. The series used the [Step 1 build](../../README.md#stage-1--baseline-comparison-20-december-2026) and `K3_WORKERS=screened`, with no physical address limit. Logs on K3: `build/round/context.12kbPz`. The first two Qwen runs completed. The first MiniCPM5 process closed its input before reading the document. The cause was not recorded. After a change to the order in which the test harness read stderr, the harness recorded that FP16 completed and [compact failed](memory-failure.log). Do not use any result from this series to assess quality or speed.

## Reason for stopping

When screening the 10,573,836,288-byte pool for `cpm15 compact 32768`, screening rejected 0 MiB and all nine short probes passed. Before inference, a check of the full pool with six readers found a mismatch at offset 2,163,947,762 bytes. This is **not** a physical address. The mismatch was at phase 242 of a 512-byte block and at byte 50 of a 64-byte line. The XOR value was 0x04. The live reference was correct, and the X100 readback passed. This does not show an error in the INT8 algorithm. The series did not run 64K or 128K tests.

The `build/round` archive contains 67 `A100 memory check failed: ... mismatch at byte` records with XOR fields. All report byte 50 and XOR 0x04 with a correct reference. This is a count of log records, not a count of independent failures. Earlier `locality` runs showed errors below the physical boundary of 20 GiB. A sample with no errors above the boundary does not guarantee reliability. The logs did not record the physical pages in the pool that failed.

After the failure, `locality` passed in all four directions. `ranges 20` did not have sufficient blocks on both sides of the boundary. This was not a successful check. A separate 10 GiB test with no model did not reproduce the failure. That test used other pages in the 5–17 GiB ranges (`large.log`). Short probes that pass and a restart do not rule out errors. The failure blocked the release until isolation of unstable memory or a check on a different board. Start a new series at 32K only. Do not disable protection. Do not repeat a failed measurement to obtain a pass.

## Diagnostic checks

After the next restart, the checks tested whether writes reached adjacent buffers. Boot ID: `fb3147ed-f6a4-4576-8c1f-b1f394081247`. Logs: `build/round/bootdiag.z4mxhP`. With the same pool size and no model, `BufferGuard` did not change the workspace check bytes. The workspace check did not change the pool pattern. All 2,597,887 physical pages were distinct. Placement was the same before and after the check. Eleven checks used individual FP16 rows from the first row to the 512/513 boundary. Only the selected rows changed. The adjacent rows and a separate weight buffer kept their original bytes.

Without GGML or page migration, the checks covered 24 GiB with 64-bit words and 18 GiB with RVV byte loads. The RVV checks ran with and without background X100 reads. They did not reproduce the error. After the screening area increased to 18 GiB, the two 32 MiB samples on opposite sides of 20 GiB passed `ranges` and `phase`. These were different pages in a different run. The checks do not rule out a software error or a hardware cause.

## Memory budget and isolation

After `./k3.sh build-screened`, `./k3.sh plan` lists the installed models in the catalog. `./k3.sh plan all 131072` checks the requested context window. `K3_KV8=compact ./k3.sh plan cpm15 131072` checks one configuration. For `mini` and `ocr`, the calculation includes the projector. For a GGUF path, the calculation covers text only. The planner does not load weights or check physical placement. `fits=yes` means there is sufficient budget for one run. It does not confirm support for all operations, answer quality, or physical placement. `check` also needs memory for the reference.

`K3_MEMORY_PERCENT` accepts 1 to 100 and defaults to 80. The limit is the smaller of the configured percentage of `MemAvailable` and the available memory minus 2 GiB. `required_MiB` includes weights in engine format, state, estimated temporary buffers, and 64 MiB of workspace. The calculation rounds up to a 128 MiB screening increment. This is the minimum with no excluded pages. The limit applies to screening, not to process RSS. The GGUF and CLI window limits also constrain `max_context`. Available memory can change between runs. If there is not sufficient memory, `K3_WORKERS=screened` rejects the request. It does not shorten it.

The K3 run `build/round/planner.xhfSUC` covered 22 records. At 37%, `cpm15` fit at 69,504 positions (11,520 MiB) but did not fit at 69,505 (11,648 MiB). At 1%, a run with a window of 131,072 failed before pool allocation. At 100%, the calculation subtracted the 2 GiB reserve from available memory. At 36%, the budget decreased from 11,281 to 11,259 MiB between calculations. The previous maximum no longer fit.

| Minimum for screening, MiB, FP16 → compact | 32K | 64K | 128K |
|---|---:|---:|---:|
| Qwen3.5 2B | 1920 → 1792 | 2304 → 1920 | 3072 → 2432 |
| MiniCPM5-15B | 10624 → 10240 | 11520 → 10624 | 13312 → 11648 |

With `K3_SCREEN_MIN_GIB=20`, screening for MiniCPM5 compact at 513 positions examined 24,576 MiB. Of this, 14,824 MiB was below the boundary. No read errors occurred during screening. Weight and state sizes matched `plan` for both models. Each model completed 102 replays and 17 greedy steps. There were no mismatches at positions 384, 385, and 512. This checks isolation at allocation time. It does not pin physical pages or identify the cause of previous failures.

## Inputs for the new series

[Jane Austen, Pride and Prejudice, Project Gutenberg No. 1342](https://www.gutenberg.org/cache/epub/1342/pg1342.txt). The exact edition is not included. See the [preparation steps](../../methodology.md#repeat-the-long-context-workload) and the required SHA-256 hash. The input starts at the beginning of the book and includes three insertions. Both models and both modes use the same text. The larger of the two token counts before ChatML formatting was 32,164, 64,958, and 130,513 for the three prepared sizes. The seven turns are a list, three separate questions, a correction in reverse order, and two identical questions. This is one continuous conversation. The model can see the answers from earlier turns. `exact` ignores case, commas, and spaces. `prefill_s` measures time to the first selected token, excluding load time and tokenization. `decode_s` includes processing the last printed token. Peak RSS is in KiB for one process.
