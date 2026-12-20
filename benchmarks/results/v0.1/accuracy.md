# Step 2 — Correctness on K3 with 32 GiB, 20 December 2026

See the [baseline results](../../README.md) and [benchmark methodology](../../methodology.md). The runs used `K3_WORKERS=screened`. The reference was llama.cpp SPACEMIT0. SHA-256 checks verified the k3-llm and k3-screened builds, source files, and inputs. `build/round/accuracy.Pd7BVT/` is a historical path on the board. The raw logs, standalone `oracle.cpp` and `chat.cpp` drivers, and saved reference logits are not in this release.

| Model | Full vectors compared with the SDK, FP16 KV | Replay | Greedy |
|---|---:|---:|---:|
| smol135 | 20 | 102 | 17 |
| qwen2 | 24 | 102 | 17 |
| lfm3 | 20 | 102 | 17 |
| lfm8 | 20 | 102 | 17 |
| cpm15 | 15 | 102 | 17 |

All results matched bit for bit. There was no drift. The first four models used `check MODEL 1024`. The counts exclude two internal repeats. For cpm15, two consecutive runs of `oracle.cpp` used a context of 512, sample prefixes of 17, 128, and 257 tokens, and four fixed steps per prefix. Each file was 7,833,600 bytes. Both files had the same SHA-256 hash as the previous reference: `a81edca126d67c8a67a27a9d4a892f358bfea01eae7ac22752af42fc678a3d51`.

All five models used `replay MODEL 512`. The qwen2 and cpm15 models also used `K3_KV8=compact ./k3.sh replay MODEL 513`. Each model completed 102 replays and 17 greedy steps with no drift. Both paths that fill the ring buffer matched at positions 384, 385, and 512. This test did not compare INT8 with FP16.

For omni and d12, `./k3.sh check-decision MODEL 1024 < benchmarks/inputs/inputs.jsonl` gave three exact matches per model. For mini (`What time is it?`) and ocr (`Text Recognition:`), `./k3.sh check-vision MODEL benchmarks/inputs/clk1902.png QUESTION 2048 12` gave exact logit matches after input and after the first decode step. Both paths used the same embeddings. This test did not independently compare the encoder output from pixels.

## Chat

The test used `chat MODEL 512 LIMIT` with greedy decoding. The prompt was `Write a Python function binary_search(arr, target) for a sorted list. Return only code.` For all five models, LIMIT=4 with three `/continue` commands gave the same bytes as LIMIT=16. A repeat after `/reset` gave the same result. `/continue` adds no input tokens. The engine rejected `/continue` before the first prompt and after reset. The next prompt replaced the continuation: `Reply with only the number: 17 + 25`. At LIMIT=16, all standard output matched the independent greedy SDK output (`chat.cpp`) for each model.

A match with the SDK does not guarantee a correct answer. After the code was cut off, lfm8 gave 52. It gave 42 after a reset and after a complete `blue` answer. The smol135 model continued the code. It did not solve the arithmetic problem within the limit, even when asked separately. The lfm3 model gave 42 but added code. The qwen2 and cpm15 models gave 42.

## Memory

Boot ID: `c8c5c5aa-daa6-491c-9c4c-1be90d2801a0`. `build/a100 preflight` passed all nine probes before the workload and all nine after it. `build/a100 locality` passed in all four directions after the workload. Two more preflight runs passed after the additional chat comparisons. Screening rejected 0 MiB in 26 main runs. The cause of the previous memory errors remains unknown.

After the user restarted the board, the boot ID changed to `4b5121dc-058e-40f0-9086-5349650572fe`. In the first minute after startup, all nine preflight probes (4, 6, and 8 A100 cores × three 2048 MiB patterns) passed. All four locality directions also passed. Run these commands from the project root:

```bash
export LD_LIBRARY_PATH=$PWD/build/sdk/spine-runtime.riscv64.0.7.5/lib
taskset -c 0-7 build/a100 preflight && taskset -c 0-7 build/a100 locality
```
