# v1.6 — greedy generation on K3

Use `6686560` as the control. This is a local test cycle, not a release. Use one 32 GiB board, SDK 0.2.7, SPINE 0.7.5, host cores 0–7 and eight A100 workers. See the [plan](../../../PLAN.md) and [data](data/).

## Complete requests

Run from the project root with a warm local worker. No listening socket is necessary. Use the same driver for all builds. Trial 0 is warm-up. Each time is the median of three requests in milliseconds. It includes tokenization, prompt processing, generation and response handling. It excludes worker startup. The prompts ask for binary search in Python, a compass explanation and integers on separate lines. All replies reached the 64-token limit. The code is incomplete. This test does not measure program correctness.

```bash
for model in qwen2 mini; do
    taskset -c 0-7 uv run --offline --no-project python benchmarks/scripts/turns.py "$model" sustained 1024
done
```

| Model | Request | Control | Periodic draft | Draft and shared scan |
|---|---|---:|---:|---:|
| Qwen3.5 2B | Python | 3464.7 | 3462.7 | 3467.2 |
| Qwen3.5 2B | Prose | 3485.2 | 3483.1 | 3484.3 |
| Qwen3.5 2B | Sequence | 3491.6 | 2323.0 | 2276.7 |
| MiniCPM-V 1B | Python | 1498.5 | 1498.4 | 1502.7 |
| MiniCPM-V 1B | Prose | 1499.1 | 1498.4 | 1503.0 |
| MiniCPM-V 1B | Sequence | 1508.0 | 1063.6 | 1038.9 |

Keep verified periodic drafts (`stride`). The sequence took 33.5% less time on Qwen and 29.5% less on MiniCPM-V. The ranges did not overlap. Python and prose changed by less than 0.1%. Do not infer a general decode speedup. The temporary [step profile](data/mini.probe.log) shows the cost of an incorrect draft: a rejected four-row verification averaged 36.3 ms versus 22.2 ms for a single step.

Reject the shared scan (`shared`). After one prediction matched, the test computed upper bounds for the three remaining rows together for each weight tile. The additional gain on sequences was below 5%. The test used a temporary kernel, not a runtime option.

## Correctness

The `single` control disabled both lookup and extrapolation. All 24 responses, including warm-up, matched `stride` in content, input and output counts, and stop reason. The Qwen CLI also returned identical bytes for a 17-token answer, `/continue`, `/reset` and a repeated question. The [CLI log](data/stride.chat.log) shows positions 46, 63 and 46.

The temporary vocabulary tests covered both directions, periods 1, 2, 3 and 16, rejection at 17, inconsistent input, short input, vocabulary limits and end-of-generation tokens. [Qwen replay](data/qwen2.replay) and [MiniCPM-V replay](data/mini.replay) each had 102 checks with no logit drift and 17 exact greedy choices. Replay checks the decoder, not the predictor. All four [worker flows](data/flows), [sampling](data/sampling) and nine [final memory probes](data/end.post) passed.

## Forced decode

Run `taskset -c 0-7 ./k3.sh bench-greedy MODEL 512`. Each result below uses 16 forced steps after 256 input tokens. The rate uses total time for three trials after warm-up. The benchmark compares each choice with full output. It does not use draft prediction.

| Model | Default, tokens/s | Two panels ahead | Three panels ahead |
|---|---:|---:|---:|
| Qwen3.5 2B | 19.27 | 19.09 | 19.03 |
| MiniCPM-V 1B | 45.23 | 44.22 | 43.96 |

Reject both Zicbop experiments. After advancing the Q4 pointer by 608 bytes, the temporary kernels issued five `prefetch.r` hints at 128-byte intervals from offset 608 (`p608`) or 1216 (`p1216`). Neither improved the single-row IME2 path. The last MiniCPM-V run was separate after a command timeout. These tests do not establish a hardware maximum.
