# Contribute to k3-llm

Use English. Write short sentences. Explain the workload, the expected result and the observed result. Keep each change small. Do not include model weights, user prompts or private logs.

Submit original contributions under [MITNC-1.0](LICENSE). Keep all notices for third-party code.

## Portable checks

Install Make, Bash, ShellCheck, GNU coreutils, uv, Python 3.10 or later and a C++20 compiler. Run `make test` from the project root. This checks archive and benchmark input hashes, shell scripts, local links, KV layout boundaries and the HTTP API. Run these checks locally before you submit a change.

## Manual release checks on K3

Use an idle board with the [system dependencies](docs/getting-started.md). Review code before you run it. Never run untrusted pull requests on a board with private data. Start with a clean checkout. Set `K3_MODELS` to the absolute path of a verified model directory. Disconnect the network for the build. Use this sequence for v0.1.0:

```bash
set -e
sha256sum -c benchmarks/results/v0.1/freeze.sha256
./k3.sh build
./k3.sh build-screened
bash benchmarks/scripts/build.sh
for model in smol135 qwen2 omni mini; do ./k3.sh verify "$model"; done
./k3.sh test-sampling
./k3.sh test-q41
./k3.sh test-q6
./k3.sh plan qwen2 65536
export K3_WORKERS=screened
./k3.sh check smol135 512
./k3.sh replay qwen2 513
./examples/chat.sh
./examples/decision.sh
./examples/vision.sh
./examples/long-context.sh
./k3.sh memcheck locality
```

Require zero logit differences for the FP16 comparison and no replay drift. Check that the second chat turn reuses the first turn. Compare vision and decision outputs with the [sample inputs](benchmarks/inputs/). Stop on any memory error, including nonzero `read_failed_MiB`. Reject the series and save the diagnostics. Do not change memory limits to hide a failure.

For performance changes, follow the [benchmark method](benchmarks/methodology.md). Attach raw timings, memory use and an accuracy comparison. Separate load, prompt and decode measurements. Keep negative results. For a new release, create a new results directory. Do not overwrite the v0.1 manifests.
