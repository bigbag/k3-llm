# Benchmark methodology

These instructions repeat the workloads with the release source. They do not recreate the binaries or the exact conditions that produced the [v0.1 results](README.md). Run all commands from the project root on a K3 with 32 GiB of RAM.

## Prepare the board and build

Use Bianbu 4.0.9, GCC 15 with IME2 support, OpenMP, Bash, GNU tar, GNU coreutils, OpenSSL, and util-linux. The recorded system used Linux 6.18.3-generic and GCC 15.2.0. Use Python 3.10 or later for the long-context driver and `curl` to download external inputs.

Run on an idle board. Run one workload at a time. The baseline host processes use cores 0–7. The SDK uses A100 cores 8–15 through SPACEMIT0. The original test used the `userspace` governor, 2 GHz for the host and 1.8 GHz for the A100 cores. Record your OS, compiler, governor, frequencies, and board configuration with the new results. The scripts do not set clocks or DDR settings.

The build uses these archives and extracts the private kernel headers from the matching source revision. Keep the archives and their MIT license notices. Do not mix SDK versions and headers.

- [SpacemiT llama.cpp SDK 0.2.7 for RISC-V](https://github.com/spacemit-com/llama.cpp/releases/download/v0.2.7/spacemit-llama.cpp.riscv64.0.2.7.tar.gz)
- [SPINE runtime 0.7.5 for RISC-V](https://github.com/spacemit-com/spine-runtime/releases/download/0.7.5/spine-runtime.riscv64.0.7.5.tar.gz)
- [Matching llama.cpp source at `a6d4a241`](https://codeload.github.com/spacemit-com/llama.cpp/tar.gz/a6d4a241a9e875d96d299738b2e7bb471d520a7b)

Use the default SDK and model directories. `K3_SDK` selects an external SDK if it is set. The archive manifest does not verify that external SDK. With the pinned archives under `vendor/`, the following build does not need a network connection:

```bash
unset K3_SDK K3_MODELS
sha256sum -c vendor/SHA256SUMS &&
sha256sum -c benchmarks/inputs.sha256 &&
./k3.sh build &&
./k3.sh build-screened
```

Do not continue if a check or build fails. The freeze manifest checks the release source, not the executable bytes. The benchmark input manifest checks the five files in `benchmarks/scripts/` and the two files in `benchmarks/inputs/`.

## Repeat the baseline

The model files are not included. The `models` command downloads the pinned GGUF files and verifies their SHA-256 hashes. For `mini` and `ocr` it also uses the pinned converter and original projector to prepare the matching projector. Existing files must match the expected hashes. After the build, use these commands to prepare all nine models and build the independent reference driver. The reference build reads the pinned source archive directly from `vendor/`.

```bash
(
    set -e
    for model in smol135 qwen2 lfm3 lfm8 cpm15 omni d12 mini ocr; do
        ./k3.sh models "$model"
    done
    sha256sum -c benchmarks/results/v0.1/models.sha256
    bash benchmarks/scripts/build.sh
)
```

When the build finishes, enter the path it printed after `Output:` at this prompt:

```bash
read -r -p 'Output: ' out &&
bash benchmarks/scripts/run.sh "$out" smol135 qwen2 lfm3 lfm8 cpm15 omni d12 mini ocr
```

The driver uses the same GGUF files and workloads for both engines. It runs the independent SDK reference first and k3-llm in screened mode second. The reference does not use the screened pool. The script checks board memory before each model (`pre.MODEL`) and after the series (`post`). Keep all raw logs. Stop at a memory failure. Do not disable protection or repeat a failing run to obtain a pass. Discard the series if a check fails, a log reports read errors, or logits drift on replay.

For the separate v1.1 server workload, use the [request benchmark](results/v1.1/README.md). It compares two k3-llm revisions. It is not a comparison with the SDK.

### Summarize the baseline logs

Report the median and the minimum–maximum range from the three runs after warm-up. Use [the original CSV files](results/v0.1/) for the archived measurements. Do not overwrite them with new results.

- **Text:** In `MODEL.sdk` and `MODEL.k3`, group the `run=` lines by prefill length (128 and 256). Exclude `run=0` for each length. Use `pp128` or `pp256` for prefill rate and `tg16` for forced-token decode rate. Do not use the aggregate rate on the summary line. Compare the final `next` token IDs across corresponding runs and require `replay_drift=0/3`. Record the `load=` time once per process and use `peak_KiB` after the 256-token series for the process peak.
- **Decision:** The two requests in [inputs.jsonl](inputs/inputs.jsonl) form one run. Exclude the first run. Read the `executor=` times in `MODEL.sdk` and `MODEL.k3`. Convert seconds to milliseconds. For the two-question request, sum the two calls for Omni. Use the single batch time for d1-2B. Compare the JSON responses in `MODEL.sdk.out` and `MODEL.k3.out`.
- **Vision:** Exclude the `.0` logs. Read `encode=` in `MODEL.sdk.N` and `MODEL.k3.N` for the image encoder time. Divide `wall_ns` by 1,000,000,000 for seconds. Compare the answers in the corresponding `.out` files. Each run uses a new process, including the warm-up.

## Repeat the long-context workload

The exact source edition of [Project Gutenberg No. 1342, *Pride and Prejudice*](https://www.gutenberg.org/cache/epub/1342/pg1342.txt) and the prepared prompts are not included. The URL can serve a different edition. Use a byte-identical copy with this SHA-256 hash: `3f6bb9d6f78e0293b56acd4714dd68cb7d6d1d293402031ce9d5a216bcaf9d75`. If the download does not match, use a verified local copy of the exact edition. If you do not have one, do not claim to repeat this workload. The preparation script rejects a different hash.

After the release build, prepare `qwen2` and `cpm15` with `./k3.sh models qwen2` and `./k3.sh models cpm15`. Create a new run directory and build the token counter:

```bash
sdk=$PWD/build/sdk/spacemit-llama.cpp.riscv64.0.2.7
sp=$PWD/build/sdk/spine-runtime.riscv64.0.7.5
export LD_LIBRARY_PATH=$sdk/lib:$sp/lib
mkdir -p build/round &&
d=$(mktemp -d build/round/context.XXXXXX) &&
curl -fLSs https://www.gutenberg.org/cache/epub/1342/pg1342.txt -o "$d/book" &&
printf '%s  %s\n' 3f6bb9d6f78e0293b56acd4714dd68cb7d6d1d293402031ce9d5a216bcaf9d75 "$d/book" | sha256sum -c - &&
"${CXX:-g++}" -std=c++20 -O2 -I"$sdk/include" benchmarks/scripts/count.cpp -L"$sdk/lib" \
    -Wl,-rpath-link,"$sdk/lib:$sp/lib" -lllama -o "$d/count" &&
uv run --offline --no-project python benchmarks/scripts/context.py prepare "$d" \
    models/Qwen3.5-2B-UD-Q4_K_XL.gguf models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf
```

If you use an exact local copy, place it at `$d/book` and start at the SHA-256 check. The preparation step writes `32768.in`, `65536.in`, and `131072.in`. Keep the hashes it prints. These numbers are context capacities, not the actual first-prompt token counts. The original long-document series ran only at 32K and 64K.

For the isolated series, use a physical-address floor validated for your board. The original floor of 20 GiB is specific to the test board. The floor applies at allocation and does not pin the pages. The process needs `sudo -n` access to read physical page locations. Do not bypass the memory checks. In the same shell, set `K3_SCREEN_MIN_GIB` to the validated floor in GiB, then run:

```bash
(
    set -eu
    : "${K3_SCREEN_MIN_GIB:?Set the validated floor in GiB}"
    export K3_SCREEN_MIN_GIB K3_MEMORY_PERCENT=100
    unset K3_Q41_CORRECT K3_Q6_DIRECT K3_SWA_RING
    for size in 32768 65536; do
        for model in qwen2 cpm15; do
            for mode in fp16 compact; do
                uv run --offline --no-project python benchmarks/scripts/context.py run "$d" "$model" "$mode" "$size"
                taskset -c 0-7 build/a100 preflight >"$d/$model.$mode.$size.post" 2>&1
            done
        done
    done
)
```

The 100% memory budget still keeps the 2 GiB system reserve. Stop at the first error. Each process records prompt hashes, token counts, prefill and decode times, answers, and peak RSS in JSON. Keep its `.out`, `.err`, and `.post` logs. This is one run per model, mode, and capacity, not the three-run baseline procedure. Compare FP16 with compact using the same prepared prompts. See [the report](results/v0.1/context.md) for the original exact-answer rule and measured quantities.

## Reproduction limits

| Evidence | What you can repeat |
|---|---|
| [Stage 1 baseline](README.md#stage-1--baseline-comparison-20-december-2026) | Repeat the workload with the shipped text, decision, and vision inputs and the current build. The first four text pairs used an older reference driver with an additional branch. It used the same SPACEMIT0 settings, but that driver is not included. The original load times are not measurements of the current build. |
| [Step 2 correctness](results/v0.1/accuracy.md) and [Step 5 checks](../PLAN.md#step-5-test-report) | Run the public CLI checks with the supplied or described inputs. The standalone historical SDK drivers and saved MiniCPM5 vectors are not included. The reports preserve the comparison counts, not all original artifacts. |
| [Step 3 long context](results/v0.1/context.md) | Regenerate the prompts only if you have the exact Gutenberg edition. Use the rejected series and its [failure log](results/v0.1/memory-failure.log) as historical evidence, not a performance or quality baseline. The diagnostic allocations, page placement, and timings depend on the board state. |
| [Step 4 MiniCPM5 prefill experiments](results/v0.1/context.md#step-4--minicpm5-first-read-time) | The rejected kernels and experiment drivers are not included. The reported comparisons are historical only. |
| [KV mode selection](results/v0.1/context.md#kv-mode-selection) | The CSV records answers and timings. The original documents, complete run logs, and INT4 experiment code are not included. Do not treat the CSV as a complete input set. |

[Stage 1 source checksums](results/v0.1/source.sha256) and [build checksums](results/v0.1/build.sha256) retain the original paths and hashes. They record source from before the memory planner and the original archives, PNG, and binaries. They are historical manifests, not checks for this layout. The [model checksums](results/v0.1/models.sha256) still apply to the 11 GGUF files in the default `models/` directory. Check the [release source manifest](results/v0.1/freeze.sha256) only at tag `v0.1.0`. The [original benchmark input manifest](inputs.sha256) does not cover the v1.1 server driver.
