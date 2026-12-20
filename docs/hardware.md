# Hardware

The v0.1 measurements used one SpacemiT K3 with 32 GiB of RAM. In this project, **A100** means the RISC-V accelerator core on the K3, not an NVIDIA GPU. The Linux host runs on eight X100 cores. `SPACEMIT0` dispatches the inference work to eight A100 cores through the SPINE runtime. The A100s use RISC-V vectors (RVV), with a vector length of 1024 bits, and IME2 matrix instructions. The host and accelerator use shared system memory.

| Test system | Configuration |
|---|---|
| Linux host (X100) | Cores 0–7 at 2 GHz |
| Accelerator (A100) | Cores 8–15 at 1.8 GHz |
| OS and compiler | Bianbu 4.0.9, Linux 6.18.3-generic, GCC 15.2.0 |
| Libraries | SpacemiT llama.cpp SDK 0.2.7 and SPINE 0.7.5 |

The test system used the `userspace` frequency governor. These are recorded settings, not instructions to change board clocks or DDR settings. Use a GCC 15 toolchain with IME2 support for the K3 build. The build pins the SDK and its matching private headers. See the [benchmark guide](../benchmarks/README.md) for the comparison setup.

## Worker selection

- `K3_WORKERS=auto` tests A100 reads with 4, 6 and 8 readers, then runs inference with eight workers and buffer checks. It is the default for interactive chat, decision and vision commands.
- `K3_WORKERS=screened` also uses eight A100s and requires 4 KiB base pages. It uses a screened memory pool. The protected modes require Linux userspace Zicbom with 64-byte cache blocks.
- A numeric `K3_WORKERS` value selects 1–8 A100s without the automatic preflight. Some optimized paths require all eight. Do not use a numeric value to bypass a failing check.
- `K3_WORKERS=x100` uses one X100 core for an explicit diagnostic run. It needs `./k3.sh build-x100` and runs an X100 read check before inference. It is not a fallback for memory faults. There is no published CPU performance comparison in the v0.1 matrix.

`./k3.sh tops` measures checked register-only IME2 throughput. Its sparse dense-equivalent TOPS include skipped zeros; `nonzero_median_TOPS` excludes them. These figures do not measure memory transfers, model prefill, or model decode. Use the application results for throughput comparisons.
