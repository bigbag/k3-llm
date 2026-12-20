# Get started on K3

k3-llm v0.1.0 is experimental. Use a SpacemiT K3 with 32 GiB of RAM. The release tests used Bianbu 4.0.9 and GCC 15.2.0.

## Build on K3

Install GCC 15 with C++20, OpenMP and IME2 support, Bash, GNU coreutils, GNU tar, OpenSSL and util-linux. Install `curl` to download models. The X100 diagnostic build also requires CMake.

Install Bianbu's `spacemit-onnxruntime` package. The tested version was `2.0.8+20261202`. It supplies `/lib/libonnxruntime.so.1`, which is not in the bundled SDK.

From the repository root, run:

```bash
./k3.sh build
```

The build verifies `vendor/SHA256SUMS` and uses the local SpacemiT llama.cpp SDK 0.2.7, SPINE runtime 0.7.5 and matching source archive. The build does not need network access after you install the system dependencies. For an offline setup, install the required system packages from local copies and prepare the model files separately. Use the default SDK path for the release setup. If you set `K3_SDK`, it must point to a directory with the two extracted SDK distributions. The archive checks do not verify those external files.

## Run the examples

From the repository root on K3, acquire the models explicitly. The examples do not download files.

```bash
./k3.sh models qwen2
./examples/chat.sh
./examples/long-context.sh

./k3.sh models mini
./examples/vision.sh

./k3.sh models omni
./examples/decision.sh
```

The chat example sends two turns to one process. Vision asks for the time on a bundled clock image (`19:02`). Decision reads two bundled requests and prints one JSON result per request. The long-context example sends a synthetic log, asks for a room number (`27`), then corrects it to `41` without sending the log again. Model replies can vary. These examples are not quality tests.

To run from another directory, use the absolute path to the checkout. For example, replace `/path/to/k3-llm` with your path:

```bash
cd /tmp
printf 'What is 6 times 7?\n' | /path/to/k3-llm/examples/chat.sh -
```

Use `-` with `chat.sh`, `decision.sh` or `long-context.sh` to read standard input. To use your own image, run `vision.sh IMAGE QUESTION`. Quote the question. A relative image path is relative to your current directory.

## Plan a larger context

Build the screened engine before you run `plan`. Use the same model, context and KV settings for the plan and the run:

```bash
./k3.sh build-screened
./k3.sh plan qwen2 65536
K3_WORKERS=screened ./k3.sh chat qwen2 65536 128
```

Check `fits` and `sized_context` before you start chat. The plan estimates memory, not response time. The longest real-document tests used 64K tokens. A large allocation is not a test at that document length. The first read of a long document can take a long time.

Stop if a memory check fails. Do not disable checks to continue the same run. Screened mode does not make faulty hardware safe.

See [CLI](cli.md) for input formats and [Models](models.md) for catalog IDs and file verification.
