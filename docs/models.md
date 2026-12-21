# Models

Model weights are not included. Review the upstream model license before you download, use or redistribute a model. The [catalog](../scripts/models.sh) records filenames, source revisions and expected SHA-256 sums. A filename does not identify the weights. For example, different Qwen3.5 2B repositories use the same filename. The `qwen2` catalog entry includes an optional NextN block. See [verified prediction](optimization.md).

## Acquire and verify files

On K3, from the repository root:

```bash
./k3.sh build
./k3.sh models smol135
./k3.sh verify smol135
```

`models MODEL` downloads a missing file and checks its SHA-256 sum. It verifies an existing file and does not replace it if the sum differs. `verify MODEL` checks local files without downloading. If a sum differs, investigate the file and storage before you try again. Do not use a file that fails verification.

The default directory is `models/` in the checkout. Set `K3_MODELS` to an absolute path to use a different directory. Use the same directory for acquisition, verification and inference. To run without a network connection, copy the complete files into that directory and run `verify` on K3 before inference.

```bash
export K3_MODELS=/absolute/path/to/models
./k3.sh models qwen2
./k3.sh verify qwen2
```

`models mini` and `models ocr` each acquire a model and prepare its matching Q8 projector. If the projector is missing, the command requires the local SDK from `build` and downloads a pinned converter and FP16 projector. It converts the projector on K3 and checks the result. To use vision offline, copy both the model and its prepared projector. `verify mini` and `verify ocr` each check both files.

Use `models all` only if you have the network bandwidth and disk space for all catalog files. `models` and `verify` default to `all` when no ID is supplied.

## Catalog IDs

The release matrix tested the IDs in the last column. An ID in the catalog does not imply that it passed that matrix. See the [accuracy results](../benchmarks/results/v0.1/accuracy.md).

| Workload | Catalog IDs | Release matrix |
|---|---|---|
| SmolLM2 text | `smol135`, `smol360` | `smol135` |
| Qwen text | `qwen06`, `qwen08`, `qwen2`, `qwen4` | `qwen2` |
| LFM text | `lfm350`, `lfm12`, `lfm26`, `lfm3` | `lfm3` |
| MiniCPM and Nanbeige text | `cpm1`, `cpm2`, `nan3` | — |
| Mixture of experts (MoE) | `lfm8`, `cpm15` | `lfm8`, `cpm15` |
| Decision | `d1`, `d12`, `omni`, `omni2`, `lev` | `omni`, `d12` |
| Vision and OCR | `mini`, `ocr` | `mini`, `ocr` |

Start with `smol135` for chat, `qwen2` for longer text, `omni` for decisions, `mini` for image questions and `ocr` for text recognition. Use `plan` before a large allocation. The chosen context must fit both the model limits and available memory. `lfm3` uses FP16 KV only. Use an A100 mode for the `omni`, `omni2` and `d12` decision encoders.

## Use another GGUF

Use an explicit path instead of a catalog ID. The catalog does not verify custom GGUF files. Verify them against your source and check runtime compatibility before use:

```bash
./k3.sh check /path/to/model.gguf 512
```

The text executor requires native RoPE, causal attention and compatible weights. It does not support projection biases. MoE support is limited to compatible LFM2 MoE and MiniCPM5 MoE graphs. Sliding-window attention is supported on LFM3. For compatible vision models, supply the explicit model and projector paths together. See the [CLI reference](cli.md).
