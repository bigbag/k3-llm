# Vendor archives

Keep these archives unchanged. They pin the SpacemiT K3 build inputs. The archives contain their original license files. See [Third-party notices](../THIRD_PARTY.md) for attribution and license terms.

| Archive | Source | Use |
| --- | --- | --- |
| `spacemit-llama.cpp.riscv64.0.2.7.tar.gz` | [SpacemiT llama.cpp 0.2.7 release](https://github.com/spacemit-com/llama.cpp/releases/download/v0.2.7/spacemit-llama.cpp.riscv64.0.2.7.tar.gz) | RISC-V SDK libraries and headers. Also contains the reference executables. |
| `spine-runtime.riscv64.0.7.5.tar.gz` | [SpacemiT SPINE Runtime 0.7.5 release](https://github.com/spacemit-com/spine-runtime/releases/download/0.7.5/spine-runtime.riscv64.0.7.5.tar.gz) | RISC-V SPERT library and headers. The package manifest records commit `69199186021f8ad077fcb3216bb2bde6164d71b7`. |
| `a6d4a241a9e875d96d299738b2e7bb471d520a7b.tar.gz` | [SpacemiT llama.cpp source snapshot](https://codeload.github.com/spacemit-com/llama.cpp/tar.gz/a6d4a241a9e875d96d299738b2e7bb471d520a7b) | Source at the SDK revision. Supplies private headers, MTMD graph source, and GGML source for the X100 backend. |

From the project root, check the archives:

```sh
sha256sum -c vendor/SHA256SUMS
```

The build checks the same hashes before it extracts files. Do not use headers from another SDK revision with these libraries. The archives support offline extraction but do not supply the complete operating system or toolchain. In particular, the SDK server library requires `libonnxruntime.so.1`. None of these archives supplies it.
