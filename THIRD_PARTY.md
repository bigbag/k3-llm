# Third-party notices

The project [LICENSE](LICENSE) applies to the original k3-llm work. The components below keep their own licenses. Keep these notices with the components when you redistribute them. See [Vendor archives](vendor/README.md) for download links and pinned versions.

## SpacemiT llama.cpp and GGML

The [SpacemiT fork](https://github.com/spacemit-com/llama.cpp) is based on [llama.cpp](https://github.com/ggml-org/llama.cpp) and [GGML](https://github.com/ggml-org/ggml). The source snapshot and the SDK 0.2.7 binary archive both include the ggml authors' MIT license. The source snapshot also includes `AUTHORS`.

- The build uses SDK libraries and headers. It also extracts private GGML headers and llama.cpp common, server, and MTMD headers from the matching source snapshot.
- [`k3.sh`](k3.sh) copies and modifies `mtmd_graph::build_inp` and `mtmd_graph::build_attn` from `tools/mtmd/mtmd-graph.cpp` to generate `build/vision-attn.cpp`. These portions retain the ggml authors' MIT notice below.
- The [A100 kernels](src/kernels/) and [X100 quantization code](src/x100/) use layouts and instruction sequences from the SpacemiT GGML kernels. Keep the ggml authors' MIT notice with these portions. The optional X100 backend also builds GGML from the pinned source.

The source archive contains these additional components and notices. Paths are relative to the archive's top-level directory. The SDK also embeds the ggml, cpp-httplib, and JSON license texts in `bin/llama`.

| Component | License | Notice in the source archive |
| --- | --- | --- |
| [cpp-httplib](https://github.com/yhirose/cpp-httplib) | MIT | `vendor/cpp-httplib/LICENSE` |
| [JSON for Modern C++](https://github.com/nlohmann/json) | MIT | `licenses/LICENSE-jsonhpp` |
| [stb_image](https://github.com/nothings/stb) | MIT or public domain (Unlicense) | `vendor/stb/stb_image.h` |
| [miniaudio](https://github.com/mackron/miniaudio) | MIT-0 or public domain (Unlicense) | `vendor/miniaudio/miniaudio.h` |
| [subprocess.h](https://github.com/sheredom/subprocess.h) | Public domain (Unlicense) | `vendor/sheredom/subprocess.h` |
| rotate-bits | MIT | `vendor/hash/rotate-bits/LICENSE.md` |
| SHA-256 code by Igor Pavlov | Public domain | `vendor/hash/sha256/LICENSE` |
| [xxHash](https://github.com/Cyan4973/xxHash) | BSD 2-Clause | `vendor/hash/xxhash/LICENSE` |
| big-integer | Public domain (Unlicense) | `ui/apps/chat/src/lib/vendors/big-integer/LICENSE` |
| nerdamer-prime | MIT | `ui/apps/chat/src/lib/vendors/nerdamer-prime/LICENSE` |

The archive also contains `gguf-py/LICENSE` and separate `LICENSE` files for the upstream UI packages under `ui/`. Keep all original notices with the archive.

## SpacemiT SPINE Runtime

The [SPINE Runtime](https://github.com/spacemit-com/spine-runtime) 0.7.5 archive supplies the SPERT library and headers. The archive includes SpacemiT's MIT license. The build links to `libspert.so` from this package.

## External downloads and tools

- The SDK server and CLI libraries depend on [ONNX Runtime](https://github.com/microsoft/onnxruntime) (`libonnxruntime.so.1`, MIT). The vendor archives do not contain that library. Use the notices for the OS package or other distribution that supplies it.
- The build uses the system C and C++ runtimes and OpenMP. The scripts use system tools, including Bash and OpenSSL. k3-llm does not include copies of those tools.
- [The model catalog](scripts/models.sh) downloads GGUF weights and original projector weights from pinned Hugging Face repositories. It uses the pinned [llama-k3 projector converter](https://github.com/bigbag/llama-k3/blob/9fcc263e61ff0f2b1eccbda654c3265265cae9cf/scripts/llama-k3/minicpm-q8.cpp) to make Q8 projectors locally. The downloads, converter, and generated projector weights are not part of the k3-llm distribution. The project MITNC-1.0 license does not cover them. Check the model and projector terms at the source before use or redistribution. Conversion does not remove those terms.
- The long-context benchmark uses Jane Austen's *Pride and Prejudice* from [Project Gutenberg eBook No. 1342](https://www.gutenberg.org/ebooks/1342). The eBook itself is not included. Follow the terms of the source edition and local copyright law if you redistribute it.

## MIT license notices

The following copyright notices use the MIT text below. The archives retain the original files. For stb_image, this is its MIT alternative.

```text
llama.cpp and GGML:
Copyright (c) 2023-2026 The ggml authors

SPINE Runtime:
Copyright (c) 2026 SpacemiT

JSON for Modern C++:
Copyright (c) 2013-2025 Niels Lohmann

cpp-httplib:
Copyright (c) 2017 yhirose

stb_image:
Copyright (c) 2017 Sean Barrett

rotate-bits:
Copyright (c) 2021 William Casarin <jb55@jb55.com>

nerdamer-prime:
Copyright (c) 2023 together-science
```

```text
MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## xxHash license notice

```text
xxHash Library
Copyright (c) 2012-2021 Yann Collet
All rights reserved.

BSD 2-Clause License (https://www.opensource.org/licenses/bsd-license.php)

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice, this
  list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
