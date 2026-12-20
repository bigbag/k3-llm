#!/usr/bin/env bash
# Run after k3.sh build and build-screened, from the project root.
set -euo pipefail
here=$(dirname "$0")
mkdir -p build/round
d=$(mktemp -d build/round/baseline.XXXXXX)
sdk=$PWD/build/sdk/spacemit-llama.cpp.riscv64.0.2.7
sp=$PWD/build/sdk/spine-runtime.riscv64.0.7.5
archive=vendor/a6d4a241a9e875d96d299738b2e7bb471d520a7b.tar.gz
sha256sum -c vendor/SHA256SUMS
x=$d/src
mkdir "$x"
tar -xf "$archive" -C "$x" --strip-components=1 --wildcards '*/common/*.h' '*/tools/server/*.h' '*/vendor/sheredom/subprocess.h' '*/tools/mtmd/*.h'
"${CXX:-g++}" -std=c++20 -O3 -fopenmp -Isrc/engine -Isrc/kernels -Isrc/memory \
    -I"$sdk/include" -isystem "$x/common" -isystem "$x/tools/server" \
    -isystem "$x/vendor" -isystem "$x/tools/mtmd" "$here/reference.cpp" -L"$sdk/lib" -L"$sp/lib" \
    -Wl,-rpath-link,"$sdk/lib:$sp/lib" -lllama-server-impl -lllama-common -lmtmd -lllama -lggml -lggml-base -lggml-cpu -o "$d/reference"
echo "Output: $d"
