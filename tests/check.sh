#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum -c vendor/SHA256SUMS benchmarks/inputs.sha256
scripts=(k3.sh scripts/*.sh benchmarks/scripts/*.sh examples/*.sh tests/*.sh)
for script in "${scripts[@]}"; do bash -n "$script"; done
shellcheck -s bash -S error "${scripts[@]}"
uv run --offline --no-project python -m py_compile benchmarks/scripts/*.py scripts/*.py tests/*.py
uv run --offline --no-project python tests/links.py
./k3.sh help >/dev/null
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
"${CXX:-g++}" -std=c++20 -Wall -Wextra -Isrc/memory tests/memory/kv.cpp -o "$work/kv"
"$work/kv"
