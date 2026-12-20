#!/usr/bin/env bash
set -euo pipefail
root=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

if (( $# > 1 )) || [[ ${1:-} == -* && $1 != - ]]; then
    printf 'Usage: %s [-]\nUse - to read JSONL requests from stdin.\nSetup: %s/k3.sh models omni\n' "$0" "$root" >&2
    exit 2
fi

if [[ ${1:-} == - ]]; then
    exec "$root/k3.sh" decide omni 1024
fi

exec "$root/k3.sh" decide omni 1024 < "$root/benchmarks/inputs/inputs.jsonl"
