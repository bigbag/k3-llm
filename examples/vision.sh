#!/usr/bin/env bash
set -euo pipefail
root=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

if (( $# != 0 && $# != 2 )); then
    printf 'Usage: %s [IMAGE QUESTION]\nSetup: %s/k3.sh models mini\n' "$0" "$root" >&2
    exit 2
fi

image=${1-"$root/benchmarks/inputs/clk1902.png"}
question=${2-'Read the clock. Reply only with the displayed time in HH:MM format.'}
exec "$root/k3.sh" vision mini "$image" "$question" 2048 32
