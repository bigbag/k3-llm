#!/usr/bin/env bash
set -euo pipefail
root=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

if (( $# > 1 )) || [[ ${1:-} == -* && $1 != - ]]; then
    printf 'Usage: %s [-]\nUse - to read chat turns from stdin.\nSetup: %s/k3.sh models qwen2\n' "$0" "$root" >&2
    exit 2
fi

if [[ ${1:-} == - ]]; then
    exec "$root/k3.sh" chat qwen2 512 32
fi

exec "$root/k3.sh" chat qwen2 512 32 <<'EOF'
What is 6 times 7? Give only the number.
What is that number plus 8? Give only the number.
EOF
