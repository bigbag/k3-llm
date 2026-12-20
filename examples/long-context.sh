#!/usr/bin/env bash
set -euo pipefail
root=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

if (( $# > 1 )) || [[ ${1:-} == -* && $1 != - ]]; then
    printf 'Usage: %s [-]\nUse - to read one chat turn per line from stdin.\nSetup: %s/k3.sh models qwen2\n' "$0" "$root" >&2
    exit 2
fi

if [[ ${1:-} == - ]]; then
    exec "$root/k3.sh" chat qwen2 8192 64
fi

{
    printf 'Read this maintenance log. Keep the equipment locations for follow-up questions. '
    for ((i = 1; i <= 128; ++i)); do
        case $i in
            1) printf 'Entry 1: The spare coolant pump is in room 12. ' ;;
            64) printf 'Entry 64: The spare pressure gauge is in room 27. ' ;;
            128) printf 'Entry 128: The spare motor is in room 34. ' ;;
            *) printf 'Entry %d: The routine inspection found no leaks, no loose wires and no damaged covers. ' "$i" ;;
        esac
    done
    printf 'Which room contains the spare pressure gauge? Give only the room number.\n'
    printf 'Correction: The spare pressure gauge is now in room 41. Which room contains it now? Give only the room number.\n'
} | "$root/k3.sh" chat qwen2 8192 64
