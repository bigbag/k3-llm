#!/usr/bin/env bash
# Run from the project root. The output directory also contains the reference build.
set -euo pipefail
root=$PWD
unset K3_SDK
source "$root/scripts/models.sh"
inputs=$root/benchmarks/inputs
d=$(realpath "${1:?output directory}")
shift
sdk=$PWD/build/sdk/spacemit-llama.cpp.riscv64.0.2.7
sp=$PWD/build/sdk/spine-runtime.riscv64.0.7.5
export LD_LIBRARY_PATH=$sdk/lib:$sp/lib OMP_NUM_THREADS=8 OMP_DYNAMIC=false
export SPACEMIT_PERFER_CORE_ID=8,9,10,11,12,13,14,15 SPACEMIT_PERFER_CORE_ARCH=A064
export GGML_SPACEMIT_WORKERS=8 GGML_SPACEMIT_BACKEND=1
unset K3_SCREEN_MIN_GIB K3_SCREEN_MODE K3_GUARD_BUFFERS K3_MEMORY_PERCENT K3_KV8 K3_WORKERS K3_Q41_CORRECT K3_Q6_DIRECT K3_SWA_RING
ulimit -c 0
exec 8>build/round/board.lock
flock 8

preflight() {
    taskset -c 0-7 build/a100 preflight >"$1" 2>&1 || { tail -8 "$1"; exit 1; }
}

check_reads() {
    # A screened run can complete after it excludes pages with read errors.
    if grep -E '(^|[[:space:]])read_failed_MiB=[1-9]' "$1" >&2; then
        echo "Memory read failure in $1; discard this series." >&2
        exit 1
    fi
}

for m in "$@"; do
    preflight "$d/pre.$m"
    for v in sdk k3; do
        log=$d/$m.$v
        cmd=("$d/reference")
        model=$models/${filename[$m]}
        op=reference
        if [[ $v == k3 ]]; then
            cmd=(env K3_WORKERS=screened ./k3.sh)
            op=bench
        fi
        cmd=(taskset -c 0-7 "${cmd[@]}")
        case $m in
            omni|d12)
                for i in 0 1 2 3; do cat "$inputs/inputs.jsonl"; done | "${cmd[@]}" decide "$model" 1024 >"$log.out" 2>"$log"
                check_reads "$log"
                ;;
            mini|ocr)
                question='What time is it?'
                if [[ $m == ocr ]]; then question='Text Recognition:'; fi
                for i in 0 1 2 3; do
                    start=$(date +%s%N)
                    "${cmd[@]}" vision "$model" "$models/${filename[${projector[$m]}]}" "$inputs/clk1902.png" "$question" 2048 12 >"$log.$i.out" 2>"$log.$i"
                    echo "wall_ns=$(($(date +%s%N) - start))" >>"$log.$i"
                    check_reads "$log.$i"
                done
                ;;
            smol135|qwen2|lfm3|lfm8|cpm15)
                "${cmd[@]}" "$op" "$model" 512 >"$log" 2>&1
                check_reads "$log"
                ;;
            *) echo "Unknown measurement: $m" >&2; exit 2 ;;
        esac
        echo "$m $v complete"
    done
done
preflight "$d/post"
