#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
build=$root/build
sdk=${K3_SDK:-$build/sdk}
llama=$sdk/spacemit-llama.cpp.riscv64.0.2.7
spine=$sdk/spine-runtime.riscv64.0.7.5
includes=(-I"$root/src/engine" -I"$root/src/kernels" -I"$root/src/memory")
source "$root/scripts/models.sh"

usage() {
    cat <<'EOF'
Usage: ./k3.sh build | build-x100 | build-screened | memcheck [line|x100|a100|mixed|locality] | tops
       ./k3.sh memcheck {ranges|phase} SPLIT_GiB
       ./k3.sh test-q6 | test-q41 | test-sampling
       ./k3.sh {models|verify} [all|MODEL]
       ./k3.sh plan [all|MODEL] [context]  # screened estimate; defaults to 4096
       ./k3.sh compare MODEL [context]   # llama.cpp vs k3-llm: speed, peak RSS, logits
       ./k3.sh {chat|chat-sample} MODEL [context] [max_reply]
       ./k3.sh server MODEL [--host 127.0.0.1] [--port 8080] [--alias NAME] [--ctx-size 4096]
       ./k3.sh {decide|check-decision} MODEL [context] < requests.jsonl
       ./k3.sh {bench|replay|profile|depth|reference|check|check-cpu} MODEL [context]
       ./k3.sh {bench-greedy|reference-greedy} MODEL [context]
       ./k3.sh {vision|check-vision} {mini|ocr} IMAGE QUESTION [context] [max_reply]
       ./k3.sh {vision|check-vision} MODEL.gguf PROJECTOR.gguf IMAGE QUESTION [context] [max_reply]

On K3, run build, then models to fetch and verify the selected files:
  smol135 SmolLM2 135M Instruct Q4_K_M (context <= 8192)
  smol360 SmolLM2 360M Instruct Q4_K_M (context <= 8192)
  qwen06  Qwen3 0.6B Q4_K_M (context <= 40960)
  qwen08  Qwen3.5 0.8B Q4_K_M
  qwen2   Qwen3.5 2B UD-Q4_K_XL (base decoder only; no MTP)
  qwen4   Qwen3.5 4B Q4_K_M
  lfm350  LFM2.5 350M Q4_K_M (context <= 128000)
  lfm12   LFM2.5 1.2B Instruct Q6_K (context <= 128000)
  lfm26   LFM2.5 2.6B Q4_K_M (thinking)
  d1      LiquidAI d1-3B Q4_K_M (causal LFM2 decision model)
  d12     LiquidAI d1-2B Q4_K_M (LFM3 decision model, text/JSON only, A100)
  omni    LiquidAI d1-Omni-600M Q8_0 (bidirectional, text/JSON only, A100)
  omni2   LiquidAI d1-Omni-2B Q4_K_M (LFM3 decision model, text/JSON only, A100)
  lev     Interfaze Lev Q4_K_M (Qwen3.5 4B decision model)
  lfm8    LFM2 8B-A1B Q4_K_M (experimental MoE, context <= 128000)
  lfm3    LFM3 1.7B Q4_K_M (causal, mixed full/sliding attention; FP16 KV only)
  cpm1    MiniCPM5 1B Q4_K_M
  cpm2    MiniCPM5 2.6B Q4_K_M
  cpm15   MiniCPM5 15B-A2.5B Q4_K_M (experimental MoE, use replay instead of screened check)
  nan3    Nanbeige4.3 3B Q4_K_M (two loops; 128K KV alone needs 22 GiB)
  mini    MiniCPM-V 4.7 1B Q4_K_M + Q8_0 image projector
  ocr     MiniCPM-OCR 1.0 Q8_0 + Q8_0 projector; use a crop and "Text Recognition:"
MODEL can also be a compatible GGUF path. Default context 4096, max_reply 2048.
decide reads one System One request per line (text or JSON state, no media).
It outputs answers by question ID, without generation. One pass per question,
except Lev choice averages two passes with opposite option orders and
d12 and omni2 pack up to 16 questions per pass. Each packed prompt must fit
the requested context and the encoder limit of 16384 tokens.
{"state":"Please refund my order.","questions":{"refund":{"type":"noul","instructions":"Is a refund requested?"}}}
choice takes a criteria object of labels to descriptions; score takes an array
of 2..10 ordered levels. check-decision compares logits with llama.cpp.
Omni uses the SDK's 16384-token template budget and reads the rendered prompt
in one batch. The SDK can shorten state, questions and options to fit its
budgets. check-decision compares the selected head at every prompt position
with llama.cpp. For omni, d12 and omni2, the reference corrects SDK 0.2.7's
missing left convolution padding. d12 and omni2 project only the requested
labels and compare each one with full-vocabulary logits at every answer position.
Text graphs: dense llama, qwen3, looped nanbeige, short-conv lfm2/lfm3 and
gated qwen35. Requires native RoPE, causal attention and compatible weights;
MoE on lfm2moe and minicpm5_moe, sliding windows only on lfm3, no projection biases.
Use check with a new GGUF. Large MoE weights may exceed the screened pool.
At context 131072, cpm15 needs about 12.8 GiB for weights and FP16 KV.
Use K3_WORKERS=screened ./k3.sh chat cpm15 131072 on a 32 GiB board.
Screened check budgets for two copies; replay tests
repeatability, not agreement with llama.cpp. For cpm15 use compact, not K3_KV8=1.
K3_SWA_RING=1 bounds sliding KV on both the executor and llama.cpp reference
(512 rows for lfm3). Reordering attention after wrap can change logits vs
the default full-size cache. Full attention layers retain the entire prefix.
Chat uses plain ChatML turns, not a general Jinja renderer. It includes the
catalog SmolLM2 and Nanbeige default system messages after start or /reset.
test-sampling checks top-k IDs, probabilities and draws against the unfiltered
SDK on one X100. Requires the SDK from build, no model or A100 workers.
chat-sample uses full logits instead of greedy selection and draft verification.
It uses temperature 0.1, top-k 50 and repetition penalty 1.1 over the last 64
committed tokens, including prompt text. Seed 42 restarts on /reset, not on
/continue. Try it for lfm26 if greedy reasoning repeats; decode may be slower.
Chat reads one turn per line; /continue resumes a capped reply, /reset clears history.
A partial UTF-8 character is held until completed and discarded if the reply ends early.
On eight A100s, compatible dense, short-convolution and Gated DeltaNet GQA models
verify up to three predicted tokens from the current turn. Only greedy matches are emitted. Other graphs
and steps near a KV bucket or reply boundary use ordinary decoding.
K3_Q41_CORRECT=1 adds FP16 offset corrections to N32 Q4_K block projections
on A100 (one extra byte per 16 weights). This reduces rounding error, not
bit-exact CPU emulation. Compatible graphs still verify drafts. Use replay
to check stability; the SDK reference does not correct these offsets.
K3_Q6_DIRECT=1 keeps N32 Q6_K block projections in six bits on A100.
This saves weight memory and avoids SDK requantization. Prefill can be
slower. Use replay rather than check; the vocabulary layout is unchanged.
chat and plan select compact KV for full-attention G16 MoE models with
128-wide heads, at least two KV heads per layer, eight A100s and a context
of 8192 or more. Other chat models, chat-sample and tests default to FP16.
Use K3_KV8=fp16 to force FP16. See kv= in the plan or load report.
K3_KV8=1 experimentally compresses old K/V tiles during single-token decode
on eight A100s (aligned G2/G4 heads). The last 64–127 tokens remain FP16.
This reduces read traffic, not reserved RAM. It changes logits, disables
draft verification and restores FP16 rows before a new prompt.
K3_KV8=compact stores old tiles permanently in INT8 during prefill and
decode, with a 384-row FP16 ring. Requires eight A100s and G2/G4/G8/G16
with at least two KV heads throughout. G16 supports 64- and 128-wide heads.
Context lengths need no tile alignment.
It saves state memory and can change logits. Eligible dense, hybrid and G16
MoE models can verify compact drafts. Use K3_NEXTN=1 to try NextN on qwen2.
K3_PROMPT_DIR selects a private directory for one FP16 or compact text worker snapshot.
Use cache_prompt only for trusted input. See docs/server.md before enabling it.
After build, test-q6 checks direct Q6_K projections on eight A100s against
dequantized synthetic GGUF blocks without a model. It tests the installed
gemv.o, including single-token, draft and prefill batches.
test-q41 checks batched offset corrections against scalar FP32, including
shared inputs and all partial batches. It also needs eight A100s and no model.
compare verifies catalog weights first and defaults to 512 slots.
check, check-cpu and check-vision require finite, bit-identical logits.
On mismatch, rel_L2 and max_abs are diagnostics, not acceptance thresholds.
check also tests longer prefixes at 1024.
bench and reference fail on replay_drift: timed runs whose final logits differ
from warmup on the same tokens. This is not a comparison against another engine.
bench-greedy and reference-greedy use the same forced inputs but time token
selection too (no draft, chat formatting or printing). Each checks all winners
against its own full logits before reporting tokens/s. Not a bitwise drift test.
replay compares every logit bit after a 32-token prompt and each of 16 forced
decode steps against the first run, six times. Any drift fails, even if the
winning token is unchanged. Repeatability alone does not establish correctness.
A separate pass checks chat's greedy selection against the full vocabulary
at all 17 positions, including two-pass pruning on eligible Q6_K/Q8_0 heads.
With K3_KV8=compact, replay also compares prefill with and without intermediate
logits at positions 384, 385 and 512, across a ring wrap and a return to prefill.
depth uses a zero-filled KV prefix, not a document retrieval test.
build-x100 adds a host-only CPU backend (CMake, GCC 15, OpenMP).
K3_WORKERS=x100 selects one X100 with IME1 for Q4_K/Q5_K/Q6_K/Q8_0; check-cpu uses
the same core with canonical CPU weights. Both require build-x100 and run
memcheck x100 first (three 4 GiB RVV scans on CPU 4). This is an explicit
diagnostic mode, not a safe fallback for faulty RAM. Auto never selects it.
memcheck line runs scalar X100 reads without a model or SDK (1 and 8 threads).
It repeats the first activation line, then the stress and coupling patterns.
After errors, reread_errors counts bad words on a serial scan without rewriting.
memcheck also tests a larger sequence and memcpy. Any mismatch is a failure.
memcheck a100 tests 4, 6, 8 and 1 A100 on the same pages, freshly written
with the coupling line, stress line and original pair of activation lines.
memcheck mixed tests the activation pair on one A100 with and without a
separate X100 reading one word per fully populated cache line.
It alternates four 16 GiB scans using two 32 MiB buffers. Run on an idle board.
On errors it reports an X100 reread before refilling. Any mismatch fails.
memcheck ranges 20 compares physical addresses below 20 GiB with addresses
at or above it (example for a 32 GiB K3). The split is an absolute address.
It selects 32 MiB per side from a 512 MiB pool, tests 4, 6, 8 and 1 A100,
then verifies placement.
memcheck phase 20 uses the same physical split and sample sizes, but only
scalar X100 loads (rv64gc, no SDK). On the same pages it tests the coupling
line in both 256-byte halves of each 512-byte block (mask=3), only the first
(1), only the second (2) or neither (0); other halves use the inverse.
word_mask marks failing 64-bit word offsets. sampled_errors includes the
serial reread, not immediate retries. Exit 1: mismatch; 2: invalid scan.
memcheck locality crosses X100/A100 writes and four parallel RVV readers
on the same 32 MiB of 4 KiB pages (32 passes per trial, coupling pattern).
before/after/again/flushed are scalar X100 mismatches before parallel reads,
twice after them and after flushing the sample. Requires user Zicbom, 64-byte blocks.
repeated counts word addresses bad on both scalar rereads; same_rvv counts
how many also failed during RVV reads. Before the full flush, locality runs
cbo.flush on alternate cache lines containing repeated errors, then rereads
those words without rewriting. selected_bad and control_bad show bad/tested
words on flushed and untouched lines; 0/0 means no sample, not a pass.
errors counts RVV mismatches; distinct counts words; word_mask marks word
offsets in a 512-byte block. The table groups RVV-affected pages, RVV errors
and repeated scalar errors by absolute physical GiB, not channel or rank.
Any mismatch fails, even if the word reads correctly after a flush.
The ranges, phase and locality diagnostics invoke sudo -n for dd to read their
own pagemap. Run as your regular user. These tests do not configure inference;
clean samples do not establish a safe memory range.
low256/high256 count bad words in each half of aligned 512-byte blocks;
set_bits/cleared_bits are masks of all observed 0->1 and 1->0 changes.
On an A100 probe failure each affected worker reports its first mismatched
64-bit word: pass (from 1), byte offset within the 32 MiB sample, phase512
and word_xor. Sample offsets are not physical addresses.
tops runs checked register-only IME2 kernels on all eight A100 cores after build.
Sparse TOPS count dense-equivalent operations; nonzero_TOPS exclude skipped zeros.
K3_MODELS selects the model directory. K3_WORKERS=1..8 pins the count without a probe.
K3_WORKERS=auto tests 4, 6 and 8 A100 readers on separate 32 MiB samples.
All three patterns must pass for each group. Any error stops inference;
a clean single-core read cannot rule out corruption under load.
Auto also stress-tests weights and recurrent state before loading, each new graph
buffer before use, and new SDK workspace before accepting the graph result.
Each buffer probe uses 8, 4 and 6 readers. For up to 2 MiB of tested data,
each group flushes its cache lines before reading, so a small buffer cannot
pass solely on cached writes. Auto requires userspace Zicbom (64-byte blocks).
Long KV caches reserve the full address range (included in state=), but test
new rows in batches before first use. Resident memory can grow with the prompt;
reset reuses tested pages. This does not cover the external llama.cpp reference,
image encoder or every memory access. Clean probes do not establish reliability.
A buffer mismatch reports reader count, byte position within the allocation and aligned
512-byte block (phase512), plus byte XORs for the original A100 load,
the live comparison reference and an X100 reread. A clean reread still fails.
Auto is the default for chat, chat-sample and vision. Measurements and checks default to 8;
compare uses one count for all stages.
K3_WORKERS=screened (requires build-screened) is an explicit diagnostic, never
a fallback for auto. It selects 2 MiB blocks by A100 reads, runs all nine preflight
tests on the selected pool and checks the pool, workspace and decoder buffers.
It faults in the full KV allocation at startup. No sudo by default. Optionally
set K3_SCREEN_MIN_GIB to a measured positive physical address in GiB to exclude
lower pages. Only dd runs via sudo -n; the model runs as your user. Placement
is checked at allocation, not pinned. This setting applies only to screened.
rejected_MiB separates blocks below that floor (below_min_MiB) from eligible
blocks that failed a read check (read_failed_MiB). Each block counts once.
plan reads metadata, not weights. Lists installed catalog entries, including
the projector for mini/ocr. A GGUF path plans text only. Uses the selected KV
mode. fits is for the requested context; sized_context is clipped to the
native/CLI limit (16384 for decision encoders). max_context is a fixed-mode memory
estimate, not a quality or physical placement guarantee. No automatic truncation.
K3_MEMORY_PERCENT=1..100 (default 80) limits screened selection to that share
of MemAvailable, leaving at least 2 GiB for Linux. Includes rejected blocks,
weights, state, estimated scratch/shared allocations and 64 MiB SDK workspace;
not a process RSS cap. Before each 128 MiB batch, check actual free pages,
asking Linux once to reclaim the current GGUF's cache if needed.
Example: K3_MEMORY_PERCENT=50 K3_KV8=compact ./k3.sh plan cpm15 131072
Insufficient free pages or a mismatch stops the run. External reference and
projector buffers are not individually guarded. A pass does not make faulty
hardware safe. Not for compare or reference.
Example: K3_WORKERS=screened ./k3.sh check qwen08 512
EOF
}

select_workers() {
    local workers=${K3_WORKERS:-$1}
    if [[ $workers == auto ]]; then
        LD_LIBRARY_PATH=$spine/lib "$build/a100" preflight || exit 1
        export K3_GUARD_BUFFERS=1
        workers=8
    fi
    [[ $workers == x100 || $workers == screened || $workers =~ ^[1-8]$ ]] || {
        echo 'K3_WORKERS must be auto, screened, x100 or 1..8' >&2; exit 2;
    }
    export K3_WORKERS=$workers
}

if [[ ${1:-} == plan ]]; then
    (( $# <= 3 )) || { usage >&2; exit 2; }
    export K3_WORKERS=screened
    if [[ ${2-all} == all ]]; then
        found=0
        for id in $(printf '%s\n' "${!filename[@]}" | sort); do
            [[ $id != *projector && -r $models/${filename[$id]} ]] || continue
            if result=$("$root/k3.sh" plan "$id" "${@:3}"); then
                printf '%s %s\n' "$id" "$result"
                found=1
            else
                printf '%s: cannot plan with selected settings\n' "$id" >&2
            fi
        done
        (( found )) || { echo 'No installed models could be planned' >&2; exit 1; }
        exit 0
    fi
fi

for option in K3_Q41_CORRECT K3_Q6_DIRECT K3_KV8 K3_SWA_RING; do
    [[ -v $option ]] || continue
    if [[ $option == K3_KV8 ]]; then
        [[ $K3_KV8 != fp16 ]] || continue
        [[ $K3_KV8 == 1 || $K3_KV8 == compact ]] || { echo 'K3_KV8 must be fp16, 1, compact or unset' >&2; exit 2; }
    else
        [[ ${!option} == 1 ]] || { echo "$option must be 1 or unset" >&2; exit 2; }
    fi
    [[ $option != K3_SWA_RING ]] || continue
    case ${1:-} in
        compare|reference|reference-greedy|check|check-vision|check-decision|check-cpu)
            echo "$option differs from the SDK reference; unset $option or use replay" >&2; exit 2 ;;
    esac
    [[ ${K3_WORKERS:-} != x100 ]] || { echo "$option requires A100" >&2; exit 2; }
done

case ${1:-} in
    help|-h|--help) usage ;;
    server)
        shift
        exec uv run --offline --no-project python "$root/scripts/server.py" "$@"
        ;;
    models|verify)
        (( $# <= 2 )) || { usage >&2; exit 2; }
        catalog "$1" "${2:-all}"
        ;;
    compare)
        (( $# == 2 || $# == 3 )) || { usage >&2; exit 2; }
        [[ ${K3_WORKERS:-} != screened ]] || { echo 'compare cannot screen the external reference' >&2; exit 2; }
        if [[ -n $2 && $2 != *projector && -v filename[$2] ]]; then
            verify_file "$models/${filename[$2]}" "${digest[$2]}"
        fi
        select_workers 8
        for mode in reference bench check; do
            printf '\n%s %s context=%s\n' "$mode" "$2" "${3:-512}"
            "$root/k3.sh" "$mode" "$2" "${3:-512}"
        done
        ;;
    test-sampling)
        (( $# == 1 )) || { usage >&2; exit 2; }
        [[ -r $llama/include/llama.h ]] || { echo 'Run ./k3.sh build first' >&2; exit 1; }
        mkdir -p "$build"
        export LD_LIBRARY_PATH=$llama/lib:$spine/lib
        "${CXX:-g++}" -std=c++20 -O3 -Wall -Wextra "${includes[@]}" -I"$llama/include" "$root/tests/kernels/test-sampling.cpp" \
            -L"$llama/lib" -Wl,-rpath-link,"$llama/lib:$spine/lib" -lllama -o "$build/test-sampling"
        export GGML_SPACEMIT_BACKEND=0 SPACEMIT_DISABLE_TCM=1
        export SPACEMIT_PERFER_CORE_ARCH=5064 SPACEMIT_PERFER_CORE_ID=4
        exec taskset -c 4 "$build/test-sampling"
        ;;
    tops)
        export LD_LIBRARY_PATH=$spine/lib
        "${CXX:-g++}" -std=c++20 -O3 -Wall -Wextra -march=rv64gcv_zfh_zvfh_zba_zbb_xsmtvdotii \
            -isystem "$spine/include" "$root/tools/ime.cpp" -L"$spine/lib" -lspert -o "$build/ime"
        exec "$build/ime"
        ;;
    memcheck)
        if [[ ${2:-} == phase ]]; then
            (( $# == 3 )) || { usage >&2; exit 2; }
            mkdir -p "$build"
            "${CXX:-g++}" -std=c++20 -march=rv64gc -O3 -Wall -Wextra -fopenmp "${includes[@]}" "$root/tools/phase.cpp" -o "$build/phase"
            export OMP_DYNAMIC=false OMP_THREAD_LIMIT=8 OMP_PLACES=cores OMP_PROC_BIND=close
            exec taskset -c 0-7 "$build/phase" "$3"
        fi
        if [[ ${2:-} == a100 || ${2:-} == mixed || ${2:-} == ranges || ${2:-} == locality ]]; then
            if [[ $2 == ranges ]]; then
                (( $# == 3 )) || { usage >&2; exit 2; }
            else
                (( $# == 2 )) || { usage >&2; exit 2; }
            fi
            export LD_LIBRARY_PATH=$spine/lib
            if [[ $2 == a100 ]]; then exec "$build/a100"; fi
            exec "$build/a100" "${@:2}"
        fi
        mkdir -p "$build"
        "${CXX:-g++}" -std=c++20 -O3 -Wall -Wextra -fopenmp -fno-tree-vectorize "${includes[@]}" "$root/tools/memory.cpp" -o "$build/memory"
        if [[ ${2:-} == x100 ]]; then
            (( $# == 2 )) || { usage >&2; exit 2; }
            exec taskset -c 4 "$build/memory" x100
        fi
        export OMP_DYNAMIC=false OMP_THREAD_LIMIT=8
        exec "$build/memory" "${@:2}"
        ;;
    build|build-x100|build-screened)
        (cd "$root" && sha256sum -c vendor/SHA256SUMS)
        mkdir -p "$build"
        if [[ -z ${K3_SDK:-} ]]; then
            mkdir -p "$sdk"
            tar -C "$sdk" -xzf "$root/vendor/${llama##*/}.tar.gz"
            tar -C "$sdk" -xzf "$root/vendor/${spine##*/}.tar.gz"
        fi
        export LD_LIBRARY_PATH=$llama/lib:$spine/lib
        # The private kernel headers must match the SDK revision.
        rev=a6d4a241a9e875d96d299738b2e7bb471d520a7b
        archive=$root/vendor/$rev.tar.gz
        headers=llama.cpp-$rev/ggml/src/ggml-spacemit
        tar -C "$build" --strip-components=4 -xzf "$archive" \
            "$headers/spacemit-context.h" "$headers/rvv_kernels.h"
        cxx=("${CXX:-g++}" -std=c++20 -O3 -Wall -Wextra "${includes[@]}" -I"$llama/include")
        "${cxx[@]}" -fno-tree-vectorize -pthread -isystem "$spine/include" "$root/tools/a100.cpp" \
            -L"$spine/lib" -lspert -o "$build/a100"
        # Only the SPERT workers run IME2 code; keep the host and CPU check portable.
        for kernel in narrow gemv visual patch; do
            "${cxx[@]}" -march=rv64gcv_zfh_zvfh_zba_zbb_xsmtvdotii -idirafter "$build" -isystem "$spine/include" \
                -fno-tree-vectorize -c "$root/src/kernels/$kernel.cpp" -o "$build/$kernel.o"
        done
        # Use the SDK's own System One templates, label groups and calibration.
        x=$build/x100
        mkdir -p "$x/source"
        tar -C "$x/source" --strip-components=1 -xzf "$archive" --wildcards \
            "llama.cpp-$rev/common/*.h" "llama.cpp-$rev/tools/server/*.h" "llama.cpp-$rev/vendor/sheredom/subprocess.h" \
            "llama.cpp-$rev/tools/mtmd/*.h" "llama.cpp-$rev/tools/mtmd/mtmd-graph.cpp" \
            "llama.cpp-$rev/vendor/hash/sha256/*" "llama.cpp-$rev/vendor/hash/rotate-bits/*"
        # Override the pinned libmtmd patch and attention builders in this executable.
        # Cast dense K/V before permuting: SDK 0.2.7 sends strided casts to CPU.
        mtmd=$x/source/tools/mtmd
        {
            echo '#include <mtmd-graph.h>'
            echo 'ggml_tensor * patch_projection(ggml_context *, ggml_tensor *, ggml_tensor *, int);'
            sed -n '/^ggml_tensor \* mtmd_graph::build_inp()/,/^}/ {
                /ggml_tensor \* inp = ggml_conv_2d/,/inp = ggml_cont/ {
                    s/ggml_tensor \* inp =/inp =/
                    s/^/    /
                    /inp = ggml_conv_2d/i\
    auto inp = patch_projection(ctx0, model.patch_embeddings_0, inp_raw, patch_size);\
    if (!inp) {
                }
                /inp = ggml_cont(ctx0, ggml_transpose(ctx0, inp));/a\
    }
                p
            }' "$mtmd/mtmd-graph.cpp"
            echo 'void visual_attention(ggml_context *, ggml_tensor *, ggml_tensor *);'
            sed -n '/^ggml_tensor \* mtmd_graph::build_attn(/,/^}/ {
                /ggml_tensor \* k = ggml_permute/i\
    if (flash_attn_type == MTMD_FLASH_ATTN_TYPE_ENABLED) {\
        k_cur = ggml_cast(ctx0, k_cur, GGML_TYPE_F16);\
        v_cur = ggml_cast(ctx0, v_cur, GGML_TYPE_F16);\
    }
                /[kv] = ggml_cast(ctx0, [kv], GGML_TYPE_F16);/d
                /ggml_prec_set_acc(cur, GGML_PREC_F32);/a\
        if (!sinks) visual_attention(ctx0, cur, wo_b);
                p
            }' "$mtmd/mtmd-graph.cpp"
        } > "$build/vision-attn.cpp"
        if [[ $1 != build ]]; then
            tar -C "$x/source" --strip-components=1 -xzf "$archive" "llama.cpp-$rev/ggml"
        fi
        exe=$build/k3-llm
        extra=()
        if [[ $1 == build-screened ]]; then
            src=$x/source/ggml/src
            "${cxx[@]}" -fno-tree-vectorize -isystem "$spine/include" -I"$src" -I"$src/ggml-spacemit" \
                -c "$root/src/memory/screen.cpp" -o "$build/screen.o"
            extra=(-DK3_SCREENED "$build/screen.o")
            exe=$build/k3-screened
        fi
        "${cxx[@]}" -fopenmp -idirafter "$build" -isystem "$spine/include" "${extra[@]}" \
            -isystem "$x/source/common" -isystem "$x/source/tools/server" -isystem "$x/source/vendor" \
            -isystem "$mtmd" "$build/vision-attn.cpp" "$root/src/main.cpp" "$root/src/engine"/{decoder,vision}.cpp \
            -I"$x/source/vendor/hash" "$x/source/vendor/hash/sha256/sha256.c" \
            "$build"/{narrow,gemv,visual,patch}.o \
            -L"$llama/lib" -L"$spine/lib" -Wl,-rpath-link,"$llama/lib:$spine/lib" \
            -lllama-server-impl -lllama-common -lmtmd -lllama -lggml -lggml-base -lggml-cpu -lspert -o "$exe"
        if [[ $1 == build-x100 ]]; then
            cmake -S "$root/src/x100" -B "$x" -DSPERT_DIR="$spine" -DCMAKE_BUILD_TYPE=Release
            cmake --build "$x" --target ggml-cpu -j 6
            "${cxx[@]}" -fopenmp -fno-tree-vectorize "$root/tools/memory.cpp" -o "$x/memory"
        fi
        ;;
    plan|chat|chat-sample|decide|check-decision|bench|bench-greedy|replay|profile|depth|reference|reference-greedy|check|check-cpu|vision|check-vision|test-q6|test-q41|worker)
        unset K3_SCREEN_PROJECTOR K3_PROMPT_ID
        if [[ $1 == worker ]]; then
            [[ $# == 3 && $2 =~ ^[a-z0-9]+$ && -v filename[$2] && $2 != *projector ]] ||
                { echo 'Expected worker MODEL_ID CONTEXT' >&2; exit 2; }
            case $2 in
                omni|omni2|d1|d12|lev) set -- worker-decision "$2" "$3" ;;
                *) if [[ -v projector[$2] ]]; then set -- worker-vision "$2" "$3"; fi ;;
            esac
            if [[ $1 == worker && -n ${K3_PROMPT_DIR:-} ]]; then
                [[ ${K3_KV8:-fp16} != 1 && ${K3_WORKERS:-auto} != x100 ]] ||
                    { echo 'Disk snapshots require FP16 or compact KV and A100' >&2; exit 2; }
                verify_file "$models/${filename[$2]}" "${digest[$2]}"
                snapshot_model=${digest[$2]}
            fi
        fi
        if [[ $1 == test-q* ]]; then
            (( $# == 1 )) || { usage >&2; exit 2; }
            [[ ${K3_WORKERS:-8} == 8 ]] || { echo "$1 requires K3_WORKERS=8" >&2; exit 2; }
        fi
        if [[ -n ${2:-} && $2 != *projector && -v filename[$2] ]]; then
            args=("$models/${filename[$2]}")
            if [[ $1 == plan && -v projector[$2] ]]; then
                export K3_SCREEN_PROJECTOR=$models/${filename[${projector[$2]}]}
            fi
            if [[ $1 == *vision ]]; then
                [[ -v projector[$2] ]] || { echo 'Vision requires mini, ocr or explicit model and projector files' >&2; exit 2; }
                args+=("$models/${filename[${projector[$2]}]}")
            fi
            for path in "${args[@]}"; do
                [[ -r $path ]] || { echo "Missing $path; run ./k3.sh models $2" >&2; exit 1; }
            done
            set -- "$1" "${args[@]}" "${@:3}"
        fi
        export LD_LIBRARY_PATH=$llama/lib:$spine/lib OMP_NUM_THREADS=8
        case $1 in
            check-cpu) export K3_WORKERS=x100 ;;
            chat|chat-sample|decide|vision|worker|worker-vision|worker-decision) select_workers auto ;;
            *) select_workers 8 ;;
        esac
        exe=$build/k3-llm
        if [[ $1 == test-q* ]]; then
            [[ -r $build/gemv.o ]] || { echo 'Run ./k3.sh build first' >&2; exit 1; }
            exe=$build/$1
            "${CXX:-g++}" -std=c++20 -O3 -Wall -Wextra -fno-tree-vectorize \
                -I"$llama/include" -idirafter "$build" -isystem "$spine/include" \
                "${includes[@]}" "$root/tests/kernels/$1.cpp" "$build/gemv.o" -L"$llama/lib" -L"$spine/lib" \
                -Wl,-rpath-link,"$llama/lib:$spine/lib" -lllama -lggml -lggml-base -lspert -o "$exe"
        fi
        if [[ $K3_WORKERS == screened ]]; then
            [[ $1 != reference && $1 != reference-greedy ]] || { echo 'Cannot screen the external reference' >&2; exit 2; }
            exe=$build/k3-screened
            [[ -x $exe ]] || { echo 'Run ./k3.sh build-screened first' >&2; exit 1; }
            # CPU and device spell THP differently; both default to it.
            unset SPACEMIT_MEM_BACKEND
            export K3_WORKERS=8 K3_SCREEN_MODE=$1
            if [[ $1 == *vision ]]; then export K3_SCREEN_PROJECTOR=${3:-}; fi
        fi
        if [[ $K3_WORKERS == x100 ]]; then
            x=$build/x100
            if [[ ! -r $x/lib/libggml-cpu.so.1 || ! -x $x/memory ]]; then
                echo 'Run ./k3.sh build-x100 first' >&2
                exit 1
            fi
            export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OMP_DYNAMIC=false
            export GGML_SPACEMIT_BACKEND=0 SPACEMIT_DISABLE_TCM=1
            export SPACEMIT_PERFER_CORE_ARCH=5064 SPACEMIT_PERFER_CORE_ID=4
            taskset -c 4 "$x/memory" x100 || { echo 'X100 preflight failed; refusing inference' >&2; exit 1; }
            echo 'X100 diagnostic mode: a clean probe does not guarantee reliable memory' >&2
            export LD_LIBRARY_PATH=$x/lib:$LD_LIBRARY_PATH
            exec taskset -c 4 "$build/k3-llm" "$@"
        else
            workers=$K3_WORKERS
            # Keep adjacent IME2 partners on the same L2, spread pairs
            # across both A100 clusters when using fewer than eight cores.
            cores=(8 9 12 13 10 11 14 15)
            if (( workers == 8 )); then cores=(8 9 10 11 12 13 14 15); fi
            export GGML_SPACEMIT_BACKEND=1 GGML_SPACEMIT_WORKERS=$workers OMP_NUM_THREADS=$workers
            export SPACEMIT_PERFER_CORE_ARCH=A064
            SPACEMIT_PERFER_CORE_ID=$(IFS=,; echo "${cores[*]:0:workers}")
            export SPACEMIT_PERFER_CORE_ID
        fi
        if [[ $1 == worker && -n ${K3_PROMPT_DIR:-} ]]; then
            binary=$(sha256sum < "$exe")
            export K3_PROMPT_ID="$snapshot_model:${binary%% *}:$3:$workers:${K3_KV8:-fp16}:${K3_Q41_CORRECT:-}:${K3_Q6_DIRECT:-}:${K3_NEXTN:-}"
        fi
        exec "$exe" "$@"
        ;;
    *) usage >&2; exit 2 ;;
esac
