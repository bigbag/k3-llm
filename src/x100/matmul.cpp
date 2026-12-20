#include "traits.h"
#include "quants.h"
#include "spacemit/ime_kernels.h"
#include "kquant.h"
#include <algorithm>
#include <cstring>

namespace {
// IME1 consumes four K8 slices per block, each interleaved across rows.
struct Rows { float scale[4]; int8_t q[4][4][8]; };
struct Panel { ggml_half scale[16]; int8_t q[4][16][8]; };
static_assert(sizeof(Rows) == 144 && sizeof(Panel) == 544);

bool accepts(int threads, const ggml_tensor * op) {
    if (threads != 1 || op->op != GGML_OP_MUL_MAT || op->type != GGML_TYPE_F32) return false;
    const auto w = op->src[0], x = op->src[1];
    // mtmd loads the projector directly into a plain CPU buffer. Never
    // reinterpret the decoder's already repacked weights as GGUF blocks.
    return w->type == GGML_TYPE_Q8_0 && x->type == GGML_TYPE_F32 && w->buffer &&
           ggml_backend_buffer_get_type(w->buffer) == ggml_backend_cpu_buffer_type() &&
           w->ne[1] % 16 == 0 && x->ne[1] >= 4 && ggml_is_matrix(w) && ggml_is_matrix(x) &&
           ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(op);
}

size_t workspace(const ggml_tensor * op) {
    const size_t blocks = op->src[0]->ne[0] / 32;
    return blocks * (sizeof(Panel) + sizeof(block_q8_0) + (op->ne[1] + 3) / 4 * sizeof(Rows));
}

void project(ggml_compute_params * params, ggml_tensor * op) {
    const auto w = static_cast<const block_q8_0 *>(op->src[0]->data);
    const auto x = static_cast<const float *>(op->src[1]->data);
    auto y = static_cast<float *>(op->data);
    const int64_t blocks = op->src[0]->ne[0] / 32, n = op->ne[0], m = op->ne[1];
    auto panel = static_cast<Panel *>(params->wdata);
    auto a = reinterpret_cast<Rows *>(panel + blocks);
    auto temp = reinterpret_cast<block_q8_0 *>(a + blocks * ((m + 3) / 4));

    // Keep GGML's division and FP16 scale rounding, not the IME1 decoder's
    // reciprocal multiply and FP32 scale. Overlap the last M4 for short tails.
    for (int64_t i = 0; i < m; i += 4) {
        const auto start = std::min(i, m - 4);
        for (int r = 0; r < 4; ++r) {
            quantize_row_q8_0(x + (start + r) * blocks * 32, temp, blocks * 32);
            for (int64_t k = 0; k < blocks; ++k) {
                auto & row = a[i / 4 * blocks + k];
                row.scale[r] = ggml_fp16_to_fp32(temp[k].d);
                for (int s = 0; s < 4; ++s) std::memcpy(row.q[s][r], temp[k].qs + 8*s, 8);
            }
        }
    }
    // Reuse one N16 panel across all image rows. No second projector copy.
    for (int64_t j = 0; j < n; j += 16) {
        for (int c = 0; c < 16; ++c) {
            for (int64_t k = 0; k < blocks; ++k) {
                const auto & b = w[(j + c) * blocks + k];
                panel[k].scale[c] = b.d;
                for (int s = 0; s < 4; ++s) std::memcpy(panel[k].q[s][c], b.qs + 8*s, 8);
            }
        }
        for (int64_t i = 0; i < m; i += 4) {
            spacemit_kernels::ime1::gemm_kernel_i8i8(32, reinterpret_cast<const uint8_t *>(a + i / 4 * blocks),
                reinterpret_cast<const uint8_t *>(panel), nullptr, y + std::min(i, m - 4) * n + j, 4, 16, blocks, n);
        }
    }
}
} // namespace

// Only the decoder opts into the compact layout. llama.cpp, including
// the reference in the same process, keeps canonical Q5_K/Q6_K weights.
extern "C" __attribute__((visibility("default"))) void k3_x100_pack_panels(ggml_tensor * t, const void * src) {
    GGML_ASSERT(ggml_is_matrix(t) && t->ne[1] >= 4 && !t->extra && ggml_is_contiguous(t));
    GGML_ASSERT(__riscv_vlenb() == 32);
    if (t->type == GGML_TYPE_Q5_K) {
        kquant::upload<kquant::Five>(t, static_cast<const block_q5_K *>(src));
    } else {
        GGML_ASSERT(t->type == GGML_TYPE_Q6_K);
        kquant::upload<kquant::Six>(t, static_cast<const block_q6_K *>(src));
    }
}

extern "C" bool x100_extra_work_size(int threads, const ggml_tensor * op, size_t * size) {
    if (kquant::packed(op)) {
        *size = kquant::workspace(op);
        return true;
    }
    if (!accepts(threads, op)) return ggml_cpu_extra_work_size(threads, op, size);
    *size = workspace(op);
    return true;
}

extern "C" bool x100_extra_compute_forward(ggml_compute_params * params, ggml_tensor * op) {
    if (kquant::packed(op)) {
        if (op->src[0]->type == GGML_TYPE_Q5_K) kquant::project<kquant::Five, kquant::AffineRows>(params, op);
        else kquant::project<kquant::Six, kquant::Rows>(params, op);
        return true;
    }
    if (params->use_ref || !accepts(params->nth, op)) return ggml_cpu_extra_compute_forward(params, op);
    GGML_ASSERT(params->wsize >= workspace(op));
    project(params, op);
    return true;
}
