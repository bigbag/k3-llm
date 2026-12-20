#pragma once
#include "traits.h"
#include "quants.h"
#include <riscv_vector.h>
#include <algorithm>
#include <cstring>
#include <type_traits>

namespace kquant {
// Four columns per panel. Each K32 contains four signed K8 slices:
// store three in bits 7:2, distributing the fourth over their spare bits.
struct Six {
    uint8_t q[8][3][4][8];
    int8_t scale[16][4];
    ggml_half d[4];
};
static_assert(sizeof(Six) == 4 * sizeof(block_q6_K));

// Two K32 groups occupy five registers. Each of the first four bytes
// holds one complete Q5 and the low three bits of its K8 partner.
// Register five supplies the missing two bits for each partner.
struct Five {
    uint8_t q[4][5][4][8];
    uint8_t minimum[32];
    uint8_t scale[4][4];
    ggml_half d[4], dmin[4];
};
static_assert(sizeof(Five) == 4 * sizeof(block_q5_K));

struct Rows { int8_t q[32][4][8]; float d[4]; };
struct AffineRows : Rows { int8_t lo[4][8], hi[4][8]; };
inline char packed_tag;

inline uint64_t load8(const void * p) {
    uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void pack(Six & panel, int col, const block_q6_K & b) {
    panel.d[col] = b.d;
    __riscv_vsse8_v_i8mf2(&panel.scale[0][col], 4, __riscv_vle8_v_i8mf2(b.scales, 16), 16);
    constexpr uint64_t ones = 0x0101010101010101ULL;
    for (int g = 0; g < 8; ++g) {
        const auto lo = b.ql + g / 4 * 64 + g % 2 * 32;
        const auto hi = b.qh + g / 4 * 32;
        auto slice = [&](int i) {
            auto low = (load8(lo + i * 8) >> (g / 2 % 2 * 4)) & (15 * ones);
            auto high = (load8(hi + i * 8) >> (g % 4 * 2)) & (3 * ones);
            return (low | (high << 4)) ^ (32 * ones); // unsigned GGUF to signed six-bit
        };
        const auto last = slice(3);
        for (int i = 0; i < 3; ++i) {
            const auto bytes = (slice(i) << 2) | ((last >> (2 * i)) & (3 * ones));
            std::memcpy(panel.q[g][i][col], &bytes, 8);
        }
    }
}

// IME1 always produces 4x4 dots. Decode only needs the first four lanes:
// load scales without broadcasting and pipeline the next K32 while the
// two independent K16 sums retire. Only combine them before FP conversion.
template<bool single = false>
inline auto dot(const Six & w, const Rows & x) {
    std::conditional_t<single, vint32m1_t, vint32m2_t> acc;
    const auto * a = x.q;
    const auto * b = w.q;
    const auto * s = w.scale;
    asm volatile(R"(
        vsetivli zero,%c[vl],e32,m%c[lmul],ta,ma
        .if %c[single]
        vmv.v.i v19,0
        vl2re8.v v4,(%[b])
        addi t0,%[b],64
        vl1re8.v v6,(t0)
        .endif
        vmv.v.i %[acc],0
        li t1,8
    1:
        .if %c[single]
        vle8.v v12,(%[s])
        addi t0,%[s],4
        vl4re8.v v0,(%[a])
        vle8.v v14,(t0)
        .else
        vl4re8.v v0,(%[a])
        vl2re8.v v4,(%[b])
        addi t0,%[b],64
        vl1re8.v v6,(t0)
        lw t2,0(%[s])
        lw t3,4(%[s])
        vmv.v.x v12,t2
        vmv.v.x v14,t3
        .endif
        vmv.v.i v8,0
        vmv.v.i v10,0
        vsetvli t0,zero,e8,m1,ta,ma
        vsra.vi v16,v4,2
        vsra.vi v17,v5,2
        vand.vi v4,v4,3
        vand.vi v5,v5,3
        vmadot v8,v0,v16
        vsra.vi v18,v6,2
        vsll.vi v4,v4,2
        vsll.vi v5,v5,4
        vsll.vi v6,v6,6
        vmadot v8,v1,v17
        vor.vv v7,v4,v5
        addi %[b],%[b],96
        vmadot v10,v2,v18
        vor.vv v7,v7,v6
        .if %c[single]
        addi t0,t1,-1
        beqz t0,2f
        vl2re8.v v4,(%[b])
        addi t0,%[b],64
        vl1re8.v v6,(t0)
    2:
        .endif
        vsra.vi v7,v7,2
        addi %[a],%[a],128
        vmadot v10,v3,v7
        vsetivli zero,%c[vl],e32,m%c[lmul],ta,ma
        vsext.vf4 v16,v12
        vsext.vf4 v18,v14
        addi %[s],%[s],8
        vmacc.vv %[acc],v16,v8
        addi t1,t1,-1
        .if %c[single]
        vmacc.vv v19,v18,v10
        bnez t1,1b
        vadd.vv %[acc],%[acc],v19
        .else
        vmacc.vv %[acc],v18,v10
        bnez t1,1b
        .endif
    )" : [acc] "=&vr"(acc), [a] "+&r"(a), [b] "+&r"(b), [s] "+&r"(s)
       : [single] "i"(single), [vl] "i"(single ? 4 : 16), [lmul] "i"(single ? 1 : 2)
       : "memory", "t0", "t1", "t2", "t3", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
           "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19");
    return acc;
}

inline void pack(Five & panel, int col, const block_q5_K & b) {
    panel.d[col] = b.d;
    panel.dmin[col] = b.dmin;
    constexpr uint64_t ones = 0x0101010101010101ULL;
    for (int pair = 0; pair < 4; ++pair) {
        uint64_t upper = 0;
        for (int i = 0; i < 4; ++i) {
            auto slice = [&](int offset) {
                const auto lo = load8(b.qs + pair * 32 + offset) >> (i / 2 * 4);
                const auto hi = load8(b.qh + offset) >> (pair * 2 + i / 2);
                return (lo & (15 * ones)) | ((hi & ones) << 4);
            };
            const int start = (i % 2) * 16;
            const auto a = slice(start), z = slice(start + 8);
            const auto bytes = (a << 3) | (z & (7 * ones));
            std::memcpy(panel.q[pair][i][col], &bytes, 8);
            upper |= ((z >> 3) & (3 * ones)) << (2 * i);
        }
        std::memcpy(panel.q[pair][4][col], &upper, 8);
    }
    // Low six bits: one minimum per K32, ordered by column for vmadot.
    // Spare bits: high scale bits, ordered by K32 for a four-column load.
    const auto s = b.scales;
    for (int g = 0; g < 8; ++g) {
        const int j = 8 * col + g;
        const int min = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
        panel.minimum[j] = (panel.minimum[j] & 192) | min;
        const int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
        panel.scale[g / 2][col] |= (scale & 15) << (4 * (g % 2));
        panel.minimum[g * 4 + col] |= (scale >> 4) << 6;
    }
}

template<class Panel, class Block>
void upload(ggml_tensor * t, const Block * w) {
    auto panels = static_cast<Panel *>(t->data);
    const int64_t blocks = t->ne[0] / QK_K;
    const int64_t full = t->ne[1] / 4 * 4;
    for (int64_t j = 0; j < full; j += 4) {
        for (int64_t k = 0; k < blocks; ++k) {
            auto & panel = panels[j / 4 * blocks + k];
            if constexpr (std::is_same_v<Panel, Five>) {
                std::memset(panel.minimum, 0, sizeof(panel.minimum));
                std::memset(panel.scale, 0, sizeof(panel.scale));
            }
            for (int c = 0; c < 4; ++c) pack(panel, c, w[(j + c) * blocks + k]);
        }
    }
    // Panels have the same byte footprint as four GGUF rows. Keep any
    // partial panel in GGUF order, without padding the vocabulary or logits.
    if (full < t->ne[1])
        std::memcpy(panels + full / 4 * blocks, w + full * blocks, (t->ne[1] - full) * t->nb[1]);
    t->extra = &packed_tag;
}

template<bool single = false>
inline auto dot(const Five & w, const AffineRows & x) {
    std::conditional_t<single, vint32m1_t, vint32m2_t> acc;
    const auto * a = x.q;
    const auto * b = w.q;
    const auto * hi = w.minimum;
    const auto * lo = w.scale;
    asm volatile(R"(
        vsetivli zero,%c[vl],e32,m%c[lmul],ta,ma
        vmv.v.i %[acc],0
        li t1,4
        li t2,0x0f0f0f0f
        li t3,0x30303030
        li t4,24
    1:
        vl8re8.v v0,(%[a])
        vl4re8.v v8,(%[b])
        addi t0,%[b],128
        vl1re8.v v12,(t0)
        lwu t0,0(%[lo])
        lwu t5,0(%[hi])
        lwu t6,4(%[hi])
        srli t5,t5,2
        srli t6,t6,2
        and t5,t5,t3
        and t6,t6,t3
        vmv.v.i v16,0
        vmv.v.i v18,0
        and a6,t0,t2
        srli t0,t0,4
        and t0,t0,t2
        or t5,t5,a6
        or t6,t6,t0
        vmv.v.x v20,t5
        vmv.v.x v22,t6
        vsetvli t0,zero,e8,m1,ta,ma
        vsrl.vi v13,v8,3
        vsrl.vi v14,v9,3
        vsrl.vi v15,v10,3
        vsrl.vi v24,v11,3
        vmadot v16,v0,v13
        vand.vi v8,v8,7
        vsll.vi v13,v12,3
        vmadot v18,v4,v15
        vand.vi v9,v9,7
        vsll.vi v15,v12,1
        vand.vx v13,v13,t4
        vand.vx v15,v15,t4
        vmadot v16,v2,v14
        vor.vv v8,v8,v13
        vmadot v18,v6,v24
        vor.vv v9,v9,v15
        vsrl.vi v13,v12,1
        vsrl.vi v14,v12,3
        vmadot v16,v1,v8
        vand.vi v10,v10,7
        vand.vi v11,v11,7
        vand.vx v13,v13,t4
        vand.vx v14,v14,t4
        vmadot v16,v3,v9
        vor.vv v10,v10,v13
        vor.vv v11,v11,v14
        addi %[a],%[a],256
        addi %[b],%[b],160
        vmadot v18,v5,v10
        addi %[lo],%[lo],4
        addi %[hi],%[hi],8
        vmadot v18,v7,v11
        vsetivli zero,%c[vl],e32,m%c[lmul],ta,ma
        vsext.vf4 v8,v20
        vsext.vf4 v10,v22
        vmacc.vv %[acc],v8,v16
        addi t1,t1,-1
        vmacc.vv %[acc],v10,v18
        bnez t1,1b
    )" : [acc] "=&vr"(acc), [a] "+&r"(a), [b] "+&r"(b), [hi] "+&r"(hi), [lo] "+&r"(lo)
       : [vl] "i"(single ? 4 : 16), [lmul] "i"(single ? 1 : 2)
       : "memory", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a6", "v0", "v1", "v2", "v3",
           "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
           "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24");
    return acc;
}

inline vint32m2_t correction(const Five & w, const AffineRows & x) {
    auto min = __riscv_vand_vx_u8m1(__riscv_vle8_v_u8m1(w.minimum, 32), 63, 32);
    auto lo = __riscv_vle8_v_i8m1(x.lo[0], 32);
    auto hi = __riscv_vle8_v_i8m1(x.hi[0], 32);
    auto a = __riscv_vmv_v_x_i32m2(0, 16), b = a;
    asm volatile("vsetvli t0,zero,e8,m1,ta,ma\nvmadot %0,%2,%4\nvmadot %1,%3,%4\nvsetvli t0,zero,e32,m2,ta,ma"
                 : "+&vr"(a), "+&vr"(b) : "vr"(lo), "vr"(hi), "vr"(min) : "t0");
    return __riscv_vadd_vv_i32m2(a, __riscv_vsll_vx_i32m2(b, 8, 16), 16);
}

inline vfloat32m1_t scales(const ggml_half * d, float xs) {
    auto halves = __riscv_vreinterpret_v_u16mf2_f16mf2(__riscv_vle16_v_u16mf2(d, 4));
    return __riscv_vfmul_vf_f32m1(__riscv_vfwcvt_f_f_v_f32m1(halves, 4), xs, 4);
}

template<class Panel, class Input>
inline void gemv(const Panel * w, const Input * x, int64_t blocks, float * dst, int64_t n) {
    for (int64_t j = 0; j < n; j += 4) {
        auto sum = __riscv_vfmv_v_f_f32m1(0, 4), bias = sum;
        for (int64_t k = 0; k < blocks; ++k, ++w) {
            auto acc = dot<true>(*w, x[k]);
            float xs = x[k].d[0];
            sum = __riscv_vfmacc_vv_f32m1(sum, scales(w->d, xs), __riscv_vfcvt_f_x_v_f32m1(acc, 4), 4);
            if constexpr (std::is_same_v<Panel, Five>) {
                auto offset = __riscv_vget_v_i32m2_i32m1(correction(*w, x[k]), 0);
                bias = __riscv_vfnmsac_vv_f32m1(bias, scales(w->dmin, xs), __riscv_vfcvt_f_x_v_f32m1(offset, 4), 4);
            }
        }
        if constexpr (std::is_same_v<Panel, Five>) sum = __riscv_vfadd_vv_f32m1(bias, sum, 4);
        __riscv_vse32(dst + j, __riscv_vlmul_trunc_v_f32m1_f32mf2(sum), 4);
    }
}

inline vfloat32m2_t scales(const ggml_half * d, vfloat32m2_t xs) {
    auto halves = __riscv_vreinterpret_v_u64m1_u16m1(__riscv_vmv_v_x_u64m1(load8(d), 4));
    auto ws = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vreinterpret_v_u16m1_f16m1(halves), 16);
    return __riscv_vfmul_vv_f32m2(ws, xs, 16);
}

template<class Panel, class Input>
inline void tile(const Panel * w, const Input * x, int64_t blocks, float * dst, int64_t stride, int count) {
    auto sum = __riscv_vfmv_v_f_f32m2(0, 16), bias = sum;
    const auto rows = __riscv_vsrl_vx_u32m2(__riscv_vid_v_u32m2(16), 2, 16);
    for (int64_t k = 0; k < blocks; ++k) {
        auto acc = dot(w[k], x[k]);
        auto xs = __riscv_vrgather_vv_f32m2(__riscv_vle32_v_f32m2(x[k].d, 4), rows, 16);
        sum = __riscv_vfmacc_vv_f32m2(sum, scales(w[k].d, xs), __riscv_vfcvt_f_x_v_f32m2(acc, 16), 16);
        // Match RVV's two independent FMA chains and single final addition.
        if constexpr (std::is_same_v<Panel, Five>) {
            auto offset = correction(w[k], x[k]);
            bias = __riscv_vfnmsac_vv_f32m2(bias, scales(w[k].dmin, xs), __riscv_vfcvt_f_x_v_f32m2(offset, 16), 16);
        }
    }
    if constexpr (std::is_same_v<Panel, Five>) sum = __riscv_vfadd_vv_f32m2(bias, sum, 16);
    for (int i = 0; i < count; ++i) {
        auto row = __riscv_vslidedown_vx_f32m2(sum, 4 * i, 16);
        __riscv_vse32(dst + i * stride, __riscv_vlmul_trunc_v_f32m2_f32mf2(row), 4);
    }
}

inline bool packed(const ggml_tensor * op) {
    return op->op == GGML_OP_MUL_MAT && op->src[0]->extra == &packed_tag;
}

inline size_t workspace(const ggml_tensor * op) {
    const size_t size = op->src[0]->type == GGML_TYPE_Q5_K ? sizeof(AffineRows) : sizeof(Rows);
    return op->src[0]->ne[0] / QK_K * (sizeof(block_q8_K) + (op->ne[1] + 3) / 4 * size);
}

template<class Panel, class Input>
inline void project(ggml_compute_params * params, ggml_tensor * op) {
    // A packed tensor must never fall through to the canonical GGUF dot.
    GGML_ASSERT(params->nth == 1 && params->wsize >= workspace(op));
    const auto input = op->src[1];
    GGML_ASSERT(input->type == GGML_TYPE_F32 && ggml_is_matrix(input) && input->nb[0] == sizeof(float));
    GGML_ASSERT(op->type == GGML_TYPE_F32 && ggml_is_contiguous(op));
    const auto w = static_cast<const Panel *>(op->src[0]->data);
    const auto x = static_cast<const char *>(input->data);
    auto y = static_cast<float *>(op->data);
    const int64_t blocks = input->ne[0] / QK_K, n = op->ne[0], m = op->ne[1];
    const int64_t full = n / 4 * 4;
    constexpr auto tail_dot = std::is_same_v<Panel, Five> ? ggml_vec_dot_q5_K_q8_K : ggml_vec_dot_q6_K_q8_K;
    auto rows = static_cast<Input *>(params->wdata);
    auto temp = reinterpret_cast<block_q8_K *>(rows + blocks * ((m + 3) / 4));
    for (int64_t i = 0; i < m; i += 4) {
        auto a = rows + i / 4 * blocks;
        for (int r = 0; r < 4; ++r) {
            // Reuse the last quantized row for unused IME1 lanes.
            if (i + r < m) {
                quantize_row_q8_K(reinterpret_cast<const float *>(x + (i + r) * input->nb[1]), temp, input->ne[0]);
                // Consume the same Q8_K row before the next row overwrites it.
                for (int64_t j = full; j < n; ++j) {
                    auto tail = static_cast<const char *>(op->src[0]->data) + j * op->src[0]->nb[1];
                    tail_dot(input->ne[0], y + (i + r) * n + j, 0, tail, 0, temp, 0, 1);
                }
            }
            for (int64_t k = 0; k < blocks; ++k) {
                a[k].d[r] = temp[k].d;
                if constexpr (std::is_same_v<Panel, Five>) {
                    // Split the signed K32 sum into two signed bytes for IME1.
                    for (int g = 0; g < 8; ++g) {
                        int s = temp[k].bsums[2 * g] + temp[k].bsums[2 * g + 1];
                        a[k].lo[r][g] = static_cast<int8_t>(s);
                        a[k].hi[r][g] = (s + 128) >> 8;
                    }
                }
                for (int j = 0; j < 32; ++j) std::memcpy(a[k].q[j][r], temp[k].qs + j * 8, 8);
            }
        }
    }
    if (m == 1) return gemv(w, rows, blocks, y, full);
    for (int64_t j = 0; j < full; j += 4) {
        for (int64_t i = 0; i < m; i += 4)
            tile(w + j / 4 * blocks, rows + i / 4 * blocks, blocks, y + i * n + j, n, std::min<int64_t>(4, m - i));
    }
}
} // namespace kquant
