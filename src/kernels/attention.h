#pragma once
#include "kv8.h"
#include <rvv_kernels.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace attention {
using Half = _Float16;

// Transpose eight rows of 64 halves. Nonzero rows interleave K8 groups
// into panels of that height. Zero interleaves individual halves and
// writes two banks, pitch halves apart.
template<int rows>
inline void pack8(Half * dst, const Half * src, int stride, int pitch = 0) {
    static_assert(rows == 0 || rows == 8 || rows == 16 || rows == 32);
    asm volatile(R"(
            vsetvli t0,zero,e16,m1,ta,ma
            .irp reg,0,1,2,3,4,5,6,7
            vle16.v v\reg,(%[p])
            add %[p],%[p],%[step]
            .endr
            smt.vpack.vv v8,v0,v1,%[a]
            smt.vpack.vv v10,v2,v3,%[a]
            smt.vpack.vv v12,v4,v5,%[a]
            smt.vpack.vv v14,v6,v7,%[a]
            vsetvli t0,zero,e32,m1,ta,ma
            smt.vpack.vv v0,v8,v10,%[b]
            smt.vpack.vv v2,v12,v14,%[b]
            smt.vpack.vv v4,v9,v11,%[b]
            smt.vpack.vv v6,v13,v15,%[b]
            vsetvli t0,zero,e64,m1,ta,ma
            smt.vpack.vv v8,v0,v2,%[c]
            smt.vpack.vv v10,v1,v3,%[c]
            smt.vpack.vv v12,v4,v6,%[c]
            smt.vpack.vv v14,v5,v7,%[c]
            .if %[a]
            .irp reg,8,9,10,11,12,13,14,15
            vs1r.v v\reg,(%[lo])
            addi %[lo],%[lo],%[step_out]
            .endr
            .else
            vs4r.v v8,(%[lo])
            vs4r.v v12,(%[hi])
            .endif
    )" : [p] "+&r"(src), [lo] "+&r"(dst)
       : [step] "r"(stride * sizeof(Half)), [hi] "r"(dst + pitch), [step_out] "i"(rows * 16),
         [a] "i"(rows ? 1 : 0), [b] "i"(rows ? 2 : 0), [c] "i"(rows ? 3 : 0)
       : "t0", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
         "v12", "v13", "v14", "v15");
}

// Segmented stores handle the visible tail without reading masked rows.
inline void transpose_tail(Half * dst, const Half * src, int stride, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const Half * row = src + i * stride;
        vfloat16m1x8_t rows = {};
        rows = __riscv_vset_v_f16m1_f16m1x8(rows, 0, __riscv_vle16_v_f16m1(row, 64));
        rows = __riscv_vset_v_f16m1_f16m1x8(rows, 1, __riscv_vle16_v_f16m1(row + stride, 64));
        rows = __riscv_vset_v_f16m1_f16m1x8(rows, 2, __riscv_vle16_v_f16m1(row + 2 * stride, 64));
        rows = __riscv_vset_v_f16m1_f16m1x8(rows, 3, __riscv_vle16_v_f16m1(row + 3 * stride, 64));
        rows = __riscv_vset_v_f16m1_f16m1x8(rows, 4, __riscv_vle16_v_f16m1(row + 4 * stride, 64));
        rows = __riscv_vset_v_f16m1_f16m1x8(rows, 5, __riscv_vle16_v_f16m1(row + 5 * stride, 64));
        rows = __riscv_vset_v_f16m1_f16m1x8(rows, 6, __riscv_vle16_v_f16m1(row + 6 * stride, 64));
        rows = __riscv_vset_v_f16m1_f16m1x8(rows, 7, __riscv_vle16_v_f16m1(row + 7 * stride, 64));
        __riscv_vssseg8e16_v_f16m1x8(dst + i, 64 * sizeof(Half), rows, 64);
    }
    for (; i < n; ++i)
        __riscv_vsse16(dst + i, 64 * sizeof(Half), __riscv_vle16_v_f16m1(src + i * stride, 64), 64);
}

template<int D>
struct Scratch {
    static constexpr int groups = 8;
    Half tmp[D * 64], keys[D * 64], q[groups][D], acc[groups][D];
    float scores[groups][64], wide_q[groups][D];
    float sum[groups], peak[groups];
};

// Keep vpack's register clobbers out of the QK/PV loop. Inlining this
// tile increases stack traffic on GCC 15, notably for D128 with two queries.
template<int D>
[[gnu::noinline]] void transpose_tile(Scratch<D> & s, const Half * src, int stride, int n) {
    if (n < 64) {
        for (int d = 0; d < D; d += 64)
            transpose_tail(s.keys + d * 64, src + d, stride, n);
        return;
    }
    // For wide contiguous heads, stream each row once into TCM rather
    // than fetching separate 128-byte stripes from DRAM on each pass.
    if (D > 64 && stride == D) {
        for (int i = 0; i < D * 64; i += 512)
            __riscv_vse16(s.keys + i, __riscv_vle16_v_f16m8(src + i, 512), 512);
        src = s.keys;
    }
    // Transpose within 8x8 blocks, then transpose the grid of blocks.
    // Finish reading the entire tile before overwriting the staging area.
    for (int d = 0; d < D; d += 64)
        for (int i = 0; i < 64; i += 8)
            pack8<0>(s.tmp + d * 64 + i * 64, src + i * stride + d, stride, 256);
    for (int d = 0; d < D; d += 64)
        for (int i = 0; i < 64; i += 8)
            pack8<8>(s.keys + d * 64 + i * 64, s.tmp + d * 64 + i * 8, 512);
}

template<int D>
inline auto load(const Half * p) {
    if constexpr (D == 64) return __riscv_vle16_v_f16m1(p, D);
    else if constexpr (D == 128) return __riscv_vle16_v_f16m2(p, D);
    else return __riscv_vle16_v_f16m4(p, D);
}

// Each job shares one head (or one head/chunk) across up to eight
// queries. A three-row tail is a pair and a single on the same worker.
template<int G, class Run>
inline void query_blocks(ggml::spacemit::context & ctx, int rows, int units, Run run) {
    constexpr int block = 8 / G;
    const int jobs = (rows + block - 1) / block * units;
    for (int i = ctx.ith; i < jobs; i += ctx.nth) {
        const int unit = i % units;
        int row = i / units * block;
        if (row + block <= rows) {
            run.template operator()<block>(row, unit);
        } else {
            if constexpr (block == 4) {
                if (row + 2 <= rows) {
                    run.template operator()<2>(row, unit);
                    row += 2;
                }
            }
            if (row < rows) run.template operator()<1>(row, unit);
        }
    }
}

// The SDK's unpaired head uses vfredusum and a per-token softmax.
// A100 reduces four interleaved FP32 sums as (0+1)+(2+3). Reproduce
// that order across a tile of keys, sharing its transpose with any pair.
template<int D>
void single_tile(Scratch<D> & s, int h, const Half * columns, const Half * values, int stride, int n) {
    // D256 uses two independent VLMAX reductions, then one FP32 add.
    auto reduce = [&](int start) {
        auto a0 = __riscv_vfmv_v_f_f32m2(0, n), a1 = a0, a2 = a0, a3 = a0;
        for (int d = start; d < start + std::min(D, 128); d += 4) {
            a0 = __riscv_vfwmacc(a0, s.q[h][d],     __riscv_vle16_v_f16m1(columns + d * 64, n), n);
            a1 = __riscv_vfwmacc(a1, s.q[h][d + 1], __riscv_vle16_v_f16m1(columns + (d + 1) * 64, n), n);
            a2 = __riscv_vfwmacc(a2, s.q[h][d + 2], __riscv_vle16_v_f16m1(columns + (d + 2) * 64, n), n);
            a3 = __riscv_vfwmacc(a3, s.q[h][d + 3], __riscv_vle16_v_f16m1(columns + (d + 3) * 64, n), n);
        }
        return __riscv_vfadd(__riscv_vfadd(a0, a1, n), __riscv_vfadd(a2, a3, n), n);
    };
    auto dot = reduce(0);
    if constexpr (D == 256) dot = __riscv_vfadd(dot, reduce(128), n);
    auto & scores = s.scores[h];
    auto & peak = s.peak[h];
    auto & sum = s.sum[h];
    __riscv_vse32(scores, __riscv_vfmul(dot, 1.f / std::sqrt(float(D)), n), n);
    for (int j = 0; j < n; ++j) {
        const float score = scores[j];
        if (score > peak) {
            float scale = std::exp(peak - score);
            peak = score;
            // Negative (including -0) tags a rescale followed by unit weight.
            scores[j] = -scale;
            sum = std::fma(sum, scale, 1.f);
        } else {
            scores[j] = std::exp(score - peak);
            sum += scores[j];
        }
    }
    auto a = load<D>(s.acc[h]);
    for (int j = 0; j < n; ++j) {
        float weight = scores[j];
        if (std::signbit(weight)) {
            a = __riscv_vfmul(a, Half(-weight), D);
            weight = 1;
        }
        a = __riscv_vfmacc(a, Half(weight), load<D>(values + j * stride), D);
    }
    __riscv_vse16(s.acc[h], a, D);
}

// Signed bytes followed by FP32 scales. K is transposed (one scale
// per coordinate), V stays token-major. Each worker owns the entire
// region being compacted and processes its tiles in ascending order.
template<int N>
inline float encode(const Half * src, int8_t * dst) {
    auto x = load<N>(src);
    auto zero = __riscv_vfmv_s_f_f16m1(0, 1);
    float peak = __riscv_vfmv_f(__riscv_vfredmax(__riscv_vfabs(x, N), zero, N));
    float scale = peak / 127.f;
    for (int d = 0; d < N; d += 64) {
        auto f = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(src + d, 64), 64);
        auto i = __riscv_vfncvt_x_f_w_i16m1(__riscv_vfmul(f, peak ? 127.f / peak : 0.f, 64), 64);
        __riscv_vse8(dst + d, __riscv_vncvt_x_x_w_i8mf2(i, 64), 64);
    }
    return scale;
}

template<int D>
inline void encode_tile(Scratch<D> & s, const Half * k, const Half * v, int8_t * kb, int8_t * vb) {
    transpose_tile(s, k, D, 64);
    auto ks = reinterpret_cast<float *>(kb + 64 * D);
    for (int d = 0; d < D; ++d) ks[d] = encode<64>(s.keys + d * 64, kb + d * 64);
    // In-place compression must defer scales until all V rows are read.
    float scales[64];
    for (int r = 0; r < 64; ++r) scales[r] = encode<D>(v + r * D, vb + r * D);
    std::memcpy(vb + 64 * D, scales, sizeof(scales));
}

template<int D>
[[gnu::noinline]] void compress(Scratch<D> & s, Half * k, Half * v, int first, int end, bool dense) {
    for (int t = first; t < end; t += 64) {
        auto kb = reinterpret_cast<int8_t *>(k) + kv8::offset<D, true>(t / 64, dense);
        auto vb = reinterpret_cast<int8_t *>(v) + kv8::offset<D, false>(t / 64, dense);
        encode_tile(s, k + t * D, v + t * D, kb, vb);
    }
}

template<int D>
inline auto expand(const int8_t * p) {
    if constexpr (D == 64) return __riscv_vfwcvt_f_x_v_f16m1(__riscv_vle8_v_i8mf2(p, D), D);
    else if constexpr (D == 128) return __riscv_vfwcvt_f_x_v_f16m2(__riscv_vle8_v_i8m1(p, D), D);
    else return __riscv_vfwcvt_f_x_v_f16m4(__riscv_vle8_v_i8m2(p, D), D);
}

// Consecutive rows see one more token each. A nonzero begin resumes
// online softmax with the FP32 peaks/sums and FP16 PV from the cold scan.
template<int G, int D, int Rows = 1, bool bytes = false, bool ring = false>
void accumulate(const float * query, const Half * keys, const Half * values, int stride,
                int tokens, Scratch<D> & s, Half * cache = nullptr, int packed = 0,
                int row_stride = 0, int limit = INT32_MAX, int begin = 0, int split_start = -1,
                bool resume = false) {
    static_assert(G == 2 || G == 4 || G == 8 ||
                  (Rows == 1 && (G == 1 || G == 3 || G == 5)));
    static_assert(G % Rows == 0);
    constexpr int paired = G & ~1;
    constexpr int heads = G / Rows;
    const float scale = 1.f / std::sqrt(float(D));
    auto & sum = s.sum;
    auto & peak = s.peak;
    if (!begin && !resume) for (int j = 0; j < G; ++j) {
        peak[j] = -INFINITY;
        sum[j] = 0;
        for (int d = 0; d < D; d += 64) {
            auto q = __riscv_vle32_v_f32m2(query + j / heads * row_stride + j % heads * D + d, 64);
            __riscv_vse16(s.q[j] + d, __riscv_vfncvt_f_f_w_f16m1(q, 64), 64);
            __riscv_vse16(s.acc[j] + d, __riscv_vfmv_v_f_f16m1(0, 64), 64);
        }
    }
    // Share each key conversion across the group instead of widening in
    // every FMA. Keep the original FP16 rounding of Q, including after scales.
    if constexpr (!bytes && G == 8) if (!resume) {
        for (int j = 0; j < G; ++j)
            for (int d = 0; d < D; d += 64)
                __riscv_vse32(s.wide_q[j] + d, __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(s.q[j] + d, 64), 64), 64);
    }
    // A causal edge can fall inside a split. Clamp the last row to the
    // split boundary without moving the first row's causal position.
    const int end = std::min(limit, tokens + Rows - 1);
    for (int start = begin; start < end; start += 64) {
        const int n = std::min(64, end - start);
        const Half * columns = s.keys;
        const int logical = std::max(0, split_start) + start;
        const int row = ring ? logical % kv8::ring_rows : start;
        const int8_t * kb = nullptr, * vb = nullptr;
        if constexpr (bytes) {
            static_assert(Rows == 1 && (G == 2 || G == 4 || (ring && G == 8)));
            kb = reinterpret_cast<const int8_t *>(keys) + kv8::offset<D, true>(logical / 64, ring || split_start < 0);
            vb = reinterpret_cast<const int8_t *>(values) + kv8::offset<D, false>(logical / 64, ring || split_start < 0);
            // Scale Q once per tile, outside the D-wide dot loop.
            auto ks = reinterpret_cast<const float *>(kb + 64 * D);
            for (int j = 0; j < G; ++j) {
                for (int d = 0; d < D; d += 64) {
                    auto q = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(s.q[j] + d, 64), 64);
                    auto scaled = __riscv_vfmul(q, __riscv_vle32_v_f32m2(ks + d, 64), 64);
                    auto rounded = __riscv_vfncvt_f_f_w_f16m1(scaled, 64);
                    __riscv_vse32(s.wide_q[j] + d, __riscv_vfwcvt_f_f_v_f32m2(rounded, 64), 64);
                }
            }
        } else if (start < packed) {
            columns = keys + start * D;
        } else {
            transpose_tile(s, keys + row * stride, stride, n);
            // Only overwrite a full tile after all its rows are in TCM.
            // SET_ROWS can keep appending to the ordinary row-major tail.
            if (cache && n == 64) {
                for (int i = 0; i < D * 64; i += 512)
                    __riscv_vse16(cache + start * D + i, __riscv_vle16_v_f16m8(s.keys + i, 512), 512);
            }
        }
        if constexpr (G % 2) {
            single_tile(s, paired, columns, values + start * stride, stride, n);
            if constexpr (G == 1) continue;
        }
        auto q0 = __riscv_vfmv_v_f_f32m2(0, n), q1 = q0, q2 = q0, q3 = q0;
        auto q4 = q0, q5 = q0, q6 = q0, q7 = q0;
        for (int d = 0; d < D; ++d) {
            auto k = [&] {
                if constexpr (bytes) {
                    auto raw = __riscv_vle8_v_i8mf2(kb + d * 64, n);
                    return __riscv_vfcvt_f_x_v_f32m2(__riscv_vsext_vf4_i32m2(raw, n), n);
                } else if constexpr (G == 8) {
                    return __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(columns + d * 64, n), n);
                } else return __riscv_vle16_v_f16m1(columns + d * 64, n);
            }();
            auto dot = [&](vfloat32m2_t a, int j) {
                if constexpr (bytes || G == 8) return __riscv_vfmacc(a, s.wide_q[j][d], k, n);
                else return __riscv_vfwmacc(a, s.q[j][d], k, n);
            };
            q0 = dot(q0, 0);
            q1 = dot(q1, 1);
            if constexpr (G >= 4) {
                q2 = dot(q2, 2);
                q3 = dot(q3, 3);
            }
            if constexpr (G == 8) {
                q4 = dot(q4, 4);
                q5 = dot(q5, 5);
                q6 = dot(q6, 6);
                q7 = dot(q7, 7);
            }
        }
        __riscv_vse32(s.scores[0], __riscv_vfmul(q0, scale, n), n);
        __riscv_vse32(s.scores[1], __riscv_vfmul(q1, scale, n), n);
        if constexpr (G >= 4) {
            __riscv_vse32(s.scores[2], __riscv_vfmul(q2, scale, n), n);
            __riscv_vse32(s.scores[3], __riscv_vfmul(q3, scale, n), n);
        }
        if constexpr (G == 8) {
            __riscv_vse32(s.scores[4], __riscv_vfmul(q4, scale, n), n);
            __riscv_vse32(s.scores[5], __riscv_vfmul(q5, scale, n), n);
            __riscv_vse32(s.scores[6], __riscv_vfmul(q6, scale, n), n);
            __riscv_vse32(s.scores[7], __riscv_vfmul(q7, scale, n), n);
        }
        // The transpose scratch is dead until the next tile. Reduce in
        // FP32 before narrowing a whole vector of PV weights at once.
        auto weights = [&](int j) { return s.tmp + j * 64; };
        for (int j = 0; j < paired; ++j) {
            using namespace spacemit_kernels::rvv::detail;
            const int active = Rows == 1 ? n : std::min(n, tokens + j / heads - start);
            if (active <= 0) continue;
            auto score = __riscv_vle32_v_f32m2(s.scores[j], active);
            auto seed = __riscv_vfmv_s_f_f32m1(peak[j], 1);
            float high = __riscv_vfmv_f(__riscv_vfredmax(score, seed, active));
            if (high > peak[j]) {
                float rescale = std::exp(peak[j] - high);
                peak[j] = high;
                sum[j] *= rescale;
                __riscv_vse16(s.acc[j], __riscv_vfmul(load<D>(s.acc[j]), Half(rescale), D), D);
            }
            auto prob = rvv_expf_approx_f32m2(__riscv_vfsub(score, peak[j], active), active);
            sum[j] += reduce_sum_f32m2_vlen1024(prob, active);
            if constexpr (bytes) {
                auto vs = reinterpret_cast<const float *>(vb + 64 * D);
                prob = __riscv_vfmul(prob, __riscv_vle32_v_f32m2(vs, active), active);
            }
            __riscv_vse16(weights(j), __riscv_vfncvt_f_f_w_f16m1(prob, active), active);
        }
        // Eight D256 accumulators would occupy all 32 RVV registers.
        // Keep QK shared, but consume V in two passes for this geometry.
        constexpr int lanes = D == 256 && G == 8 ? 4 : paired;
        const int common = Rows == 1 ? n : std::min(n, tokens - start);
        for (int base = 0; base < paired; base += lanes) {
            auto * acc = s.acc + base;
            auto a0 = load<D>(acc[0]), a1 = load<D>(acc[1]);
            auto a2 = a0, a3 = a1, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            if constexpr (lanes >= 4) {
                a2 = load<D>(acc[2]);
                a3 = load<D>(acc[3]);
            }
            if constexpr (lanes == 8) {
                a4 = load<D>(acc[4]);
                a5 = load<D>(acc[5]);
                a6 = load<D>(acc[6]);
                a7 = load<D>(acc[7]);
            }
            auto update = [&](int t, auto v, int skip = 0) {
                if (skip <= base)     a0 = __riscv_vfmacc(a0, weights(base)[t], v, D);
                if (skip <= base + 1) a1 = __riscv_vfmacc(a1, weights(base + 1)[t], v, D);
                if constexpr (lanes >= 4) {
                    if (skip <= base + 2) a2 = __riscv_vfmacc(a2, weights(base + 2)[t], v, D);
                    if (skip <= base + 3) a3 = __riscv_vfmacc(a3, weights(base + 3)[t], v, D);
                }
                if constexpr (lanes == 8) {
                    if (skip <= base + 4) a4 = __riscv_vfmacc(a4, weights(base + 4)[t], v, D);
                    if (skip <= base + 5) a5 = __riscv_vfmacc(a5, weights(base + 5)[t], v, D);
                    if (skip <= base + 6) a6 = __riscv_vfmacc(a6, weights(base + 6)[t], v, D);
                    if (skip <= base + 7) a7 = __riscv_vfmacc(a7, weights(base + 7)[t], v, D);
                }
            };
            // Overlap consecutive loads without reassociating FP16 additions.
            auto value = [&](int r) {
                if constexpr (bytes) return expand<D>(vb + r * D);
                else return load<D>(values + (row + r) * stride);
            };
            int t = 0;
            for (; t + 1 < common; t += 2) {
                auto v0 = value(t);
                auto v1 = value(t + 1);
                update(t, v0);
                update(t + 1, v1);
            }
            if (t < common) {
                update(t, value(t));
                ++t;
            }
            // Earlier rows may have no visible key in this tile.
            if constexpr (Rows > 1) {
                for (; t < n; ++t)
                    update(t, load<D>(values + (start + t) * stride), (start + t + 1 - tokens) * heads);
            }
            __riscv_vse16(acc[0], a0, D);
            __riscv_vse16(acc[1], a1, D);
            if constexpr (lanes >= 4) {
                __riscv_vse16(acc[2], a2, D);
                __riscv_vse16(acc[3], a3, D);
            }
            if constexpr (lanes == 8) {
                __riscv_vse16(acc[4], a4, D);
                __riscv_vse16(acc[5], a5, D);
                __riscv_vse16(acc[6], a6, D);
                __riscv_vse16(acc[7], a7, D);
            }
        }
    }
}

template<int G, int D, int Rows>
inline void scan(const float * query, const Half * keys, const Half * values, int stride,
                 int tokens, Scratch<D> & s, Half * cache, int packed, int row_stride,
                 int limit, int cold, int split_start = -1) {
    if constexpr (Rows == 1 && (G == 2 || G == 4)) {
        if (cold >= 0) {
            GGML_ASSERT(cache && stride == D && cold <= tokens && cold <= limit);
            if (split_start < 0 && cold > packed)
                compress(s, cache, const_cast<Half *>(values), packed, cold, true);
            // Compressed offsets are relative to the head, not the split.
            const int offset = std::max(0, split_start) * D;
            if (cold) accumulate<G, D, 1, true>(query, keys - offset, values - offset, stride,
                                               cold, s, nullptr, 0, 0, cold, 0, split_start);
            if (cold < std::min(tokens, limit))
                accumulate<G, D>(query, keys, values, stride, tokens, s, nullptr, 0, row_stride, limit, cold);
            return;
        }
    }
    accumulate<G, D, Rows>(query, keys, values, stride, tokens, s, cache, packed, row_stride, limit);
}

template<int G, int D, int Rows = 1>
void group(const float * query, const Half * keys, const Half * values, int stride,
           int tokens, float * output, Scratch<D> & s, Half * cache, int packed,
           int row_stride = 0, const float * gate = nullptr, int cold = -1) {
    scan<G, D, Rows>(query, keys, values, stride, tokens, s, cache, packed, row_stride, INT32_MAX, cold);
    constexpr int heads = G / Rows;
    for (int j = 0; j < G; ++j) {
        const int offset = j / heads * row_stride + j % heads * D;
        for (int d = 0; d < D; d += 64) {
            auto a = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(s.acc[j] + d, 64), 64);
            auto y = __riscv_vfmul(a, 1.f / s.sum[j], 64);
            if (gate) y = __riscv_vfmul(y, __riscv_vle32_v_f32m2(gate + offset + d, 64), 64);
            __riscv_vse32(output + offset + d, y, 64);
        }
    }
}

// The local PV accumulator is already FP16; defer widening until reduction.
template<int D>
struct Partial {
    Half acc[D];
    float sum, peak;
};

template<int G, int D>
inline void reduce_parts(ggml::spacemit::context & ctx, const Partial<D> * parts, int rows,
                         int kv, int chunks, const float * gate, float * out) {
    ctx.sync();
    for (int h = ctx.ith; h < rows * kv * G; h += ctx.nth) {
        const auto * p = parts + h / G * chunks * G + h % G;
        float peak = p->peak;
        for (int c = 1; c < chunks; ++c) peak = std::max(peak, p[c * G].peak);
        float sum = 0;
        auto a = __riscv_vfmv_v_f_f32m8(0, D);
        for (int c = 0; c < chunks; ++c) {
            const auto & part = p[c * G];
            if (part.peak == -INFINITY) continue;
            float w = std::exp(part.peak - peak);
            sum = std::fma(w, part.sum, sum);
            auto v = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(part.acc, D), D);
            a = __riscv_vfmacc(a, w, v, D);
        }
        auto y = __riscv_vfmul(a, 1.f / sum, D);
        if (gate) y = __riscv_vfmul(y, __riscv_vle32_v_f32m8(gate + h * D, D), D);
        __riscv_vse32(out + h * D, y, D);
    }
}

// D256 G4 verification needs two groups of eight queries per split.
// Stage each KV tile once in private TCM. Both groups retain independent
// online softmax and FP16 accumulators across tile boundaries.
struct VerifyTile {
    Scratch<256> pair[2];
    Half values[64 * 256];
};
static_assert(sizeof(VerifyTile) <= 384 * 1024);

inline void verify_tile(VerifyTile & tile, const float * query, int row_stride,
                        const Half * keys, const Half * values, int tokens, int length, int packed) {
    constexpr int D = 256;
    const int end = std::min(length, tokens + 3);
    for (int i = 0; i < end; i += 64) {
        const int active = std::min(64, end - i);
        auto & first = tile.pair[0];
        if (i < packed) {
            for (int t = 0; t < 64 * D; t += 512)
                __riscv_vse16(first.keys + t, __riscv_vle16_v_f16m8(keys + i * D + t, 512), 512);
        } else transpose_tile(first, keys + i * D, D, active);
        for (int t = 0; t < active * D; t += 512) {
            const int vl = std::min(512, active * D - t);
            __riscv_vse16(tile.values + t, __riscv_vle16_v_f16m8(values + i * D + t, vl), vl);
        }
        for (int p = 0; p < 2; ++p) {
            const int visible = tokens + 2 * p - i;
            if (visible < 0) continue;
            // The tile is already transposed. Never write back speculative keys.
            accumulate<8, D, 2>(query + 2 * p * row_stride, first.keys, tile.values, D, visible,
                                tile.pair[p], nullptr, 64, row_stride, 64, 0, -1, i != 0);
        }
    }
}

template<int G, int D>
void split(ggml::spacemit::context & ctx, const float * query, Half * keys, Half * values,
           int stride, int pitch, int kv, int span, int tokens, const float * gate, float * out,
           Partial<D> * parts, const int32_t * packed, int rows, int cold) {
    // Partition the full masked span, not the visible prefix. Moving a
    // boundary changes online softmax rounding even for identical keys.
    const int chunks = ctx.nth / kv;
    const int length = (span + chunks - 1) / chunks;
    const int lane = ctx.ith;
    GGML_ASSERT(!packed || length % 64 == 0);
    auto & s = *static_cast<Scratch<D> *>(ctx.shared.data);
    const int units = kv * chunks;
    if (cold >= 0 && cold > *packed) {
        // Fixed ranges own the FP16 source and compressed destination.
        // Readers may cross those ranges, so publish before the scan.
        constexpr int group = 64 * kv8::group_tiles;
        const int first = *packed / group;
        const int jobs = (cold + group - 1) / group - first;
        for (int i = lane; i < jobs * kv; i += ctx.nth) {
            const int offset = (i % kv) * pitch;
            const int begin = (first + i / kv) * group;
            compress(s, keys + offset, values + offset, std::max(begin, *packed),
                     std::min(begin + group, cold), false);
        }
        ctx.sync();
    }
    // Preserve the SDK's (row, head, chunk, query) reduction order.
    auto publish = [&](const Scratch<D> & state, int row, int id, int n, int count) {
        for (int j = 0; j < G * count; ++j) {
            auto & part = parts[((row + j / G) * units + id) * G + j % G];
            if (n + j / G <= 0) {
                part.peak = -INFINITY;
                continue;
            }
            part.peak = state.peak[j];
            part.sum = state.sum[j];
            __riscv_vse16(part.acc, load<D>(state.acc[j]), D);
        }
    };
    if constexpr (D == 256 && G == 4) {
        if (rows == 4 && units == int(ctx.nth) && stride == D && length % 64 == 0 && cold < 0 &&
            ctx.shared.size >= sizeof(VerifyTile)) {
            auto & tile = *static_cast<VerifyTile *>(ctx.shared.data);
            const int head = lane / chunks, start = lane % chunks * length;
            const int offset = head * pitch + start * D;
            const int n = tokens - start;
            verify_tile(tile, query + head * G * D, kv * G * D, keys + offset, values + offset,
                        n, length, packed ? *packed - start : 0);
            for (int p = 0; p < 2; ++p)
                publish(tile.pair[p], 2 * p, lane, n + 2 * p, 2);
            reduce_parts<G>(ctx, parts, rows, kv, chunks, gate, out);
            return;
        }
    }
    query_blocks<G>(ctx, rows, units, [&]<int count>(int row, int job) {
        // Interleaved decode schedules adjacent readers over the same range.
        const int id = rows == 1 && stride != D ? (job % kv) * chunks + job / kv : job;
        const int head = id / chunks;
        const int start = (id % chunks) * length;
        const int n = tokens + row - start;
        if (n + count > 1) {
            const int offset = head * pitch + start * stride;
            // Only decode owns K exclusively. Multiple rows may read
            // the same tail, so leave it and the frontier unchanged.
            scan<G * count, D, count>(query + (row * kv + head) * G * D, keys + offset,
                values + offset, stride, n, s, packed && rows == 1 ? keys + offset : nullptr,
                packed ? *packed - start : 0, kv * G * D, length,
                cold < 0 ? -1 : std::clamp(cold - start, 0, length), start);
        }
        publish(s, row, id, n, count);
    });
    reduce_parts<G>(ctx, parts, rows, kv, chunks, gate, out);
}

// SDK 0.2.7 cuts the flattened (row, head) range at worker boundaries,
// then takes 4, 2 or 1 heads without crossing a KV head. A final 4+1
// or 2+1 can share a tile but must keep both softmax orders.
template<int D>
void ranges(ggml::spacemit::context & ctx, const float * q, const Half * k, const Half * v,
            int stride, int pitch, int heads, int ratio, int tokens, float * out, int rows,
            int packed, const float * gate) {
    auto & s = *static_cast<Scratch<D> *>(ctx.shared.data);
    const int total = rows * heads;
    const int slice = (total + ctx.nth - 1) / ctx.nth;
    for (int h = slice * ctx.ith, end = std::min(total, h + slice); h < end;) {
        auto run = [&]<int G, int R = 1>() {
            const int offset = h % heads / ratio * pitch;
            group<G * R, D, R>(q + h * D, k + offset, v + offset, stride, tokens + h / heads,
                               out + h * D, s, nullptr, packed, heads * D, gate ? gate + h * D : nullptr);
        };
        // A full rotation of aligned groups can share KV across rows.
        // Leave both cut edges on this worker to preserve its single heads.
        if (h % ratio == 0 && end - h >= 2 * heads && (ratio == 2 || ratio == 4)) {
            auto block = [&]<int G, int R>() {
                for (int stop = h + heads; h < stop; h += G) run.template operator()<G, R>();
                h += (R - 1) * heads;
            };
            if (ratio == 4) block.template operator()<4, 2>();
            else if (end - h >= 4 * heads) block.template operator()<2, 4>();
            else block.template operator()<2, 2>();
            continue;
        }
        const int n = std::min(end - h, ratio - h % ratio);
        const int count = n > 5 ? 4 : n;
        switch (count) {
            case 1: run.template operator()<1>(); break;
            case 2: run.template operator()<2>(); break;
            case 3: run.template operator()<3>(); break;
            case 4: run.template operator()<4>(); break;
            case 5: run.template operator()<5>(); break;
        }
        h += count;
    }
}
} // namespace attention
