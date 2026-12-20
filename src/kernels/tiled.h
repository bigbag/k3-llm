#pragma once
#include "attention.h"

namespace attention {
// M16 x N32. A and B contain successive K8 panels. Each group of
// eight result rows occupies eight consecutive registers after packing.
template<bool add>
inline void product(const Half * a, const Half * b, int depth, float * out) {
    int steps = depth / 8;
    asm volatile(R"(
        vsetvli t0,zero,e32,m8,ta,ma
        vmv.v.i v16,0
        vmv.v.i v24,0
        vsetvli t0,zero,e16,m1,ta,ma
    1:  vl2re16.v v0,(%[a])
        vl4re16.v v4,(%[b])
        addi %[a],%[a],256
        addi %[b],%[b],512
        smt.vfwmadot v16,v0,v4
        smt.vfwmadot v24,v1,v4
        smt.vfwmadot v18,v0,v5
        smt.vfwmadot v26,v1,v5
        smt.vfwmadot v20,v0,v6
        smt.vfwmadot v28,v1,v6
        smt.vfwmadot v22,v0,v7
        smt.vfwmadot v30,v1,v7
        addi %[k],%[k],-1
        bnez %[k],1b
        vsetvli t0,zero,e32,m1,ta,ma
        smt.vpack.vv v0,v16,v18,2
        smt.vpack.vv v2,v20,v22,2
        smt.vpack.vv v4,v17,v19,2
        smt.vpack.vv v6,v21,v23,2
        smt.vpack.vv v8,v24,v26,2
        smt.vpack.vv v10,v28,v30,2
        smt.vpack.vv v12,v25,v27,2
        smt.vpack.vv v14,v29,v31,2
        smt.vpack.vv v16,v0,v2,3
        smt.vpack.vv v18,v1,v3,3
        smt.vpack.vv v20,v4,v6,3
        smt.vpack.vv v22,v5,v7,3
        smt.vpack.vv v24,v8,v10,3
        smt.vpack.vv v26,v9,v11,3
        smt.vpack.vv v28,v12,v14,3
        smt.vpack.vv v30,v13,v15,3
        addi t0,%[out],1024
        .if %[add]
        vl8re32.v v0,(%[out])
        vl8re32.v v8,(t0)
        vsetvli t1,zero,e32,m8,ta,ma
        vfadd.vv v16,v0,v16
        vfadd.vv v24,v8,v24
        .endif
        vs8r.v v16,(%[out])
        vs8r.v v24,(t0)
    )" : [a] "+&r"(a), [b] "+&r"(b), [k] "+&r"(steps)
       : [out] "r"(out), [add] "i"(int(add))
       : "t0", "t1", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
         "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
         "v26", "v27", "v28", "v29", "v30", "v31");
}

// Scatter eight K8 groups from one row to their respective panels.
template<int rows>
inline void scatter(Half * dst, vfloat16m1_t row) {
    auto bits = __riscv_vreinterpret_v_f16m1_u16m1(row);
    auto index = __riscv_vid_v_u16m1(64);
    auto offsets = __riscv_vadd(__riscv_vand(index, 7, 64), __riscv_vmul(__riscv_vand(index, 56, 64), rows, 64), 64);
    __riscv_vsuxei16(reinterpret_cast<uint16_t *>(dst), __riscv_vsll(offsets, 1, 64), bits, 64);
}

template<bool raw>
inline void panels(Half * dst, int pitch, const Half * src, int stride, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        if constexpr (raw) pack8<32>(dst + i / 32 * pitch + i % 32 * 8, src + i * stride, stride);
        else pack8<0>(dst + i * 32, src + i * stride, stride, pitch);
    }
    for (; i < 64; ++i) {
        auto x = i < n ? __riscv_vle16_v_f16m1(src + i * stride, 64) : __riscv_vfmv_v_f_f16m1(0, 64);
        if constexpr (raw) {
            scatter<32>(dst + i / 32 * pitch + i % 32 * 8, x);
        } else {
            auto * row = dst + (i / 8) * 256 + i % 8;
            __riscv_vsse16(row, 16, __riscv_vlmul_trunc_v_f16m1_f16mf2(x), 32);
            __riscv_vsse16(row + pitch, 16, __riscv_vlmul_trunc_v_f16m1_f16mf2(__riscv_vslidedown(x, 32, 32)), 32);
        }
    }
}

// INT8 keys are coordinate-major, values token-major. In both cases
// one scale covers a contiguous vector, so expand directly into K8 panels.
template<int D, bool keys>
inline void byte_panels(Half * dst, int pitch, const int8_t * data, int tile, int d) {
    data += kv8::offset<D, keys>(tile, true);
    auto scales = reinterpret_cast<const float *>(data + 64 * D);
    auto row = [&](int i) {
        const auto * p = data + (keys ? (d + i) * 64 : i * D + d);
        auto f = __riscv_vfwcvt_f_f_v_f32m2(expand<64>(p), 64);
        return __riscv_vfncvt_f_f_w_f16m1(__riscv_vfmul(f, scales[keys ? d + i : i], 64), 64);
    };
    // Same transpose as pack8<0>, but take the eight expanded registers
    // directly. Two contiguous bank stores replace 16 strided stores.
    for (int i = 0; i < 64; i += 8) {
        auto lo = dst + i * 32;
        asm volatile(R"(
            vsetvli t0,zero,e16,m1,ta,ma
            smt.vpack.vv v8,%[x0],%[x1],0
            smt.vpack.vv v10,%[x2],%[x3],0
            smt.vpack.vv v12,%[x4],%[x5],0
            smt.vpack.vv v14,%[x6],%[x7],0
            vsetvli t0,zero,e32,m1,ta,ma
            smt.vpack.vv v0,v8,v10,0
            smt.vpack.vv v2,v12,v14,0
            smt.vpack.vv v4,v9,v11,0
            smt.vpack.vv v6,v13,v15,0
            vsetvli t0,zero,e64,m1,ta,ma
            smt.vpack.vv v8,v0,v2,0
            smt.vpack.vv v10,v1,v3,0
            smt.vpack.vv v12,v4,v6,0
            smt.vpack.vv v14,v5,v7,0
            vs4r.v v8,(%[lo])
            vs4r.v v12,(%[hi])
        )" :: [lo] "r"(lo), [hi] "r"(lo + pitch),
              [x0] "vr"(row(i)),     [x1] "vr"(row(i + 1)), [x2] "vr"(row(i + 2)), [x3] "vr"(row(i + 3)),
              [x4] "vr"(row(i + 4)), [x5] "vr"(row(i + 5)), [x6] "vr"(row(i + 6)), [x7] "vr"(row(i + 7))
           : "memory", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
             "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15");
    }
}

// One A100's 384 KiB TCM holds two interleaved heads up to D=128.
// The same KV storage stages K, then eight probability rows, then V.
template<int D>
struct Tile {
    static constexpr int capacity = D <= 128 ? 256 : 128;
    Half q[capacity * D], kv[64 * D], prob[capacity * 64];
    float acc[capacity * D], scores[capacity * 64], peak[capacity], sum[capacity];
};

template<int D, int group, bool ring = false>
void tiled(const float * query, const Half * keys, const Half * values, int stride, int heads,
           int tokens, int count, int packed, const float * gate, float * out, Tile<D> & s,
           const int8_t * kb = nullptr, const int8_t * vb = nullptr) {
    using namespace spacemit_kernels::rvv::detail;
    static_assert(group * 128 <= Tile<D>::capacity && sizeof(Tile<D>) <= 384 * 1024);
    const float scale = 1.f / std::sqrt(float(D));
    const int rows = count * group;
    auto offset = [heads](int r) { return (r / group * heads + r % group) * D; };
    const int padded = (rows + 15) / 16 * 16;
    rvv_zero_f32(s.acc, padded * D);
    if (rows != padded) {
        // M16 reads all rows, even when only a partial panel is emitted.
        rvv_fill_f16(s.q + (padded - 16) * D, 0, 16 * D);
        rvv_fill_f16(s.prob + (padded - 16) * 64, 0, 16 * 64);
    }
    for (int r = 0; r < rows; ++r) {
        s.peak[r] = -INFINITY;
        s.sum[r] = 0;
        for (int d = 0; d < D; d += 64) {
            auto q = __riscv_vle32_v_f32m2(query + offset(r) + d, 64);
            scatter<16>(s.q + r / 16 * 16 * D + d * 16 + r % 16 * 8,
                        __riscv_vfncvt_f_f_w_f16m1(__riscv_vfmul(q, scale, 64), 64));
        }
    }
    for (int t = 0; t < tokens + count - 1; t += 64) {
        const int valid = std::min(64, tokens + count - 1 - t);
        // Skip whole M16 panels with no visible keys in this tile.
        const int first = std::max(0, t + 1 - tokens) * group / 16 * 16;
        for (int d = 0; d < D; d += 64) {
            auto * k = s.kv + d * 32;
            if (t < packed) {
                if constexpr (ring) byte_panels<D, true>(k, 32 * D, kb, t / 64, d);
                else panels<false>(k, 32 * D, keys + t * D + d * 64, 64, 64);
            } else panels<true>(k, 32 * D, keys + (ring ? t % kv8::ring_rows : t) * stride + d, stride, valid);
        }
        for (int r = first; r < padded; r += 16)
            for (int j = 0; j < 64; j += 32)
                product<false>(s.q + r * D, s.kv + j * D, D, s.scores + j * padded + r * 32);
        // Reduce only visible lanes in FP32, then round and zero-pad for PV.
        auto softmax = [&](int r, int active) {
            if (!active) return __riscv_vfmv_v_f_f16m1(0, 64);
            auto * a = s.scores + r * 32;
            vfloat32m2_t x = {};
            x = __riscv_vset_v_f32m1_f32m2(x, 0, __riscv_vle32_v_f32m1(a, 32));
            x = __riscv_vset_v_f32m1_f32m2(x, 1, __riscv_vle32_v_f32m1(a + 32 * padded, 32));
            auto old = __riscv_vfmv_s_f_f32m1(s.peak[r], 1);
            float peak = __riscv_vfmv_f(__riscv_vfredmax(x, old, active));
            if (t && peak > s.peak[r]) {
                float rescale = std::exp(s.peak[r] - peak);
                s.sum[r] *= rescale;
                for (int d = 0; d < D; d += 32) rvv_scale_f32(s.acc + d * padded + r * 32, rescale, 32);
            }
            s.peak[r] = peak;
            auto y = rvv_expf_approx_f32m2(__riscv_vfsub(x, peak, active), active);
            s.sum[r] += reduce_sum_f32m2_vlen1024(y, active);
            return __riscv_vfncvt_f_f_w_f16m1_tu(__riscv_vfmv_v_f_f16m1(0, 64), y, active);
        };
        for (int i = first; i < rows; i += 8) {
            const int end = std::min(i + 8, rows);
            for (int r = i; r < end; ++r) {
                const int active = std::clamp(tokens + r / group - t, 0, 64);
                __riscv_vse16(s.kv + (r - i) * 64, softmax(r, active), 64);
            }
            if (end < i + 8) rvv_fill_f16(s.kv + (end - i) * 64, 0, (i + 8 - end) * 64);
            pack8<16>(s.prob + i / 16 * 16 * 64 + i % 16 * 8, s.kv, 64);
        }
        for (int d = 0; d < D; d += 64) {
            if (ring && t < packed) byte_panels<D, false>(s.kv, 32 * 64, vb, t / 64, d);
            else panels<false>(s.kv, 32 * 64, values + (ring ? t % kv8::ring_rows : t) * stride + d, stride, valid);
            for (int j = 0; j < 64; j += 32)
                for (int r = first; r < padded; r += 16)
                    product<true>(s.prob + r * 64, s.kv + j * 64, 64, s.acc + (d + j) * padded + r * 32);
        }
    }
    for (int r = 0; r < rows; ++r) {
        float scale = 1.f / s.sum[r];
        for (int d = 0; d < D; d += 32) {
            auto x = __riscv_vfmul(__riscv_vle32_v_f32m1(s.acc + d * padded + r * 32, 32), scale, 32);
            int i = offset(r) + d;
            if (gate) x = __riscv_vfmul(x, __riscv_vle32_v_f32m1(gate + i, 32), 32);
            __riscv_vse32(out + i, x, 32);
        }
    }
}

// Divide work in M16 panels, but keep adjacent panels of a head in
// one call so they share K/V. Even splits still own whole heads.
template<class Run>
inline void partition(int heads, int rows, int worker, int workers, Run run) {
    const int panels = (rows + 15) / 16;
    const int total = heads * panels;
    const int end = total * (worker + 1) / workers;
    for (int i = total * worker / workers; i < end;) {
        const int head = i / panels;
        const int first = (i % panels) * 16;
        const int next = std::min(end, (head + 1) * panels);
        run(head, first, std::min(rows - first, (next - i) * 16));
        i = next;
    }
}
} // namespace attention
