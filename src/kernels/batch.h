#pragma once
#include <spacemit-context.h>
#include <riscv_vector.h>
#include <algorithm>
#include <bit>
#include <numeric>

namespace {
// Keep both FP32 divisions and the SDK's rounding mode, including ties.
inline vint16mf2_t quantize(const float * x, float & scale) {
    auto f = __riscv_vle32_v_f32m1(x, 32);
    auto zero = __riscv_vfmv_s_f_f32m1(0, 1);
    scale = __riscv_vfmv_f(__riscv_vfredmax(__riscv_vfabs(f, 32), zero, 32)) / 127.f;
    auto scaled = __riscv_vfmul(f, scale ? 1.f / scale : 0.f, 32);
    return __riscv_vfncvt_x_f_w_i16mf2(scaled, 32);
}

// One A100 register per K32 block. Decode takes eight adjacent blocks;
// M8 takes the same block from eight rows and splits the result into K16s.
enum class Pack { Dense, Q4, Q5, Batch };

template<Pack format, int rows = 1>
inline void quantize8(const float * x, void * scales, void * data, size_t stride = 0) {
    constexpr bool affine = format == Pack::Q4 || format == Pack::Q5;
    static_assert(rows == 1 || (format == Pack::Q4 && rows >= 2 && rows <= 4));
    asm volatile(R"(
        .if %c[batch]
        vsetvli t0,zero,e32,m1,ta,ma
        mv t0,%[x]
        .irp i,24,25,26,27,28,29,30,31
        vle32.v v\i,(t0)
        add t0,t0,%[stride]
        .endr
        vsetvli t0,zero,e32,m8,ta,ma
        .else
        vsetvli t0,zero,e32,m8,ta,ma
        vle32.v v24,(%[x])
        .endif
        vfabs.v v8,v24

        # Deinterleave adjacent pairs at each level. The final two
        # folds duplicate the register; only lanes 0..7 are live.
        vsetvli t0,zero,e32,m1,ta,ma
        smt.vupack.vv v16,v8,v9,0
        smt.vupack.vv v18,v10,v11,0
        smt.vupack.vv v20,v12,v13,0
        smt.vupack.vv v22,v14,v15,0
        vfmax.vv v16,v16,v17
        vfmax.vv v18,v18,v19
        vfmax.vv v20,v20,v21
        vfmax.vv v22,v22,v23
        smt.vupack.vv v8,v16,v18,0
        smt.vupack.vv v10,v20,v22,0
        vfmax.vv v8,v8,v9
        vfmax.vv v10,v10,v11
        smt.vupack.vv v16,v8,v10,0
        vfmax.vv v16,v16,v17
        smt.vupack.vv v8,v16,v16,0
        vfmax.vv v8,v8,v9
        smt.vupack.vv v16,v8,v8,0
        vfmax.vv v16,v16,v17

        # Match quantize(): two rounded divisions and zero inverse
        # for a zero scale. Broadcast each inverse to its own block.
        vsetivli zero,8,e32,m1,ta,ma
        vfmax.vf v16,v16,%[zero]
        vfdiv.vf v17,v16,%[den]
        vmfne.vf v0,v17,%[zero]
        vmv.v.i v18,0
        vsetivli zero,8,e32,m1,ta,mu
        vfrdiv.vf v18,v17,%[one],v0.t
        vsetvli t0,zero,e32,m1,ta,ma
        .irp i,0,1,2,3,4,5,6,7
        vrgather.vi v\i,v18,\i
        .endr
        vsetvli t0,zero,e32,m8,ta,ma
        vfmul.vv v24,v24,v0
        vsetvli t0,zero,e16,m4,ta,ma
        vfncvt.x.f.w v8,v24

        .if %c[affine]
        # Sum in int16 before narrowing, then negate in int32.
        vsetvli t0,zero,e16,m1,ta,ma
        smt.vupack.vv v12,v8,v9,0
        smt.vupack.vv v14,v10,v11,0
        vadd.vv v12,v12,v13
        vadd.vv v14,v14,v15
        smt.vupack.vv v18,v12,v14,0
        vadd.vv v18,v18,v19
        smt.vupack.vv v12,v18,v18,0
        vadd.vv v12,v12,v13
        smt.vupack.vv v18,v12,v12,0
        vadd.vv v18,v18,v19
        smt.vupack.vv v12,v18,v18,0
        vadd.vv v12,v12,v13
        vsetvli t0,zero,e32,m1,ta,ma
        vsext.vf2 v14,v12
        vneg.v v14,v14
        .endif
        vsetvli t0,zero,e8,m2,ta,ma
        vnsrl.wi v8,v8,0
        .if %c[four]
        # Q41 multiplies unsigned low and signed high nibbles separately.
        vsetvli t0,zero,e8,m1,ta,ma
        vnsrl.wi v10,v8,0
        vnsrl.wi v11,v8,8
        vand.vi v12,v10,15
        vsll.vi v13,v11,4
        vsrl.vi v10,v10,4
        vand.vi v11,v11,-16
        vor.vv v12,v12,v13
        vor.vv v13,v10,v11
        vsetvli t0,zero,e64,m1,ta,ma
        .if %c[rows] > 1
        # Each row writes eight K32s directly into [block][lo/hi][row][16].
        # Split the two 64-bit words of each half for the segmented stores.
        smt.vupack.vv v4,v12,v12,0
        smt.vupack.vv v6,v13,v13,0
        vsetivli zero,8,e64,m1,ta,ma
        li t0,32*%c[rows]
        vssseg2e64.v v4,(%[data]),t0
        addi t1,%[data],16*%c[rows]
        vssseg2e64.v v6,(t1),t0
        .else
        smt.vpack.vv v8,v12,v13,1
        vsetvli t0,zero,e8,m2,ta,ma
        .endif
        .endif
        .if %c[batch]
        vsetvli t0,zero,e64,m1,ta,ma
        smt.vupack.vv v10,v8,v9,1
        vs2r.v v10,(%[data])
        .elseif %c[rows] == 1
        vse8.v v8,(%[data])
        .endif
        .if %c[affine]
        vsetvli t0,zero,e32,m1,ta,ma
        smt.vpack.vv v2,v17,v14,0
        .if %c[rows] > 1
        vsetivli zero,8,e64,m1,ta,ma
        li t0,8*%c[rows]
        vsse64.v v2,(%[scales]),t0
        .else
        vsetivli zero,16,e32,m1,ta,ma
        vse32.v v2,(%[scales])
        .endif
        .else
        vsetivli zero,8,e32,m1,ta,ma
        vse32.v v17,(%[scales])
        .endif
    )" : : [x] "r"(x), [scales] "r"(scales), [data] "r"(data), [stride] "r"(stride),
           [affine] "i"(affine), [four] "i"(format == Pack::Q4), [batch] "i"(format == Pack::Batch),
           [rows] "i"(rows), [zero] "f"(0.f), [one] "f"(1.f), [den] "f"(127.f)
       : "memory", "t0", "t1", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9",
         "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21",
         "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

// Two IME2 registers hold the K16 halves of eight independent rows.
struct Rows8 {
    float scale[8];
    int8_t lo[8][16], hi[8][16];
};
static_assert(sizeof(Rows8) == 288);

inline void pack_lane(Rows8 & q, int r, const float * x) {
    auto b = __riscv_vncvt_x_x_w_i8mf4(quantize(x, q.scale[r]), 32);
    __riscv_vse8(q.lo[r], __riscv_vlmul_trunc_v_i8mf4_i8mf8(b), 16);
    __riscv_vse8(q.hi[r], __riscv_vlmul_trunc_v_i8mf4_i8mf8(__riscv_vslidedown(b, 16, 16)), 16);
}

void pack8(Rows8 * a, const float * x, int blocks, int rows, int pitch) {
    if (rows == 8) {
        for (int k = 0; k < blocks; ++k)
            quantize8<Pack::Batch>(x + 32 * k, a[k].scale, a[k].lo, pitch * 32 * sizeof(float));
        return;
    }
    for (int k = 0; k < blocks; ++k) {
        auto & q = a[k];
        q = {};
        for (int r = 0; r < rows; ++r) pack_lane(q, r, x + 32 * (r * pitch + k));
    }
}

// One M8 x N32 output. Load the next K32 panel while interleaving the
// four 8x8 integer dots into row order. Apply the product of the two
// scales before accumulating, exactly as in the SDK's Q8 and Q5 kernels.
// Load activations into v4/v5 while v0 holds the Q5_0 sign mask.
// Convert two independent four-row groups before their dependent FMAs.
template<ggml_type format>
void batch8(const Rows8 * a, const uint8_t * b, float * out, int blocks, int stride, int rows,
            bool resume, uint8_t * cache = nullptr) {
    constexpr bool signed5 = format == GGML_TYPE_Q5_0, five = format == GGML_TYPE_Q5_K;
    // On a K split, reload only live rows, without reducing partial sums
    // independently: every FP32 FMA sees the same accumulator as before.
    asm volatile(R"(
        vsetvli t0,zero,e32,m8,ta,ma
        vmv.v.i v24,0
        beqz %[resume],8f
        mv t1,%[out]
        mv t2,%[rows]
        vsetvli t0,zero,e32,m1,ta,ma
        .irp reg,24,25,26,27,28,29,30,31
        vle32.v v\reg,(t1)
        addi t2,t2,-1
        beqz t2,8f
        add t1,t1,%[stride]
        .endr
    8:
        .if %c[five]
        li t2,0x01010101
        li t3,16
        .endif
        addi t1,%[b],%c[offset]
        vl%c[regs]re8.v v8,(t1)
    1:  .if %c[signed5]
        addi t1,%[b],576
        vl1re8.v v0,(t1)
        .endif
        addi t1,%[a],32
        vl2re8.v v4,(t1)
        .if %c[signed5]
        vsetvli t0,zero,e8,m4,ta,ma
        vsrl.vi v12,v8,4
        vand.vi v8,v8,15
        vsetvli t0,zero,e8,m8,ta,mu
        vor.vi v8,v8,-16,v0.t
        .else
        .if %c[five]
        addi t1,%[b],64
        vsetvli t0,zero,e8,mf4,ta,ma
        vle8.v v2,(t1)
        vsetvli t0,zero,e32,m1,ta,ma
        vzext.vf4 v16,v2
        vmul.vx v16,v16,t2
        smt.vpack.vv v18,v16,v16,0
        smt.vpack.vv v20,v18,v18,0
        smt.vpack.vv v22,v19,v19,0
        addi t1,%[b],96
        vl1re8.v v0,(t1)
        vsetvli t0,zero,e8,m4,ta,ma
        vsrl.vi v12,v8,4
        vand.vi v8,v8,15
        vsetvli t0,zero,e8,m8,ta,mu
        vadd.vx v8,v8,t3,v0.t
        vsetvli t0,zero,e8,m1,ta,ma
        vsub.vv v8,v8,v20
        vsub.vv v9,v9,v20
        vsub.vv v10,v10,v21
        vsub.vv v11,v11,v21
        vsub.vv v12,v12,v22
        vsub.vv v13,v13,v22
        vsub.vv v14,v14,v23
        vsub.vv v15,v15,v23
        beqz %[cache],4f
        addi t1,%[cache],64
        vs8r.v v8,(t1)
    4:
        .endif
        vsetvli t0,zero,e32,m8,ta,ma
        .endif
        vmv.v.i v16,0
        vsetvli t0,zero,e16,mf2,ta,ma
        vle16.v v2,(%[b])
        .if %c[five]
        beqz %[cache],5f
        vse16.v v2,(%[cache])
        addi %[cache],%[cache],1088
    5:
        .endif
        flw ft0,0(%[a])
        flw ft1,4(%[a])
        flw ft2,8(%[a])
        flw ft3,12(%[a])
        vfwcvt.f.f.v v3,v2
        vsetvli t0,zero,e32,m1,ta,ma
        smt.vmadot v16,v4,v8,i8
        smt.vmadot v18,v4,v10,i8
        smt.vmadot v20,v4,v12,i8
        smt.vmadot v22,v4,v14,i8
        flw ft4,16(%[a])
        flw ft5,20(%[a])
        flw ft6,24(%[a])
        flw ft7,28(%[a])
        smt.vmadot v16,v5,v9,i8
        smt.vmadot v18,v5,v11,i8
        smt.vmadot v20,v5,v13,i8
        smt.vmadot v22,v5,v15,i8
        addi %[b],%[b],%c[panel]
        addi %[a],%[a],288
        addi %[k],%[k],-1
        beqz %[k],2f
        addi t1,%[b],%c[offset]
        vl%c[regs]re8.v v8,(t1)
    2:  smt.vpack.vv v0,v16,v18,2
        smt.vpack.vv v4,v20,v22,2
        smt.vpack.vv v6,v17,v19,2
        smt.vpack.vv v16,v0,v4,3
        smt.vpack.vv v18,v1,v5,3
        smt.vpack.vv v0,v21,v23,2
        smt.vpack.vv v20,v6,v0,3
        smt.vpack.vv v22,v7,v1,3
        vfmul.vf v0,v3,ft0
        vfmul.vf v1,v3,ft1
        vfmul.vf v2,v3,ft2
        vfmul.vf v4,v3,ft4
        vfmul.vf v5,v3,ft5
        vfmul.vf v6,v3,ft6
        vfmul.vf v7,v3,ft7
        vfmul.vf v3,v3,ft3
        vsetvli t0,zero,e32,m4,ta,ma
        vfcvt.f.x.v v16,v16
        vfcvt.f.x.v v20,v20
        vfmacc.vv v24,v0,v16
        vfmacc.vv v28,v4,v20
        bnez %[k],1b
        vsetvli t0,zero,e32,m1,ta,ma
        .irp reg,24,25,26,27,28,29,30,31
        vse32.v v\reg,(%[out])
        addi %[rows],%[rows],-1
        beqz %[rows],3f
        add %[out],%[out],%[stride]
        .endr
    3:
    )" : [a] "+&r"(a), [b] "+&r"(b), [k] "+&r"(blocks), [out] "+&r"(out), [rows] "+&r"(rows),
         [cache] "+&r"(cache)
       : [stride] "r"(stride * sizeof(float)), [resume] "r"(resume), [signed5] "i"(signed5),
         [five] "i"(five), [offset] "i"(five ? 224 : 64), [regs] "i"(signed5 || five ? 4 : 8),
         [panel] "i"(five ? 736 : signed5 ? 704 : 1088)
       : "t0", "t1", "t2", "t3", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "memory",
         "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
         "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

bool prefill_tiles(ggml::spacemit::context & ctx, ggml_tensor * op, int offset, int tiles, int groups) {
    const auto * weight = op->src[0];
    const int m = op->ne[1], n = op->ne[0], blocks = weight->ne[0] / 32;
    const bool five = weight->type == GGML_TYPE_Q5_K;
    const bool signed5 = weight->type == GGML_TYPE_Q5_0;
    const size_t panel = five ? 736 : signed5 ? 704 : 1088;
    const size_t tile = blocks * sizeof(Rows8);
    const int columns = ctx.nth / groups, lane = ctx.ith % columns;
    const int left = n / 32 * lane / columns, right = n / 32 * (lane + 1) / columns;
    const int group = ctx.ith / columns;
    const int begin = offset + group * tiles / groups, end = offset + (group + 1) * tiles / groups;
    // Prefer full K sweeps when at least four M8 tiles can reuse a
    // panel. For wider K, split K instead of repeatedly streaming weights.
    int capacity = ctx.shared.size / tile, chunk = blocks;
    if (five && tiles > 1) {
        constexpr size_t dense = 1088;
        if (ctx.shared.size >= blocks * dense + 4 * tile) {
            capacity = (ctx.shared.size - blocks * dense) / tile;
        } else {
            capacity = tiles;
            const int fit = ctx.shared.size / (dense + tiles * sizeof(Rows8));
            if (!fit) return false;
            const int slices = (blocks + fit - 1) / fit;
            chunk = (blocks + slices - 1) / slices;
        }
    }
    auto * a = static_cast<Rows8 *>(ctx.shared.data);
    auto * input = static_cast<const float *>(op->src[1]->data);
    auto * output = static_cast<float *>(op->data);
    auto * weights = static_cast<const uint8_t *>(weight->data);
    for (int first = begin; first < end; first += capacity) {
        const int count = std::min(end - first, capacity);
        for (int k = 0; k < blocks; k += chunk) {
            const int len = std::min(chunk, blocks - k);
            for (int r = 0; r < count; ++r) {
                const int row = (first + r) * 8;
                pack8(a + r * len, input + row * weight->ne[0] + k * 32, len, std::min(8, m - row), blocks);
            }
            // The first M8 computes directly and saves the expanded K16
            // pairs for subsequent rows only. Never store a one-use panel.
            auto * cache = five && count > 1 ? reinterpret_cast<uint8_t *>(a + count * len) : nullptr;
            for (int i = left; i < right; ++i) {
                auto * w = weights + (i * blocks + k) * panel;
                for (int r = 0; r < count; ++r) {
                    const int row = (first + r) * 8;
                    auto * x = a + r * len;
                    auto * y = output + row * n + i * 32;
                    const int rows = std::min(8, m - row);
                    if (signed5) batch8<GGML_TYPE_Q5_0>(x, w, y, len, n, rows, false);
                    else if (five && !r) batch8<GGML_TYPE_Q5_K>(x, w, y, len, n, rows, k != 0, cache);
                    else batch8<GGML_TYPE_Q8_0>(x, cache ? cache : w, y, len, n, rows, k != 0);
                }
            }
        }
    }
    return true;
}

bool prefill8(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const auto * weight = op->src[0];
    const int m = op->ne[1], n = op->ne[0], tiles = (m + 7) / 8;
    if (m == 1 || n % 32 || !ggml_is_matrix(op->src[1]) ||
        ctx.shared.size < weight->ne[0] / 32 * sizeof(Rows8)) return false;
    // Private Q5 panels cannot fall back to the SDK. Keep Q5_K's expansion
    // shared across all M tiles by partitioning only the columns.
    if (weight->type == GGML_TYPE_Q5_K) return prefill_tiles(ctx, op, 0, tiles, 1);
    if (weight->type == GGML_TYPE_Q8_0 && ctx.nth == 8 && n >= 512) {
        // Short Q8 batches are weight-bound. Give each worker disjoint N32
        // panels while the cost of packing the same input eight times is low.
        const auto k = weight->ne[0];
        if (n < 1024 && tiles <= 5)
            return prefill_tiles(ctx, op, 0, tiles, std::bit_ceil(unsigned(tiles)));
        int max_tiles = n < k ? 3 : 5;
        if (n >= 3*k) max_tiles = 6;
        if (n >= 4*k) max_tiles = 14;
        if (tiles <= max_tiles && tiles * (k / 32) * sizeof(Rows8) <= ctx.shared.size)
            return prefill_tiles(ctx, op, 0, tiles, 1);
    }
    if (weight->type != GGML_TYPE_Q5_0) {
        if (m == 2 || m == 4) return false;
        if (ctx.nth == 8) {
            if (m % 64 == 0 || m < 28 || (m > 32 && m <= 40 && n < 1024)) return false;
            // Keep full waves distributed by row. Split the last power-of-two
            // group by N instead of leaving workers idle or duplicating
            // activation packing across the entire matrix.
            const int tail = tiles % 8;
            if (tiles > 8 && (tail == 1 || tail == 2 || (tail == 4 && weight->type == GGML_TYPE_Q8_0))) {
                return prefill_tiles(ctx, op, 0, tiles - tail, 8) &&
                       prefill_tiles(ctx, op, tiles - tail, tail, tail);
            }
            return prefill_tiles(ctx, op, 0, tiles, tail && tail <= 4 ? 4 : 8);
        }
    }
    return prefill_tiles(ctx, op, 0, tiles, std::gcd(tiles, int(ctx.nth)));
}
} // namespace
