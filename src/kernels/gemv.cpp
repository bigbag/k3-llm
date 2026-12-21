#include "gemv.h"
#include "tiled.h"
#include "batch.h"
#include "compact.h"
#include <spacemit-context.h>
#include <ggml-backend.h>
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <numeric>

namespace {
enum class Layout { Affine, Dense, Compact, Direct, Q5, Q8, ExpertQ4 };

// One N32 tile. Reconstruct both K16 banks together, then start
// the next K32 load as soon as the first two registers are free. vpack
// selects the first row of each 8x8 dot. Scale both integer dots before
// converting their sum to FP32; the SDK's order of operations matters.
enum class Q6Pass { Native, Upper, Exact, Direct, Four };
template<Q6Pass pass = Q6Pass::Native>
void dot_q6(const float * d, const int8_t * a, const uint8_t * weights, float * out,
            const void * extra = nullptr, int blocks = 8, int rows = 1, int stride = 0) {
    constexpr bool four = pass == Q6Pass::Four;
    asm volatile(R"(
        vsetvli t0,zero,e32,m1,ta,ma
        vmv.v.i v1,0
        .if %c[four]
        vmv.v.i v0,0
        vmv.v.i v2,0
        vmv.v.i v31,0
        .endif
    1:  vsetvli t0,zero,e16,mf2,ta,ma
        vle16.v v3,(%[b])
        addi t1,%[b],64
        addi %[b],%[b],%c[header]
        vfwcvt.f.f.v v30,v3
        vsetvli t0,zero,e32,m1,ta,ma
        li t2,8
        vl4re8.v v8,(%[b])
        addi %[b],%[b],512
        .if !%c[split]
        vl2re8.v v12,(%[b])
        addi %[b],%[b],256
        .endif
        # VL=32: load 32 activation bytes and both 32-byte scale vectors.
    2:  .if %c[four]
        # First or second four rows of a Rows8 activation panel.
        vsetivli zero,16,e32,m1,ta,ma
        vle32.v v3,(%[a])
        addi t3,%[a],128
        vle32.v v4,(t3)
        vsetvli t0,zero,e32,m1,ta,ma
        addi %[a],%[a],288
        flw ft0,(%[d])
        flw ft1,4(%[d])
        flw ft2,8(%[d])
        flw ft3,12(%[d])
        addi %[d],%[d],288
        .else
        vle8.v v3,(%[a])
        addi %[a],%[a],32
        flw ft0,(%[d])
        addi %[d],%[d],4
        vslidedown.vi v4,v3,4
        .endif
        vle16.v v5,(t1)
        addi t1,t1,64
        vslidedown.vi v6,v5,8
        vsext.vf4 v28,v5
        vsext.vf4 v29,v6

        .if %c[split]
        vsetvli t0,zero,e8,m4,ta,ma
        vsra.vi v12,v8,4
        vsll.vi v8,v8,4
        vsra.vi v8,v8,2
        vsll.vi v12,v12,2
        .if !%c[upper]
        vsetvli t0,zero,e8,m8,ta,mu
        .irp bit,1,2
        vl1re8.v v0,(%[extra])
        addi %[extra],%[extra],128
        vor.vi v8,v8,\bit,v0.t
        .endr
        .endif
        .else
        # Extract signed bytes for banks 0..2; gather their low bit pairs
        # into bits 2..7 of bank 3, then sign-extend by shifting right.
        vsetvli t0,zero,e8,m1,ta,ma
        vsll.vi v14,v10,6
        vsll.vi v15,v13,6
        vand.vi v24,v9,3
        vand.vi v26,v12,3
        vand.vi v25,v8,3
        vand.vi v27,v11,3
        vmacc.vx v14,%[hi],v24
        vmacc.vx v15,%[hi],v26
        vsra.vi v8,v8,2
        vsra.vi v9,v9,2
        vmacc.vx v14,%[lo],v25
        vmacc.vx v15,%[lo],v27
        vsra.vi v10,v10,2
        vsra.vi v11,v11,2
        vsra.vi v12,v12,2
        vsra.vi v13,v13,2
        vsra.vi v14,v14,2
        vsra.vi v15,v15,2
        .endif
        vsetvli t0,zero,e32,m1,ta,ma
        vmv.v.i v16,0
        vmv.v.i v18,0
        vmv.v.i v20,0
        vmv.v.i v22,0
        smt.vmadot v16,v3,v8,i8
        smt.vmadot v18,v3,v9,i8
        smt.vmadot v20,v3,v10,i8
        .if %c[split]
        smt.vmadot v22,v3,v11,i8
        .else
        smt.vmadot v22,v3,v14,i8
        .endif
        .if !%c[four]
        vfmul.vf v2,v30,ft0
        .endif
        addi t2,t2,-1
        beqz t2,4f
        .if %c[split]
        vl4re8.v v8,(%[b])
        addi %[b],%[b],512
        .elseif !%c[four]
        vl2re8.v v8,(%[b])
        addi %[b],%[b],256
        .endif
    4:
        .if %c[upper]
        # Sign of the FP32 factor XOR sign of the first K16 scale.
        lw t3,0(%[extra])
        lw t4,4(%[extra])
        vxor.vv v5,v2,v28
        vmslt.vx v0,v5,zero
        vmv.v.x v5,t3
        vmerge.vxm v5,v5,t4,v0
        .endif
        smt.vpack.vv v24,v16,v18,2
        smt.vpack.vv v26,v20,v22,2
        vmv.v.i v16,0
        vmv.v.i v18,0
        vmv.v.i v20,0
        vmv.v.i v22,0
        smt.vpack.vv v6,v24,v26,3
        .if %c[four]
        smt.vpack.vv v8,v25,v27,3
        vmul.vv v6,v6,v28
        vmul.vv v7,v7,v28
        vmul.vv v8,v8,v28
        vmul.vv v9,v9,v28
        .endif
        .if %c[split]
        smt.vmadot v16,v4,v12,i8
        smt.vmadot v18,v4,v13,i8
        smt.vmadot v20,v4,v14,i8
        .else
        smt.vmadot v16,v4,v11,i8
        smt.vmadot v18,v4,v12,i8
        smt.vmadot v20,v4,v13,i8
        .endif
        smt.vmadot v22,v4,v15,i8
        .if %c[upper]
        vadd.vv v6,v6,v5
        .endif
        .if !%c[four]
        vmul.vv v7,v6,v28
        .endif
        .if %c[upper]
        lw t3,8(%[extra])
        lw t4,12(%[extra])
        addi %[extra],%[extra],16
        vxor.vv v5,v2,v29
        vmslt.vx v0,v5,zero
        vmv.v.x v5,t3
        vmerge.vxm v5,v5,t4,v0
        .elseif !%c[split] && !%c[four]
        beqz t2,3f
        vl2re8.v v10,(%[b])
        addi %[b],%[b],256
        vl2re8.v v12,(%[b])
        addi %[b],%[b],256
    3:
        .endif
        smt.vpack.vv v24,v16,v18,2
        smt.vpack.vv v26,v20,v22,2
        smt.vpack.vv v16,v24,v26,3
        .if %c[upper]
        vadd.vv v16,v16,v5
        .endif
        .if %c[four]
        smt.vpack.vv v18,v25,v27,3
        vmacc.vv v6,v16,v29
        vmacc.vv v7,v17,v29
        vmacc.vv v8,v18,v29
        vmacc.vv v9,v19,v29
        vfcvt.f.x.v v20,v8
        vfcvt.f.x.v v21,v9
        beqz t2,5f
        vl4re8.v v8,(%[b])
        addi %[b],%[b],512
        vl2re8.v v12,(%[b])
        addi %[b],%[b],256
    5:  vfmul.vf v16,v30,ft0
        vfmul.vf v17,v30,ft1
        vfmul.vf v18,v30,ft2
        vfmul.vf v19,v30,ft3
        vfcvt.f.x.v v6,v6
        vfcvt.f.x.v v7,v7
        vfmacc.vv v0,v16,v6
        vfmacc.vv v1,v17,v7
        vfmacc.vv v2,v18,v20
        vfmacc.vv v31,v19,v21
        .else
        vmacc.vv v7,v16,v29
        vfcvt.f.x.v v7,v7
        vfmacc.vv v1,v2,v7
        .endif
        bnez t2,2b
        addi %[n],%[n],-1
        bnez %[n],1b
        .if %c[four]
        .irp reg,0,1,2,31
        vse32.v v\reg,(%[out])
        addi %[rows],%[rows],-1
        beqz %[rows],6f
        add %[out],%[out],%[stride]
        .endr
    6:
        .else
        vse32.v v1,(%[out])
        .endif
    )" : [b] "+&r"(weights), [a] "+&r"(a), [d] "+&r"(d), [n] "+&r"(blocks), [extra] "+&r"(extra),
         [out] "+&r"(out), [rows] "+&r"(rows)
       : [lo] "r"(4), [hi] "r"(16), [header] "i"(pass == Q6Pass::Native ? 640 : 576),
         [split] "i"(pass == Q6Pass::Upper || pass == Q6Pass::Exact), [upper] "i"(pass == Q6Pass::Upper),
         [four] "i"(four), [stride] "r"(stride * sizeof(float))
       : "memory", "t0", "t1", "t2", "t3", "t4", "ft0", "ft1", "ft2", "ft3", "v31",
         "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9",
         "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22",
         "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30");
}

// Store scale/correction pairs and the K32 payloads in separate TCM
// streams so eight complete blocks can be written with two unit-stride stores.
struct Affine {
    float scale;
    int32_t neg_sum;
};
static_assert(sizeof(Affine) == 8);

template<Pack format>
void pack_input(Affine * q, const float * x, int blocks) {
    // Q4_K and Q5_K have 256 coefficients per GGUF block.
    auto * data = reinterpret_cast<int8_t *>(q + blocks);
    for (int k = 0; k < blocks; k += 8)
        quantize8<format>(x + 32 * k, q + k, data + 32 * k);
}

void pack_input(float * d, int8_t * a, const float * x, int blocks) {
    int k = 0;
    for (; k + 8 <= blocks; k += 8)
        quantize8<Pack::Dense>(x + 32 * k, d + k, a + 32 * k);
    // Q8_0 and Q5_0 need only K32 alignment.
    for (; k < blocks; ++k) {
        auto v = quantize(x + 32 * k, d[k]);
        __riscv_vse8(a + 32 * k, __riscv_vncvt_x_x_w_i8mf4(v, 32), 32);
    }
}

// Issue the next panel's zero points and scales before its 512-byte payload.
// v12/v13 retain the current correction and scale through accumulation.
template<int rows = 1>
void dot_q4(const Affine * a, const uint8_t * b, float * out, int blocks, size_t stride = 0) {
    auto * data = reinterpret_cast<const int8_t *>(a + rows * blocks);
    asm volatile(R"(
        vsetvli t0,zero,e32,m1,ta,ma
        .irp r,28,29,30,31
        .if \r < 28 + %c[rows]
        vmv.v.i v\r,0
        .endif
        .endr
        addi t1,%[b],512
        vle8.v v9,(t1)
        addi t1,%[b],544
        vle16.v v11,(t1)
        vl4re8.v v4,(%[b])
    1:  vsetvli t0,%[width],e8,m1,ta,ma
        vle8.v v8,(%[data])
        addi %[data],%[data],32*%c[rows]
        flw ft0,(%[a])
        lw t2,4(%[a])
        .if %c[rows] >= 2
        flw ft1,8(%[a])
        lw t3,12(%[a])
        .endif
        .if %c[rows] >= 3
        flw ft2,16(%[a])
        lw t4,20(%[a])
        .endif
        .if %c[rows] == 4
        flw ft3,24(%[a])
        lw t5,28(%[a])
        .endif
        addi %[a],%[a],8*%c[rows]
        addi %[b],%[b],608
        vsetvli t0,zero,e32,m1,ta,ma
        vslidedown.vi v10,v8,4*%c[rows]
        vmv.v.i v16,0
        vmv.v.i v18,0
        vmv.v.i v20,0
        vmv.v.i v22,0
        smt.vmadotsu v16,v10,v4,i4
        smt.vmadotsu v18,v10,v5,i4
        smt.vmadotsu v20,v10,v6,i4
        smt.vmadotsu v22,v10,v7,i4
        vsetvli t0,zero,e16,mf2,ta,ma
        vzext.vf2 v12,v9
        vfwcvt.f.f.v v13,v11
        vsetvli t0,zero,e32,m1,ta,ma
        vsll.vi v16,v16,4
        vsll.vi v18,v18,4
        vsll.vi v20,v20,4
        vsll.vi v22,v22,4
        smt.vmadotu v16,v8,v4,i4
        smt.vmadotu v18,v8,v5,i4
        smt.vmadotu v20,v8,v6,i4
        smt.vmadotu v22,v8,v7,i4
        addi %[k],%[k],-1
        beqz %[k],2f
        addi t1,%[b],512
        vle8.v v9,(t1)
        addi t1,%[b],544
        vle16.v v11,(t1)
        vl4re8.v v4,(%[b])
    2:  smt.vpack.vv v24,v16,v18,2
        smt.vpack.vv v26,v20,v22,2
        smt.vpack.vv v16,v24,v26,3
        .if %c[rows] >= 3
        smt.vpack.vv v18,v25,v27,3
        .endif
        vsetvli t0,zero,e16,mf2,ta,ma
        vwmacc.vx v16,t2,v12
        .if %c[rows] >= 2
        vwmacc.vx v17,t3,v12
        .endif
        .if %c[rows] >= 3
        vwmacc.vx v18,t4,v12
        .endif
        .if %c[rows] == 4
        vwmacc.vx v19,t5,v12
        .endif
        vsetvli t0,zero,e32,m1,ta,ma
        .irp r,16,17,18,19
        .if \r < 16 + %c[rows]
        vfcvt.f.x.v v\r,v\r
        .endif
        .endr
        .irp r,16,17,18,19
        .if \r < 16 + %c[rows]
        vfmul.vv v\r,v\r,v13
        .endif
        .endr
        vfmacc.vf v28,ft0,v16
        .if %c[rows] >= 2
        vfmacc.vf v29,ft1,v17
        .endif
        .if %c[rows] >= 3
        vfmacc.vf v30,ft2,v18
        .endif
        .if %c[rows] == 4
        vfmacc.vf v31,ft3,v19
        .endif
        bnez %[k],1b
        mv t1,%[out]
        .irp r,28,29,30,31
        .if \r < 28 + %c[rows]
        vse32.v v\r,(t1)
        .if \r < 27 + %c[rows]
        add t1,t1,%[stride]
        .endif
        .endif
        .endr
    )" : [a] "+&r"(a), [b] "+&r"(b), [k] "+&r"(blocks), [data] "+&r"(data)
       : [out] "r"(out), [stride] "r"(stride * sizeof(float)), [rows] "i"(rows), [width] "r"(rows * 32)
       : "t0", "t1", "t2", "t3", "t4", "t5", "ft0", "ft1", "ft2", "ft3", "memory",
         "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
         "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
         "v26", "v27", "v28", "v29", "v30", "v31");
}

// Up to four inputs fit in one IME2 operand. Pack once per reader in
// private TCM; no shared quantized rows or cross-cluster packing barriers.
template<int rows>
void short_q4(Affine * q, const float * x, const uint8_t * w, float * out,
              int blocks, int begin, int end, int stride) {
    auto * data = reinterpret_cast<int8_t *>(q + rows * blocks);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < blocks; k += 8)
            quantize8<Pack::Q4, rows>(x + (r * blocks + k) * 32, q + k * rows + r,
                                      data + k * rows * 32 + r * 16);
    }
    for (int i = begin; i < end; ++i)
        dot_q4<rows>(q, w + size_t(i) * blocks * 608, out + i * 32, blocks, stride);
}

// Slots 3..7 already carry fused SwiGLU/GQA inputs. Keep the residuals
// visible to the scheduler, but never pass a corrected projection to the SDK.
constexpr int offset_slot = 8;
static_assert(offset_slot + 1 < GGML_MAX_SRC);
constexpr size_t pair_bytes = 2 * 8 * 32 * sizeof(float);
bool fits_corrected(const ggml_tensor * x, size_t extra = 0) {
    constexpr size_t block_bytes = 32 + sizeof(Affine) + sizeof(float);
    return ggml_nelements(x) / 32 * block_bytes + extra <= (384 << 10);
}

inline float sum32(const float * x) {
    auto zero = __riscv_vfmv_v_f_f32m1(0, 1);
    return __riscv_vfmv_f(__riscv_vfredusum(__riscv_vle32_v_f32m1(x, 32), zero, 32));
}

// Compute the correction on the same reader as the integer dot, before
// the product leaves TCM for SwiGLU. Preserve the standalone K32 order.
inline void adjust(const ggml_tensor * offsets, const float * sums, int blocks, int tile, float * out) {
    auto p = static_cast<const _Float16 *>(offsets->data) + size_t(tile) * blocks * 32;
    auto y = __riscv_vle32_v_f32m1(out, 32);
    for (int j = 0; j < blocks; ++j) {
        auto d = __riscv_vle16_v_f16mf2(p + j * 32, 32);
        y = __riscv_vfmacc(y, sums[j], __riscv_vfwcvt_f_f_v_f32m1(d, 32), 32);
    }
    __riscv_vse32(out, y, 32);
}

// Both projections consume the same packed activation. Keep their N32
// slices in private TCM until the SDK-order SiLU and multiply.
template<class Dot>
void swiglu_pair(const uint8_t * gate, const uint8_t * up, float * tmp, float * out,
                 int begin, int end, size_t pitch, Dot dot, const ggml_tensor * op, const float * sums) {
    const int count = (end - begin) * 32;
    for (int i = begin; i < end; ++i)
        dot(gate + i * pitch, tmp + (i - begin) * 32);
    for (int i = begin; i < end; ++i)
        dot(up + i * pitch, tmp + count + (i - begin) * 32);
    if (sums) {
        int blocks = op->src[0]->ne[0] / 32;
        for (int i = begin; i < end; ++i) {
            auto g = tmp + (i - begin) * 32;
            adjust(op->src[offset_slot], sums, blocks, i, g);
            adjust(op->src[offset_slot + 1], sums, blocks, i, g + count);
        }
    }
    for (int i = 0; i < count; i += 64) {
        const size_t vl = std::min(64, count - i);
        auto x = __riscv_vle32_v_f32m2(tmp + i, vl);
        auto y = __riscv_vle32_v_f32m2(tmp + count + i, vl);
        auto e = spacemit_kernels::rvv::detail::rvv_expf_approx_f32m2(__riscv_vfneg(x, vl), vl);
        auto silu = __riscv_vfdiv(x, __riscv_vfadd(e, 1.f, vl), vl);
        auto z = __riscv_vfmul(silu, y, vl);
        auto dst = out + begin * 32 + i;
        if (vl == 64) __riscv_vse32(dst, z, 64);
        else __riscv_vse32(dst, __riscv_vget_f32m1(z, 0), 32);
    }
}

// Unlike batched Q5_K, correct each INT32 dot with -sum(x) * zero instead of broadcasting
// 32 zero points over 1024 weights. Multiply scales before the FP32 FMA.
// Load the next panel's zero points and scales before its payload, while
// v25/v26 hold the current pair through the reduction.
void dot_q5(const Affine * a, const uint8_t * b, float * out, int blocks) {
    auto * data = reinterpret_cast<const int8_t *>(a + blocks);
    asm volatile(R"(
        li t3,16
        vsetvli t0,zero,e32,m1,ta,ma
        vmv.v.i v1,0
        addi t1,%[b],64
        vle8.v v2,(t1)
        vle16.v v24,(%[b])
        addi t1,%[b],224
        vl4re8.v v4,(t1)
    1:  addi t1,%[b],96
        vl1re8.v v0,(t1)
        vsetvli t0,zero,e8,m4,ta,ma
        vand.vi v16,v4,15
        vsrl.vi v20,v4,4
        vsetvli t0,zero,e8,m8,ta,mu
        vadd.vx v16,v16,t3,v0.t
        vsetvli t0,zero,e32,m1,ta,ma
        vle8.v v3,(%[data])
        addi %[data],%[data],32
        flw ft0,(%[a])
        lw t2,4(%[a])
        addi %[a],%[a],8
        vsetvli t0,zero,e16,mf2,ta,ma
        vzext.vf2 v25,v2
        vfwcvt.f.f.v v26,v24
        addi %[b],%[b],736
        vsetvli t0,zero,e32,m1,ta,ma
        vslidedown.vi v2,v3,4
        vmv.v.i v8,0
        vmv.v.i v10,0
        vmv.v.i v12,0
        vmv.v.i v14,0
        smt.vmadot v8,v3,v16,i8
        smt.vmadot v10,v3,v18,i8
        smt.vmadot v12,v3,v20,i8
        smt.vmadot v14,v3,v22,i8
        smt.vmadot v8,v2,v17,i8
        smt.vmadot v10,v2,v19,i8
        smt.vmadot v12,v2,v21,i8
        smt.vmadot v14,v2,v23,i8
        addi %[k],%[k],-1
        beqz %[k],2f
        addi t1,%[b],64
        vle8.v v2,(t1)
        vle16.v v24,(%[b])
        addi t1,%[b],224
        vl4re8.v v4,(t1)
    2:  smt.vpack.vv v16,v8,v10,2
        smt.vpack.vv v18,v12,v14,2
        smt.vpack.vv v20,v16,v18,3
        vsetvli t0,zero,e16,mf2,ta,ma
        vwmacc.vx v20,t2,v25
        vsetvli t0,zero,e32,m1,ta,ma
        vfmul.vf v26,v26,ft0
        vfcvt.f.x.v v21,v20
        vfmacc.vv v1,v26,v21
        bnez %[k],1b
        vse32.v v1,(%[out])
    )" : [a] "+&r"(a), [b] "+&r"(b), [k] "+&r"(blocks), [data] "+&r"(data)
       : [out] "r"(out)
       : "t0", "t1", "t2", "t3", "ft0", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
         "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20",
         "v21", "v22", "v23", "v24", "v25", "v26", "v27");
}

// Q8_0, signed Q5_0 and dense Q6_K share 32 half scales and eight
// K16 registers per panel. Expand signed nibbles only in registers.
enum class Dot { Dense, Signed5, Upper, Exact };
template<Dot mode = Dot::Dense>
void dot_dense(const float * d, const int8_t * a, const uint8_t * b, float * out, int blocks,
               const void * extra = nullptr) {
    constexpr bool split = mode == Dot::Upper || mode == Dot::Exact;
    asm volatile(R"(
        vsetvli t0,zero,e32,m1,ta,ma
        vmv.v.i v1,0
        vle16.v v2,(%[b])
        addi t1,%[b],64
        vl%c[regs]re8.v v8,(t1)
    1:  .if %c[signed5]
        addi t1,%[b],576
        vl1re8.v v0,(t1)
        vsetvli t0,zero,e8,m4,ta,ma
        vsrl.vi v12,v8,4
        vand.vi v8,v8,15
        vsetvli t0,zero,e8,m8,ta,mu
        vor.vi v8,v8,-16,v0.t
        .elseif %c[split]
        vsetvli t0,zero,e8,m4,ta,ma
        vand.vi v12,v8,-16
        vsll.vi v8,v8,4
        .if %c[upper]
        lw t2,(%[extra])
        lw t3,4(%[extra])
        addi %[extra],%[extra],8
        .else
        vl4re8.v v16,(%[extra])
        addi %[extra],%[extra],512
        vsrl.vi v20,v16,4
        vand.vi v16,v16,15
        vor.vv v8,v8,v16
        vor.vv v12,v12,v20
        .endif
        .endif
        vsetvli t0,zero,e16,mf2,ta,ma
        addi %[b],%[b],%c[panel]
        vfwcvt.f.f.v v5,v2
        vsetvli t0,zero,e8,mf4,ta,ma
        vle8.v v3,(%[a])
        addi %[a],%[a],32
        flw ft0,(%[d])
        addi %[d],%[d],4
        vsetvli t0,zero,e32,m1,ta,ma
        vslidedown.vi v4,v3,4
        vmv.v.i v16,0
        vmv.v.i v18,0
        vmv.v.i v20,0
        vmv.v.i v22,0
        smt.vmadot v16,v3,v8,i8
        smt.vmadot v18,v3,v10,i8
        smt.vmadot v20,v3,v12,i8
        smt.vmadot v22,v3,v14,i8
        smt.vmadot v16,v4,v9,i8
        smt.vmadot v18,v4,v11,i8
        smt.vmadot v20,v4,v13,i8
        smt.vmadot v22,v4,v15,i8
        addi %[k],%[k],-1
        beqz %[k],2f
        vle16.v v2,(%[b])
        addi t1,%[b],64
        vl%c[regs]re8.v v8,(t1)
    2:  smt.vpack.vv v24,v16,v18,2
        smt.vpack.vv v26,v20,v22,2
        smt.vpack.vv v16,v24,v26,3
        vfmul.vf v5,v5,ft0
        .if %c[upper]
        vmslt.vx v0,v5,zero
        vmv.v.x v6,t2
        vmerge.vxm v6,v6,t3,v0
        vadd.vv v16,v16,v6
        .endif
        vfcvt.f.x.v v6,v16
        vfmacc.vv v1,v5,v6
        bnez %[k],1b
        vse32.v v1,(%[out])
    )" : [a] "+&r"(a), [b] "+&r"(b), [d] "+&r"(d), [k] "+&r"(blocks), [extra] "+&r"(extra)
       : [out] "r"(out), [signed5] "i"(mode == Dot::Signed5), [split] "i"(split),
         [upper] "i"(mode == Dot::Upper), [regs] "i"(mode == Dot::Dense ? 8 : 4),
         [panel] "i"(mode == Dot::Dense ? 1088 : mode == Dot::Signed5 ? 704 : head_high)
       : "t0", "t1", "t2", "t3", "ft0", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v8", "v9",
         "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21",
         "v22", "v23", "v24", "v25", "v26", "v27");
}

// A private weight layout, never passed to SDK repack or GEMM. The
// vocabulary projection consumes only the last hidden row, even on prefill.
struct SplitHead final : ggml::spacemit::tensor_traits_base {
    const bool compact;
    explicit SplitHead(bool compact) : compact(compact) {}

    bool work_size(int, const ggml_tensor *, size_t & bytes) const override {
        bytes = head_readers * sizeof(float);
        return true;
    }
    int repack(ggml_tensor *, const void *, size_t) const override { return -1; }

    bool compute_forward(ggml::spacemit::context & ctx, ggml_tensor * op) const override {
        auto draft = op->src[3];
        GGML_ASSERT(ggml_nrows(op->src[1]) == op->ne[1] && (draft || op->ne[1] == 1));
        for (int i = 0; i < op->ne[1]; ++i) {
            auto out = static_cast<float *>(op->data) + i * op->ne[0];
            project(ctx, op, static_cast<const float *>(op->src[1]->data) + i * op->src[1]->ne[0], out);
            if (i + 1 == op->ne[1]) break;
            // Publish the entire row before testing the draft. All workers
            // take the same exit, before reusing the shared seed buffer.
            ctx.sync();
            auto lane = std::max_element(out, out + head_readers) - out;
            if (out[head_readers + lane] != static_cast<const int32_t *>(draft->data)[i + 1]) break;
        }
        return true;
    }

    void project(ggml::spacemit::context & ctx, ggml_tensor * op, const float * input, float * out) const {
        auto weight = op->src[0];
        const bool select = op->ne[0] == 2 * head_readers;
        GGML_ASSERT(!weight->view_src && (select || op->ne[0] == weight->ne[1]));
        const int blocks = weight->ne[0] / 32, rows = weight->ne[1], tiles = (rows + 31) / 32;
        const unsigned readers = std::min<unsigned>(ctx.nth, compact ? std::min(tiles, head_readers) : 4);
        const unsigned lane = ctx.ith * readers / ctx.nth;
        const bool active = ctx.ith == (lane * ctx.nth + readers - 1) / readers;
        if (!active) {
            if (select) ctx.sync();
            return;
        }
        // A draft may search a prefix. The low panels still follow all high panels.
        const int scan = select && op->op_params[0] ? std::min(tiles, op->op_params[0]) : tiles;
        const int first = scan * lane / readers, end = scan * (lane + 1) / readers;
        const int groups = compact ? blocks * 2 : blocks;
        GGML_ASSERT(first < end && __riscv_vlenb() == 128 &&
                    ggml_is_contiguous(op->src[1]) && ctx.shared.size >= blocks * 36u +
                        (2 * groups + end - first) * sizeof(float));
        auto d = static_cast<float *>(ctx.shared.data);
        auto bias = reinterpret_cast<int32_t *>(d + blocks);
        auto a = reinterpret_cast<int8_t *>(bias + 2 * groups);
        auto peaks = reinterpret_cast<float *>(a + blocks * 32);
        const size_t high_stride = compact ? 8 * compact_high : blocks * head_high;
        const size_t low_stride = compact ? 8 * compact_low : blocks * head_low;
        auto high = static_cast<const uint8_t *>(weight->data);
        auto low = high + tiles * high_stride;
        pack_input(d, a, input, blocks);
        alignas(128) float tmp[32];
        auto exact = [&](int i, float * dst) {
            auto h = high + i * high_stride;
            auto l = low + i * low_stride;
            if (compact) dot_q6<Q6Pass::Exact>(d, a, h, dst, l);
            else dot_dense<Dot::Exact>(d, a, h, dst, blocks, l);
        };
        if (!select) {
            for (int i = first; i < end; ++i) {
                if (i < rows / 32) exact(i, out + i * 32);
                else {
                    exact(i, tmp);
                    // A100 can issue a full vector store before applying VL.
                    for (int j = 0; j < rows % 32; ++j)
                        static_cast<volatile float *>(out)[i * 32 + j] = tmp[j];
                }
            }
            return;
        }

        // Clearing low bits rounds signed weights down. Bound the missing
        // residual per scale (K16 for compact Q6, K32 for dense INT8).
        // Each IME lane selects the correction by the combined scale sign.
        const int group = compact ? 16 : 32, residual = compact ? 3 : 15;
        bool valid = true;
        for (int b = 0; b < groups; ++b) {
            int pos = 0, neg = 0;
            for (int j = 0; j < group; ++j) {
                int v = a[b * group + j];
                pos += std::max(0, v);
                neg += std::min(0, v);
            }
            bias[2*b] = pos * residual;
            bias[2*b + 1] = neg * residual;
        }
        // <=128 K32 blocks, finite FP16 scales and <2^25 integer
        // sums (including K16 scales) rule out overflow in skipped rows.
        for (int b = 0; b < blocks; ++b)
            valid &= d[b] >= 0 && d[b] <= 0x1p80f;
        auto maximum = [&](int i) {
            int n = std::min(32, rows - i * 32);
            auto v = __riscv_vle32_v_f32m1(tmp, n);
            auto flags = __riscv_vfclass(v, n);
            valid &= __riscv_vfirst(__riscv_vmsne(__riscv_vand(flags, 0x381, n), 0, n), n) < 0;
            return __riscv_vfmv_f(__riscv_vfredmax(v, __riscv_vfmv_s_f_f32m1(-INFINITY, 1), n));
        };
        int seed = first;
        for (int i = first; i < end; ++i) {
            auto h = high + i * high_stride;
            if (compact) dot_q6<Q6Pass::Upper>(d, a, h, tmp, bias);
            else dot_dense<Dot::Upper>(d, a, h, tmp, blocks, bias);
            peaks[i - first] = maximum(i);
            if (peaks[i - first] > peaks[seed - first]) seed = i;
        }
        float best = -INFINITY;
        int token = rows;
        auto refine = [&](int i) {
            exact(i, tmp);
            float score = maximum(i);
            if (score > best || (score == best && i * 32 < token)) {
                int n = std::min(32, rows - i * 32);
                auto v = __riscv_vle32_v_f32m1(tmp, n);
                token = i * 32 + __riscv_vfirst(__riscv_vmfeq(v, score, n), n);
                best = score;
            }
        };
        refine(seed);
        auto seeds = static_cast<float *>(ctx.workspace);
        seeds[lane] = best;
        ctx.sync();
        const float threshold = *std::max_element(seeds, seeds + readers);
        for (int i = first; i < end; ++i)
            if (i != seed && peaks[i - first] >= std::max(best, threshold)) refine(i);
        // Contiguous ranges and first-match reduction preserve ties.
        // Duplicate the last candidate for a partially occupied group.
        for (unsigned j = lane; j < (lane + 1 == readers ? head_readers : lane + 1); ++j) {
            out[j] = valid ? best : NAN;
            out[j + head_readers] = float(token);
        }
    }
};

// SDK 0.2.7 reserves src[2] for an optional scale. Keep the KV views
// and the causal frontier as explicit graph dependencies in slots 3..5.
// Slot 6 is the optional sigmoid gate, slot 7 the layer's packed K frontier.
template<int D>
void attend(ggml::spacemit::context & ctx, const ggml_tensor * op) {
    const auto * k = op->src[3];
    const auto * v = op->src[4];
    const int rows = op->ne[1], kv = k->ne[2];
    const int tokens = *static_cast<const int32_t *>(op->src[5]->data) + 1;
    GGML_ASSERT(tokens > 0 && tokens + rows - 1 <= k->ne[1]);
    GGML_ASSERT(ctx.shared.size >= sizeof(attention::Scratch<D>));
    auto * packed = op->src[7] ? static_cast<int32_t *>(op->src[7]->data) : nullptr;
    const int cold = packed && op->src[7]->ne[0] == kv8::descriptor_words ? kv8::cold_rows(tokens) : -1;
    GGML_ASSERT(!packed || (k->nb[1] == D * sizeof(attention::Half) &&
                            *packed >= 0 && *packed % 64 == 0 && *packed < tokens));
    // Finish every read of the old frontier before publishing the new
    // one. The output projection also needs all heads before consuming PV.
    auto finish = [&] {
        ctx.sync();
        if (packed && rows == 1 && ctx.ith == 0) *packed = cold >= 0 ? cold : tokens / 64 * 64;
    };
    auto head = [](const ggml_tensor * t, int h) {
        return static_cast<attention::Half *>(t->data) + h * t->nb[2] / sizeof(attention::Half);
    };
    const int heads = op->src[1]->ne[0] / D;
    const int group = heads / kv;
    if (rows >= 64) {
        GGML_ASSERT(ctx.shared.size >= sizeof(attention::Tile<D>));
        auto & tile = *static_cast<attention::Tile<D> *>(ctx.shared.data);
        auto run = [&]<int width>() {
            attention::partition(heads / width, rows, ctx.ith, ctx.nth, [&](int id, int first, int count) {
                const int h = id * width, offset = (first * heads + h) * D;
                const auto * q = static_cast<const float *>(op->src[1]->data) + offset;
                const auto * gate = op->src[6] ? static_cast<const float *>(op->src[6]->data) + offset : nullptr;
                attention::tiled<D, width>(q, head(k, h / group), head(v, h / group), k->nb[1] / sizeof(attention::Half),
                                           heads, tokens + first, count, packed ? *packed : 0, gate,
                                           static_cast<float *>(ctx.workspace) + offset, tile);
            });
        };
        // Pair only within one KV head and with whole pairs per worker.
        if constexpr (D <= 128) {
            if (group % 2 == 0 && heads % (2 * ctx.nth) == 0) run.template operator()<2>();
            else run.template operator()<1>();
        } else run.template operator()<1>();
        finish();
        return;
    }
    const auto * query = static_cast<const float *>(op->src[1]->data);
    auto * output = static_cast<float *>(ctx.workspace);
    const int stride = k->nb[1] / sizeof(attention::Half), pitch = k->nb[2] / sizeof(attention::Half);
    const auto * gate = op->src[6] ? static_cast<const float *>(op->src[6]->data) : nullptr;
    // Above four rows the SDK partitions flattened heads. Odd slices
    // leave unpaired heads with a different softmax reduction order.
    const bool odd_slice = rows > 4 && ((rows * heads + ctx.nth - 1) / ctx.nth) % 2;
    if (odd_slice || !decode_gqa(D, heads, kv, gate != nullptr)) {
        attention::ranges<D>(ctx, query, head(k, 0), head(v, 0), stride, pitch, heads, group,
                             tokens, output, rows, packed ? *packed : 0, gate);
        finish();
        return;
    }
    auto dispatch = [&](auto run) {
        if constexpr (D == 256) run.template operator()<4>();
        else if (group == 2) run.template operator()<2>();
        else if (group == 4) run.template operator()<4>();
        else run.template operator()<8>();
    };
    if (rows <= 4 && int(ctx.nth) >= 2 * kv) {
        auto * parts = reinterpret_cast<attention::Partial<D> *>(output + rows * heads * D);
        dispatch([&]<int G>() {
            attention::split<G, D>(ctx, query, head(k, 0), head(v, 0), stride, pitch, kv,
                                   k->ne[1], tokens, gate, output, parts, packed, rows, cold);
        });
        finish();
        return;
    }
    auto & scratch = *static_cast<attention::Scratch<D> *>(ctx.shared.data);
    dispatch([&]<int G>() {
        attention::query_blocks<G>(ctx, rows, kv, [&]<int count>(int row, int h) {
            const int offset = (row * heads + h * G) * D;
            attention::group<G * count, D, count>(query + offset, head(k, h), head(v, h), stride,
                tokens + row, output + offset, scratch, rows == 1 && packed ? head(k, h) : nullptr,
                packed ? *packed : 0, heads * D, gate ? gate + offset : nullptr, cold);
        });
    });
    finish();
}

// Keep eight FP32 accumulators in v24..v31. The first M8 expands each
// K256 into a 576-byte scale header and eight pairs of four K16 banks.
// Subsequent M8 tiles read those banks from private TCM, not DRAM.
template<bool cached>
void direct8(const Rows8 * a, const uint8_t * b, float * out, int blocks, int stride, int rows,
             bool resume, uint8_t * cache) {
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
    1:
        .if %c[cached]
        mv t3,%[cache]
        addi %[cache],%[cache],576
        .else
        mv t3,%[b]
        beqz %[cache],5f
        li t1,576
        vsetvli zero,t1,e8,m8,ta,ma
        vle8.v v8,(t3)
        vse8.v v8,(%[cache])
        addi %[cache],%[cache],576
    5:
        .endif
        addi t1,t3,64
        .if !%c[cached]
        addi %[b],%[b],576
        .endif
        li t2,8
    2:
        .if %c[cached]
        vl4re8.v v8,(%[cache])
        addi %[cache],%[cache],512
        vl4re8.v v4,(%[cache])
        addi %[cache],%[cache],512
        .else
        vl4re8.v v8,(%[b])
        addi t0,%[b],512
        vl2re8.v v12,(t0)
        vsetvli t0,zero,e8,m1,ta,ma
        vsll.vi v14,v10,6
        vsll.vi v15,v13,6
        vand.vi v0,v9,3
        vand.vi v2,v12,3
        vand.vi v1,v8,3
        vand.vi v3,v11,3
        vmacc.vx v14,%[hi],v0
        vmacc.vx v15,%[hi],v2
        vsra.vi v8,v8,2
        vsra.vi v9,v9,2
        vmacc.vx v14,%[lo],v1
        vmacc.vx v15,%[lo],v3
        vsra.vi v10,v10,2
        vsra.vi v11,v11,2
        vsra.vi v12,v12,2
        vsra.vi v13,v13,2
        vsra.vi v14,v14,2
        vsra.vi v15,v15,2
        vmv1r.v v4,v11
        vmv1r.v v5,v12
        vmv1r.v v6,v13
        vmv1r.v v7,v15
        vmv1r.v v11,v14
        beqz %[cache],4f
        vs4r.v v8,(%[cache])
        addi %[cache],%[cache],512
        vs4r.v v4,(%[cache])
        addi %[cache],%[cache],512
    4:
        addi %[b],%[b],768
        .endif
        # Each IME2 result holds eight rows of eight columns in two
        # registers. Keep both K16 products in that order until summed.
        addi t0,%[a],32
        vl2re8.v v0,(t0)
        vsetvli t0,zero,e32,m8,ta,ma
        vmv.v.i v16,0
        vsetvli t0,zero,e32,m1,ta,ma
        smt.vmadot v16,v0,v8,i8
        smt.vmadot v18,v0,v9,i8
        smt.vmadot v20,v0,v10,i8
        smt.vmadot v22,v0,v11,i8
        vsetvli t0,zero,e32,m8,ta,ma
        vmv.v.i v8,0
        vsetvli t0,zero,e32,m1,ta,ma
        smt.vmadot v8,v1,v4,i8
        smt.vmadot v10,v1,v5,i8
        smt.vmadot v12,v1,v6,i8
        smt.vmadot v14,v1,v7,i8
        # Replicate each bank of eight signed scales over four rows.
        # The same vector scales both registers of a bank.
        vle8.v v2,(t1)
        addi t1,t1,32
        vsext.vf4 v3,v2
        smt.vpack.vv v0,v3,v3,2
        smt.vpack.vv v4,v0,v0,3
        smt.vpack.vv v6,v1,v1,3
        vmul.vv v16,v16,v4
        vmul.vv v17,v17,v4
        vmul.vv v18,v18,v5
        vmul.vv v19,v19,v5
        vmul.vv v20,v20,v6
        vmul.vv v21,v21,v6
        vmul.vv v22,v22,v7
        vmul.vv v23,v23,v7
        vle8.v v2,(t1)
        addi t1,t1,32
        vsext.vf4 v3,v2
        smt.vpack.vv v0,v3,v3,2
        smt.vpack.vv v4,v0,v0,3
        smt.vpack.vv v6,v1,v1,3
        vmacc.vv v16,v8,v4
        vmacc.vv v17,v9,v4
        vmacc.vv v18,v10,v5
        vmacc.vv v19,v11,v5
        vmacc.vv v20,v12,v6
        vmacc.vv v21,v13,v6
        vmacc.vv v22,v14,v7
        vmacc.vv v23,v15,v7
        # Only one transpose back to N32 row order.
        smt.vpack.vv v0,v16,v18,2
        smt.vpack.vv v4,v20,v22,2
        smt.vpack.vv v6,v17,v19,2
        smt.vpack.vv v16,v0,v4,3
        smt.vpack.vv v18,v1,v5,3
        smt.vpack.vv v0,v21,v23,2
        smt.vpack.vv v20,v6,v0,3
        smt.vpack.vv v22,v7,v1,3
        vsetvli t0,zero,e16,mf2,ta,ma
        vle16.v v2,(t3)
        vfwcvt.f.f.v v3,v2
        vsetvli t0,zero,e32,m1,ta,ma
        flw ft0,0(%[a])
        flw ft1,4(%[a])
        flw ft2,8(%[a])
        flw ft3,12(%[a])
        flw ft4,16(%[a])
        flw ft5,20(%[a])
        flw ft6,24(%[a])
        flw ft7,28(%[a])
        addi %[a],%[a],288
        addi t2,t2,-1
        vfmul.vf v0,v3,ft0
        vfmul.vf v1,v3,ft1
        vfmul.vf v2,v3,ft2
        vfmul.vf v4,v3,ft4
        vfmul.vf v5,v3,ft5
        vfmul.vf v6,v3,ft6
        vfmul.vf v7,v3,ft7
        vfmul.vf v3,v3,ft3
        vsetvli t0,zero,e32,m8,ta,ma
        vfcvt.f.x.v v16,v16
        vfmacc.vv v24,v0,v16
        bnez t2,2b
        addi %[k],%[k],-1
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
       : [stride] "r"(stride * sizeof(float)), [resume] "r"(resume), [lo] "r"(4), [hi] "r"(16), [cached] "i"(cached)
       : "t0", "t1", "t2", "t3", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "memory",
         "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
         "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

bool direct_prefill(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const int blocks = op->src[0]->ne[0] / 256, n = op->ne[0], m = op->ne[1];
    const int total = (m + 7) / 8;
    // Splitting M avoids duplicate activation packs and K slices, but
    // each group streams the weights again. Keep at least four M8 tiles
    // together unless each worker would have very few N32 panels.
    int groups = 1;
    if (ctx.nth == 8) {
        if (n <= 1024) groups = std::gcd(total, 8);
        else if (n <= 4096 && total >= 8) groups = std::gcd(total, total >= 16 ? 4 : 2);
    }
    const int columns = ctx.nth / groups, lane = ctx.ith % columns;
    const int tiles = total / groups, first = ctx.ith / columns * tiles * 8;
    const int rows = m - first;
    auto * a = static_cast<Rows8 *>(ctx.shared.data);
    auto * x = static_cast<const float *>(op->src[1]->data);
    auto * w = static_cast<const uint8_t *>(op->src[0]->data);
    auto * out = static_cast<float *>(op->data);
    x += size_t(first) * blocks * 256;
    out += size_t(first) * n;
    const int left = n / 32 * lane / columns, right = n / 32 * (lane + 1) / columns;
    // Split only at K256 boundaries. Each worker holds all activation
    // tiles for this slice and one expanded N32 panel, never a full matrix.
    const int fit = ctx.shared.size / (8 * sizeof(Rows8) * tiles + 576 + 8 * 1024);
    if (!fit) return false;
    const int parts = (blocks + fit - 1) / fit, chunk = (blocks + parts - 1) / parts;
    for (int k = 0; k < blocks; k += chunk) {
        const int len = std::min(chunk, blocks - k);
        for (int r = 0; r < tiles; ++r)
            pack8(a + r * len * 8, x + (r * 8 * blocks + k) * 256, len * 8, std::min(8, rows - r * 8), blocks * 8);
        auto cache = tiles > 1 ? reinterpret_cast<uint8_t *>(a + tiles * len * 8) : nullptr;
        for (int i = left; i < right; ++i) {
            auto tile = w + (size_t(i) * blocks + k) * direct_bytes;
            auto y = out + i * 32;
            direct8<false>(a, tile, y, len, n, std::min(rows, 8), k != 0, cache);
            for (int r = 1; r < tiles; ++r)
                direct8<true>(a + r * len * 8, tile, y + r * 8 * n, len, n, std::min(rows - r * 8, 8), k != 0, cache);
        }
    }
    return true;
}

// Keep the same two K16 integer products per K32 as the single-row path.
// Verification never needs a second tile or an expanded weight cache.
bool direct_batch(ggml::spacemit::context & ctx, ggml_tensor * op) {
    if (op->ne[1] > 4) return direct_prefill(ctx, op);
    const int blocks = op->src[0]->ne[0] / 32, n = op->ne[0], m = op->ne[1];
    if (ctx.shared.size < blocks * sizeof(Rows8)) return false;
    auto * a = static_cast<Rows8 *>(ctx.shared.data);
    auto * x = static_cast<const float *>(op->src[1]->data);
    auto * w = static_cast<const uint8_t *>(op->src[0]->data);
    auto * out = static_cast<float *>(op->data);
    const int left = n / 32 * ctx.ith / ctx.nth, right = n / 32 * (ctx.ith + 1) / ctx.nth;
    pack8(a, x, blocks, m, blocks);
    for (int i = left; i < right; ++i) {
        auto tile = w + size_t(i) * (blocks / 8) * direct_bytes;
        dot_q6<Q6Pass::Four>(a->scale, a->lo[0], tile, out + i*32, nullptr, blocks / 8, m, n);
    }
    return true;
}

// The SDK stores Q6_K experts as dense Q8 N32 panels but dispatches
// one route at a time. Group routes locally and share a panel across
// up to four M8 tiles. Each worker owns whole output rows, including the tail.
bool expert_batch(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const auto * bank = op->src[0], * input = op->src[1], * ids = op->src[2];
    const int n = bank->ne[1], blocks = bank->ne[0] / 32;
    const int experts = bank->ne[2], routes = ids->ne[0], tokens = ids->ne[1];
    if (tokens > 128 || experts > 256 || routes > 16 || n % 32 ||
        input->ne[1] != routes || input->type != GGML_TYPE_F32 || !ggml_is_contiguous(input) ||
        !ggml_is_contiguous(op) || __riscv_vlenb() != 128 ||
        ctx.shared.size < blocks * sizeof(Rows8) + 8 * 32 * sizeof(float)) return false;

    if (tokens == 1) {
        // Four independent streams saturate DRAM on dense N32 panels.
        // Split the concatenated routes so even a single route uses all readers.
        if (ctx.nth != 8) return false;
        if (ctx.ith % 2) return true;
        const int lane = ctx.ith / 2, tiles = n / 32;
        const int end = routes * tiles * (lane + 1) / 4;
        auto indices = static_cast<const int32_t *>(ids->data);
        auto scales = static_cast<float *>(ctx.shared.data);
        auto data = reinterpret_cast<int8_t *>(scales + blocks);
        for (int i = routes * tiles * lane / 4; i < end;) {
            const int r = i / tiles, id = indices[r];
            GGML_ASSERT(id >= 0 && id < experts);
            pack_input(scales, data, static_cast<const float *>(input->data) + r * bank->ne[0], blocks);
            const int stop = std::min(end, (r + 1) * tiles);
            auto w = static_cast<const uint8_t *>(bank->data) + size_t(id * tiles + i % tiles) * blocks * 1088;
            for (; i < stop; ++i, w += blocks * 1088)
                dot_dense(scales, data, w, static_cast<float *>(op->data) + i * 32, blocks);
        }
        return true;
    }

    int16_t head[256], next[128 * 16];
    std::fill_n(head, experts, -1);
    for (int t = tokens - 1; t >= 0; --t) {
        auto row = reinterpret_cast<const int32_t *>(static_cast<const char *>(ids->data) + t * ids->nb[1]);
        for (int r = 0; r < routes; ++r) {
            int id = row[r], index = t * routes + r;
            GGML_ASSERT(id >= 0 && id < experts);
            next[index] = head[id];
            head[id] = index;
        }
    }
    // Small N32 panels stay hot across consecutive M8 calls. For wider K
    // distribute individual M8 tasks instead, to balance skewed routes.
    const int tiles = blocks <= 16 && ctx.shared.size >= 4 * blocks * sizeof(Rows8) + 8 * 32 * sizeof(float) ? 4 : 1;
    auto a = static_cast<Rows8 *>(ctx.shared.data);
    auto tile = reinterpret_cast<float *>(a + tiles * blocks);
    auto x = static_cast<const float *>(input->data);
    auto out = static_cast<float *>(op->data);
    int task = 0;
    for (int e = 0; e < experts; ++e) {
        for (int i = head[e]; i >= 0;) {
            int indices[32], rows = 0;
            while (i >= 0 && rows < 8 * tiles) {
                indices[rows++] = i;
                i = next[i];
            }
            if (task++ % ctx.nth != ctx.ith) continue;
            if (rows % 8) std::fill_n(a + rows / 8 * blocks, blocks, Rows8{});
            for (int r = 0; r < rows; ++r) {
                auto src = x + size_t(indices[r]) * bank->ne[0];
                auto packed = a + r / 8 * blocks;
                for (int k = 0; k < blocks; ++k) pack_lane(packed[k], r % 8, src + 32 * k);
            }
            auto w = static_cast<const uint8_t *>(bank->data) + size_t(e) * n * blocks * 34;
            for (int j = 0; j < n; j += 32) {
                for (int first = 0; first < rows; first += 8) {
                    int count = std::min(8, rows - first);
                    batch8<GGML_TYPE_Q8_0>(a + first / 8 * blocks, w, tile, blocks, 32, count, false);
                    for (int r = 0; r < count; ++r) {
                        auto dst = out + size_t(indices[first + r]) * n + j;
                        __riscv_vse32(dst, __riscv_vle32_v_f32m1(tile + r * 32, 32), 32);
                    }
                }
                w += blocks * 1088;
            }
        }
    }
    return true;
}

// SDK 0.2.7 splits busy Q4_K banks across two teams of four. A whole
// team's N slice can overflow private TCM. Halve N and double the expert
// count instead: no weight movement and identical per-expert M4 groups.
struct ExpertSplit {
    ggml_tensor bank, ids, out;

    static bool eligible(const ggml_tensor * op) {
        auto w = op->src[0], x = op->src[1], indices = op->src[2];
        const int64_t n = w->ne[1], row = w->ne[0] / 32 * 19;
        return indices->ne[1] >= 32 && indices->ne[1] <= 128 && indices->ne[0] <= 16 &&
               w->ne[2] >= 16 && w->ne[2] <= 256 && n % 256 == 0 &&
               n / 4 * row > (384 << 10) && n / 8 * row <= (384 << 10) &&
               (x->ne[1] == 1 || x->ne[1] == indices->ne[0]) &&
               n * indices->ne[0] * sizeof(float) <= (384 << 10) && ggml_is_contiguous(op);
    }

    explicit ExpertSplit(const ggml_tensor * op) : bank(*op->src[0]), ids(*op->src[2]), out(*op) {
        bank.ne[1] /= 2;
        bank.ne[2] *= 2;
        bank.nb[2] /= 2;
        ids.ne[0] *= 2;
        for (int i = 1; i < 4; ++i) ids.nb[i] = ids.nb[i-1] * ids.ne[i-1];
        out.ne[0] /= 2;
        out.ne[1] *= 2;
        out.nb[1] /= 2;
        out.src[0] = &bank;
        out.src[2] = &ids;
    }

    size_t bytes() const { return GGML_PAD(ggml_nbytes(&ids) + sizeof(int32_t), 128); }

    bool run(ggml::spacemit::context & ctx, ggml_tensor * op,
             const ggml::spacemit::tensor_traits_base * sdk) {
        auto src = op->src[2];
        const int routes = src->ne[0], tokens = src->ne[1];
        const bool down = op->src[1]->ne[1] > 1;
        auto expanded = static_cast<int32_t *>(ctx.workspace);
        auto count = expanded + 2 * routes * tokens;
        if (ctx.ith == 0) {
            bool seen[256]{};
            int active = 0;
            for (int t = 0; t < tokens; ++t) {
                auto row = static_cast<const char *>(src->data) + t * src->nb[1];
                auto dst = expanded + 2 * t * routes;
                for (int r = 0; r < routes; ++r) {
                    int id = *reinterpret_cast<const int32_t *>(row + r * src->nb[0]);
                    GGML_ASSERT(id >= 0 && id < bank.ne[2] / 2);
                    active += !seen[id];
                    seen[id] = true;
                    dst[down ? r : 2*r] = 2*id;
                    dst[down ? r + routes : 2*r + 1] = 2*id + 1;
                }
            }
            *count = active;
        }
        ctx.sync();
        // All workers read the decision before the SDK reuses workspace.
        const bool split = *count >= 16;
        ctx.sync();
        if (!split) return sdk->compute_forward(ctx, op);
        ids.data = expanded;
        auto worker = ctx;
        worker.workspace = static_cast<char *>(ctx.workspace) + bytes();
        worker.workspace_size -= bytes();
        if (!sdk->compute_forward(worker, &out)) return false;
        if (down) {
            // SDK chooses input route by slot modulo routes. Its two
            // half-banks produce [half,route,N/2]; restore [route,N].
            ctx.sync();
            auto tmp = static_cast<float *>(ctx.shared.data);
            const int half = out.ne[0];
            for (int t = ctx.ith; t < tokens; t += ctx.nth) {
                auto y = static_cast<float *>(out.data) + t * routes * 2 * half;
                std::memcpy(tmp, y, 2 * routes * half * sizeof(float));
                for (int r = 0; r < routes; ++r)
                    for (int h = 0; h < 2; ++h)
                        std::memcpy(y + (2*r + h)*half, tmp + (h*routes + r)*half, half * sizeof(float));
            }
        }
        return true;
    }
};

class Gemv final : public ggml::spacemit::tensor_traits_base {
    const tensor_traits_base * sdk;
public:
    const Layout layout;
    Gemv(const tensor_traits_base * original, Layout format) : sdk(original), layout(format) {}

    bool batch_kernel() const { return layout == Layout::Dense || layout == Layout::Q5 || layout == Layout::Q8; }

    bool work_size(int n, const ggml_tensor * op, size_t & bytes) const override {
        if (layout == Layout::ExpertQ4 && op->op == GGML_OP_MUL_MAT_ID && ExpertSplit::eligible(op)) {
            ExpertSplit split(op);
            size_t other = 0;
            if (!sdk->work_size(n, op, bytes) || !sdk->work_size(n, &split.out, other)) return false;
            bytes = std::max(bytes, split.bytes() + other);
            return true;
        }
        if (op->op == GGML_OP_MUL_MAT && op->src[3]) {
            if (!op->src[4]) {
                bytes = 0; // SwiGLU only needs private TCM.
                return true;
            }
            const int rows = op->ne[1], kv = op->src[3]->ne[2];
            // The projection reuses the partials after the attention barrier.
            bytes = 0;
            if (rows > 1 && sdk && !sdk->work_size(n, op, bytes)) return false;
            if (rows <= 4 && n >= 2 * kv) {
                const int dim = op->src[3]->ne[0], heads = op->src[1]->ne[0] / dim;
                if (decode_gqa(dim, heads, kv, op->src[6] != nullptr)) {
                    const size_t partial = dim == 256 ? sizeof(attention::Partial<256>) :
                                           dim == 128 ? sizeof(attention::Partial<128>) : sizeof(attention::Partial<64>);
                    bytes = std::max(bytes, rows * heads * (n / kv) * partial);
                }
            }
            bytes += ggml_nbytes(op->src[1]);
            return true;
        }
        if (sdk) return sdk->work_size(n, op, bytes);
        bytes = 0;
        return true;
    }
    int repack(ggml_tensor * t, const void * data, size_t size) const override {
        return sdk ? sdk->repack(t, data, size) : -1;
    }
    void unpack(const ggml_tensor * t, void * data, size_t size) const override {
        GGML_ASSERT(sdk);
        sdk->unpack(t, data, size);
    }

    bool compute_forward_fused(ggml::spacemit::context & ctx, const spacemit_opnode & node) const override {
        return sdk && sdk->compute_forward_fused(ctx, node);
    }
    size_t fused_workspace_bytes(const spacemit_opnode & node) const override {
        return sdk ? sdk->fused_workspace_bytes(node) : 0;
    }

    bool compute_forward(ggml::spacemit::context & ctx, ggml_tensor * op) const override {
        const auto * input = op->src[1];
        if (op->op == GGML_OP_MUL_MAT_ID && layout == Layout::Dense && expert_batch(ctx, op)) return true;
        if (op->op == GGML_OP_MUL_MAT_ID && layout == Layout::ExpertQ4 && ctx.nth == 8 &&
            ctx.shared.size >= (384 << 10) && ExpertSplit::eligible(op))
            return ExpertSplit(op).run(ctx, op, sdk);
        const bool supported = op->op == GGML_OP_MUL_MAT && input->type == GGML_TYPE_F32 &&
                               op->type == GGML_TYPE_F32 && ggml_is_contiguous(input) &&
                               ggml_is_contiguous(op) && __riscv_vlenb() == 128;
        const bool fused = op->op == GGML_OP_MUL_MAT && op->src[3];
        // A plain SDK projection would silently omit attention or SwiGLU.
        const auto * offsets = op->src[offset_slot];
        if (!supported) return !fused && !offsets && sdk && sdk->compute_forward(ctx, op);

        const auto * weight = op->src[0];
        const int blocks = weight->ne[0] / 32;
        const auto * x = static_cast<const float *>(input->data);
        const bool swiglu = fused && !op->src[4];
        const int rows = op->ne[1];
        const bool affine = layout == Layout::Affine || layout == Layout::Q5;
        const size_t bytes = blocks * (32 + (affine ? sizeof(Affine) : sizeof(float)));
        // Q41 switches to a different FP16 computation above four rows.
        const bool short_batch = layout == Layout::Affine && rows >= 2 && rows <= 4 &&
                                 ggml_is_matrix(input) && rows * bytes <= ctx.shared.size;
        const size_t packed = rows * bytes;
        if (offsets && (layout != Layout::Affine || (rows != 1 && !short_batch) ||
                        packed + rows * blocks * sizeof(float) + (swiglu ? pair_bytes : 0) > ctx.shared.size))
            return false;
        if (fused && !swiglu) {
            switch (op->src[3]->ne[0]) {
                case 64:  attend<64>(ctx, op); break;
                case 128: attend<128>(ctx, op); break;
                case 256: attend<256>(ctx, op); break;
                default: GGML_ABORT("unsupported head dimension");
            }
            if (rows > 1 && !short_batch) {
                // Keep the shared graph immutable. Project the contiguous PV
                // rows from workspace, leaving the remainder for SDK packing.
                auto pv = *input;
                pv.data = ctx.workspace;
                auto projection = *op;
                projection.src[1] = &pv;
                if (layout == Layout::Direct) return direct_batch(ctx, &projection);
                auto next = ctx;
                const size_t size = ggml_nbytes(input);
                next.workspace = static_cast<char *>(ctx.workspace) + size;
                next.workspace_size -= size;
                return (batch_kernel() && prefill8(next, &projection)) || (sdk && sdk->compute_forward(next, &projection));
            }
            x = static_cast<const float *>(ctx.workspace);
        } else if (!swiglu && !short_batch) {
            if (layout == Layout::Direct && rows > 1) return direct_batch(ctx, op);
            if (batch_kernel() && prefill8(ctx, op)) return true;
            if (ggml_nrows(input) != 1) return sdk && sdk->compute_forward(ctx, op);
        }
        if (ctx.shared.size < bytes) return !fused && sdk && sdk->compute_forward(ctx, op);

        // Six readers help unpack small Q5_K projections. From 10 Mi
        // weights (~7.2 MiB of panels), four sustain higher bandwidth.
        // All SDK fallbacks must occur above this point: they use ctx.sync().
        unsigned lane = ctx.ith, readers = ctx.nth;
        const unsigned limit = layout == Layout::Q5 && ggml_nelements(weight) < (10 << 20) ? 6 : 4;
        if (readers > limit) {
            lane = ctx.ith * limit / readers;
            if (ctx.ith != (lane * readers + limit - 1) / limit) return true;
            readers = limit;
        }
        const auto * w = static_cast<const uint8_t *>(weight->data);
        auto * out = static_cast<float *>(op->data);
        const int tiles = (weight->ne[1] + 31) / 32;
        const int begin = tiles * lane / readers, end = tiles * (lane + 1) / readers;
        if (begin == end) return true;
        // Q4 needs a longer sequential stream. Other panels benefit from
        // alternating gate/up after one full 64-lane SiLU vector.
        float * sums = nullptr;
        if (offsets) {
            sums = reinterpret_cast<float *>(static_cast<uint8_t *>(ctx.shared.data) + packed);
            for (int j = 0; j < rows * blocks; ++j) sums[j] = sum32(x + j * 32);
        }
        auto pair = [&](size_t panel, int chunk, auto dot) {
            const auto * up = static_cast<const uint8_t *>(op->src[3]->data);
            const size_t start = bytes + (sums ? blocks * sizeof(float) : 0);
            GGML_ASSERT(start + 2 * chunk * 32 * sizeof(float) <= ctx.shared.size);
            auto * tmp = reinterpret_cast<float *>(static_cast<uint8_t *>(ctx.shared.data) + start);
            for (int i = begin; i < end; i += chunk)
                swiglu_pair(w, up, tmp, out, i, std::min(end, i + chunk), panel * blocks, dot, op, sums);
        };
        // Each worker packs into its own TCM. No barrier or TCM transfer
        // between clusters; stream consecutive output tiles from DRAM.
        if (affine) {
            auto * q = static_cast<Affine *>(ctx.shared.data);
            if (short_batch) {
                const auto run = rows == 2 ? short_q4<2> : rows == 3 ? short_q4<3> : short_q4<4>;
                run(q, x, w, out, blocks, begin, end, weight->ne[1]);
            } else if (layout == Layout::Q5) {
                pack_input<Pack::Q5>(q, x, blocks);
                if (swiglu) {
                    pair(736, 2, [&](auto p, auto y) { dot_q5(q, p, y, blocks); });
                    return true;
                }
                for (int i = begin; i < end; ++i)
                    dot_q5(q, w + size_t(i) * blocks * 736, out + i * 32, blocks);
            } else {
                pack_input<Pack::Q4>(q, x, blocks);
                if (swiglu) {
                    pair(608, 8, [&](auto p, auto y) { dot_q4(q, p, y, blocks); });
                    return true;
                }
                for (int i = begin; i < end; ++i)
                    dot_q4(q, w + size_t(i) * blocks * 608, out + i * 32, blocks);
            }
            if (sums) {
                for (int i = begin; i < end; ++i)
                    for (int r = 0; r < rows; ++r)
                        adjust(offsets, sums + r * blocks, blocks, i, out + r * weight->ne[1] + i * 32);
            }
        } else {
            auto * d = static_cast<float *>(ctx.shared.data);
            auto * a = reinterpret_cast<int8_t *>(d + blocks);
            pack_input(d, a, x, blocks);
            if (weight->type == GGML_TYPE_Q5_0) {
                auto dot = [&](auto p, auto y) { dot_dense<Dot::Signed5>(d, a, p, y, blocks); };
                if (swiglu) pair(704, 2, dot);
                else for (int i = begin; i < end; ++i)
                    dot(w + size_t(i) * blocks * 704, out + i * 32);
                return true;
            }
            if (layout == Layout::Direct) {
                auto dot = [&](auto p, auto y) { dot_q6<Q6Pass::Direct>(d, a, p, y, nullptr, blocks / 8); };
                if (swiglu) pair(direct_bytes / 8, 2, dot);
                else for (int i = begin; i < end; ++i)
                    dot(w + size_t(i) * (blocks / 8) * direct_bytes, out + i * 32);
                return true;
            }
            if (swiglu) {
                pair(1088, 2, [&](auto p, auto y) { dot_dense(d, a, p, y, blocks); });
                return true;
            }
            if (layout == Layout::Compact) {
                for (int i = begin; i < end; ++i)
                    dot_q6(d, a, w + size_t(i) * 8 * tile_bytes, out + i * 32);
            } else {
                const int full = weight->ne[1] / 32;
                for (int i = begin; i < std::min(end, full); ++i)
                    dot_dense(d, a, w + size_t(i) * blocks * 1088, out + i * 32, blocks);
                // GGUF pads the last weight tile, not the caller's logits.
                if (begin < end && end > full) {
                    alignas(128) float tail[32];
                    dot_dense(d, a, w + size_t(full) * blocks * 1088, tail, blocks);
                    for (int j = 0; j < weight->ne[1] % 32; ++j)
                        static_cast<volatile float *>(out)[full * 32 + j] = tail[j];
                }
            }
        }
        return true;
    }
};

// The ring never holds masked padding. Every call consumes only written
// rows and publishes the prefix before the next SET_ROWS can wrap.
struct RingAttention final : ggml::spacemit::tensor_traits_base {
    static bool commit_only(const ggml_tensor * op) { return op->ne[0] == 1; }

    bool work_size(int workers, const ggml_tensor * op, size_t & bytes) const override {
        if (commit_only(op)) { bytes = 0; return true; }
        const int dim = op->src[3]->ne[0], kv = op->src[3]->ne[2];
        const int group = op->ne[0] / (dim * kv);
        const size_t partial = dim == 256 ? sizeof(attention::Partial<256>) :
                               dim == 128 ? sizeof(attention::Partial<128>) : sizeof(attention::Partial<64>);
        const bool decode = op->ne[1] == 1 || op->op_params[1];
        bytes = decode && group != 16 && workers >= 2 * kv ? op->ne[1] * workers * group * partial : 0;
        return true;
    }
    int repack(ggml_tensor *, const void *, size_t) const override { return -1; }

    template<int D, int G, int groups_per_kv = 1>
    static void run(ggml::spacemit::context & ctx, ggml_tensor * op) {
        using namespace attention;
        const int kv = op->src[3]->ne[2], rows = op->src[5]->ne[0];
        const int groups = kv * groups_per_kv, heads = groups * G;
        const int tokens = *static_cast<const int32_t *>(op->src[5]->data) + 1;
        const int cold = kv8::cold_rows(tokens);
        auto frontier = static_cast<int32_t *>(op->src[8]->data);
        const int first = *frontier;
        auto prefix = op->src[7];
        constexpr int pair_bytes = kv8::packed_bytes(D, true) + kv8::packed_bytes(D, false);
        const size_t tiles = prefix->nb[1] / pair_bytes;
        auto keys = [&](int h) { return static_cast<int8_t *>(prefix->data) + h * prefix->nb[1]; };
        auto values = [&](int h) { return keys(h) + tiles * kv8::packed_bytes(D, true); };
        auto tail = [&](int index, int h) {
            return static_cast<const Half *>(op->src[index]->data) + h * kv8::ring_rows * D;
        };
        auto & s = *static_cast<Scratch<D> *>(ctx.shared.data);
        GGML_ASSERT(ctx.nth == kv8::readers && ctx.shared.size >= sizeof(Tile<D>) &&
                    ctx.shared.size >= sizeof(s) && first >= 0 && first % 64 == 0 && first <= cold &&
                    tokens - 1 + rows - first <= kv8::ring_rows &&
                    size_t(cold / 64) <= tiles);
        if (first < cold) {
            for (int i = ctx.ith; i < (cold - first) / 64 * kv; i += ctx.nth) {
                int h = i % kv, t = first + i / kv * 64, at = t % kv8::ring_rows * D;
                encode_tile(s, tail(3, h) + at, tail(4, h) + at,
                            keys(h) + kv8::offset<D, true>(t / 64, true),
                            values(h) + kv8::offset<D, false>(t / 64, true));
            }
            ctx.sync();
        }
        if (commit_only(op)) {
            if (ctx.ith == 0) {
                // Only the compression branch above synchronized the readers.
                if (first < cold) *frontier = cold;
                *static_cast<float *>(op->data) = cold;
            }
            return;
        }
        auto q = static_cast<const float *>(op->src[1]->data);
        auto gate = op->src[6] ? static_cast<const float *>(op->src[6]->data) : nullptr;
        auto out = static_cast<float *>(op->data);
        if (rows == 1 || op->op_params[1]) {
            // Each verification row uses the single-token reduction order.
            // The caller keeps the INT8 boundary fixed for the whole draft.
            GGML_ASSERT(cold == kv8::cold_rows(tokens + rows - 1));
            // G16 uses four G4 query groups per physical KV head. With
            // at least two heads all eight workers scan unsplit sequences.
            const int chunks = std::max(1, int(ctx.nth) / groups);
            const int length = kv8::attention_span(tokens, op->op_params[0]) / chunks;
            auto parts = static_cast<Partial<D> *>(ctx.workspace);
            for (int i = ctx.ith; i < rows * groups * chunks; i += ctx.nth) {
                const int group = i / chunks, row = group / groups;
                const int h = group % groups / groups_per_kv, start = i % chunks * length;
                auto query = q + group * G * D;
                int count = std::clamp(tokens + row - start, 0, length), n = std::clamp(cold - start, 0, count);
                if (n) accumulate<G, D, 1, true, true>(query, reinterpret_cast<Half *>(keys(h)),
                    reinterpret_cast<Half *>(values(h)), D, n, s, nullptr, 0, 0, n, 0, start);
                if (count > n) accumulate<G, D, 1, false, true>(query, tail(3, h), tail(4, h),
                    D, count, s, nullptr, 0, 0, count, n, start);
                for (int j = 0; j < G; ++j) {
                    if (chunks == 1) {
                        const int offset = (group * G + j) * D;
                        for (int d = 0; d < D; d += 64) {
                            auto x = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(s.acc[j] + d, 64), 64);
                            auto y = __riscv_vfmul(x, 1.f / s.sum[j], 64);
                            if (gate) y = __riscv_vfmul(y, __riscv_vle32_v_f32m2(gate + offset + d, 64), 64);
                            __riscv_vse32(out + offset + d, y, 64);
                        }
                    } else {
                        auto & p = parts[i * G + j];
                        p.peak = count ? s.peak[j] : -INFINITY;
                        if (!count) continue;
                        p.sum = s.sum[j];
                        __riscv_vse16(p.acc, load<D>(s.acc[j]), D);
                    }
                }
            }
            if (chunks > 1) reduce_parts<G>(ctx, parts, rows, groups, chunks, gate, out);
        } else {
            auto & tile = *static_cast<Tile<D> *>(ctx.shared.data);
            // Pair queries sharing a KV head when both fit in TCM.
            // Each pair expands the compressed K/V panels only once.
            constexpr int width = D <= 128 ? 2 : 1;
            partition(heads / width, rows, ctx.ith, ctx.nth, [&](int id, int row, int count) {
                int h = id * width / (G * groups_per_kv), offset = (row * heads + id * width) * D;
                tiled<D, width, true>(q + offset, tail(3, h), tail(4, h), D, heads, tokens + row, count,
                                      cold, gate ? gate + offset : nullptr, out + offset, tile, keys(h), values(h));
            });
        }
        ctx.sync();
        if (ctx.ith == 0) *frontier = cold;
    }
    bool compute_forward(ggml::spacemit::context & ctx, ggml_tensor * op) const override {
        auto dispatch = [&]<int D>() {
            if (commit_only(op)) return run<D, 2>(ctx, op);
            switch (op->ne[0] / (D * op->src[3]->ne[2])) {
                case 2: run<D, 2>(ctx, op); break;
                case 4: run<D, 4>(ctx, op); break;
                case 8: run<D, 8>(ctx, op); break;
                case 16: run<D, 4, 4>(ctx, op); break;
                default: GGML_ABORT("unsupported compact KV group");
            }
        };
        switch (op->src[3]->ne[0]) {
            case 64: dispatch.template operator()<64>(); break;
            case 128: dispatch.template operator()<128>(); break;
            case 256: run<256, 4>(ctx, op); break;
            default: GGML_ABORT("unsupported compact KV geometry");
        }
        return true;
    }
};

// Q41 rounds m/scale to an integer. Add (scale*zp - m) * sum(x)
// per K32 group to the IME2 result. Each reader owns whole N32 tiles.
struct OffsetCorrection final : ggml::spacemit::tensor_traits_base {
    bool work_size(int, const ggml_tensor *, size_t & bytes) const override { bytes = 0; return true; }
    int repack(ggml_tensor *, const void *, size_t) const override { return -1; }
    template<int batch>
    static void apply(ggml_tensor * op, int row, int lane, int readers) {
        auto delta = static_cast<const _Float16 *>(op->src[0]->data);
        const int blocks = op->src[1]->ne[0];
        const int width = op->ne[0];
        auto base = static_cast<const float *>(op->src[3]->data) + row * width;
        auto dst = static_cast<float *>(op->data) + row * width;
        auto sums = static_cast<const float *>(op->src[1]->data) + row * blocks;
        // Reuse each offset vector across eight prefill rows. Keep the
        // K32 accumulation order identical to single-token decoding.
        for (int col = lane * 32; col < width; col += readers * 32) {
            auto p = delta + col * blocks;
            auto start = base + col;
            auto y0 = __riscv_vle32_v_f32m1(start, 32);
            vfloat32m1_t y1, y2, y3, y4, y5, y6, y7;
            if constexpr (batch > 1) y1 = __riscv_vle32_v_f32m1(start + width, 32);
            if constexpr (batch > 2) y2 = __riscv_vle32_v_f32m1(start + 2*width, 32);
            if constexpr (batch > 3) y3 = __riscv_vle32_v_f32m1(start + 3*width, 32);
            if constexpr (batch > 4) y4 = __riscv_vle32_v_f32m1(start + 4*width, 32);
            if constexpr (batch > 5) y5 = __riscv_vle32_v_f32m1(start + 5*width, 32);
            if constexpr (batch > 6) y6 = __riscv_vle32_v_f32m1(start + 6*width, 32);
            if constexpr (batch > 7) y7 = __riscv_vle32_v_f32m1(start + 7*width, 32);
            for (int j = 0; j < blocks; ++j) {
                auto d = __riscv_vfwcvt_f_f_v_f32m1(__riscv_vle16_v_f16mf2(p + j*32, 32), 32);
                auto s = sums + j * batch;
                y0 = __riscv_vfmacc(y0, s[0], d, 32);
                if constexpr (batch > 1) y1 = __riscv_vfmacc(y1, s[1], d, 32);
                if constexpr (batch > 2) y2 = __riscv_vfmacc(y2, s[2], d, 32);
                if constexpr (batch > 3) y3 = __riscv_vfmacc(y3, s[3], d, 32);
                if constexpr (batch > 4) y4 = __riscv_vfmacc(y4, s[4], d, 32);
                if constexpr (batch > 5) y5 = __riscv_vfmacc(y5, s[5], d, 32);
                if constexpr (batch > 6) y6 = __riscv_vfmacc(y6, s[6], d, 32);
                if constexpr (batch > 7) y7 = __riscv_vfmacc(y7, s[7], d, 32);
            }
            auto out = dst + col;
            __riscv_vse32(out, y0, 32);
            if constexpr (batch > 1) __riscv_vse32(out + width, y1, 32);
            if constexpr (batch > 2) __riscv_vse32(out + 2*width, y2, 32);
            if constexpr (batch > 3) __riscv_vse32(out + 3*width, y3, 32);
            if constexpr (batch > 4) __riscv_vse32(out + 4*width, y4, 32);
            if constexpr (batch > 5) __riscv_vse32(out + 5*width, y5, 32);
            if constexpr (batch > 6) __riscv_vse32(out + 6*width, y6, 32);
            if constexpr (batch > 7) __riscv_vse32(out + 7*width, y7, 32);
        }
    }
    bool compute_forward(ggml::spacemit::context & ctx, ggml_tensor * op) const override {
        // The reduction and its consumers share the same dispatch view.
        // Only consumers have a base projection in slot 3.
        if (!op->src[3]) {
            auto input = op->src[1];
            auto out = static_cast<float *>(op->data);
            const int blocks = op->ne[0];
            // Pack each M8 tile by K32 so one offset vector consumes adjacent
            // scalars. Partition the blocks, not the interleaved output rows.
            const int begin = blocks * ctx.ith / ctx.nth;
            const int end = blocks * (ctx.ith + 1) / ctx.nth;
            for (int r = 0; r < op->ne[1]; r += 8) {
                const int rows = std::min(8, int(op->ne[1]) - r);
                for (int i = 0; i < rows; ++i) {
                    auto x = reinterpret_cast<const float *>(static_cast<const char *>(input->data) + (r+i) * input->nb[1]);
                    for (int j = begin; j < end; ++j) out[r * blocks + j * rows + i] = sum32(x + j * 32);
                }
            }
            return true;
        }
        // Split M8 tiles across groups of N32 readers.
        // Beyond four groups the extra offset streams cost more than they save.
        const int tiles = op->ne[1] / 8;
        const int groups = std::gcd(tiles, std::gcd(int(ctx.nth), 4));
        const int readers = ctx.nth / groups;
        for (int t = ctx.ith / readers; t < tiles; t += groups)
            apply<8>(op, t * 8, ctx.ith % readers, readers);
        // Stream offsets once for the tail, not once per remaining row.
        switch (op->ne[1] % 8) {
            case 1: apply<1>(op, tiles * 8, ctx.ith, ctx.nth); break;
            case 2: apply<2>(op, tiles * 8, ctx.ith, ctx.nth); break;
            case 3: apply<3>(op, tiles * 8, ctx.ith, ctx.nth); break;
            case 4: apply<4>(op, tiles * 8, ctx.ith, ctx.nth); break;
            case 5: apply<5>(op, tiles * 8, ctx.ith, ctx.nth); break;
            case 6: apply<6>(op, tiles * 8, ctx.ith, ctx.nth); break;
            case 7: apply<7>(op, tiles * 8, ctx.ith, ctx.nth); break;
        }
        return true;
    }
};
} // namespace

ggml_tensor * ring_attention(ggml_context * c, ggml_tensor * storage, ggml_tensor * input,
                             ggml_tensor * k, ggml_tensor * v, ggml_tensor * slots,
                             ggml_tensor * gate, ggml_tensor * prefix, ggml_tensor * frontier, int capacity,
                             bool commit_only, bool verify) {
    static RingAttention kernel;
    auto matrix = ggml_reshape_2d(c, storage, storage->ne[0], ggml_nrows(storage));
    GGML_ASSERT(ggml_backend_view_init(matrix) == GGML_STATUS_SUCCESS);
    matrix->extra = &kernel;
    auto op = commit_only ? ggml_new_tensor_1d(c, GGML_TYPE_F32, 1)
                          : ggml_new_tensor_2d(c, GGML_TYPE_F32, input->ne[0] * input->ne[1], input->ne[2]);
    op->op = GGML_OP_MUL_MAT;
    // Only round the virtual split range. Each reader clamps to the live
    // token count before addressing either the prefix or the FP16 ring.
    const int chunks = std::max(1, kv8::readers / int(k->ne[2]));
    op->op_params[0] = GGML_PAD(capacity, 64 * chunks);
    op->op_params[1] = verify;
    op->src[0] = matrix;
    // The SDK requires an FP32 activation even for a state-only dispatch.
    op->src[1] = input;
    if (!commit_only)
        op->src[1] = ggml_is_contiguous(input) ? ggml_reshape_2d(c, input, op->ne[0], op->ne[1])
                                              : ggml_cont_2d(c, input, op->ne[0], op->ne[1]);
    op->src[3] = k;
    op->src[4] = v;
    op->src[5] = slots;
    op->src[6] = gate;
    op->src[7] = prefix;
    op->src[8] = frontier;
    return op;
}

ggml_tensor * correct_q41(ggml_context * c, ggml_tensor * residual, ggml_tensor * x, ggml_tensor * product,
                           ggml_tensor *& sums) {
    static OffsetCorrection correction;
    if (ggml_is_matrix(x) && x->ne[1] <= 4 && ggml_is_contiguous(x) && fits_corrected(x)) {
        auto kernel = dynamic_cast<const Gemv *>(
            static_cast<const ggml::spacemit::tensor_traits_base *>(product->src[0]->extra));
        if (kernel && kernel->layout == Layout::Affine) {
            product->src[offset_slot] = residual;
            return product;
        }
    }
    GGML_ASSERT(x->nb[0] == sizeof(float) && ggml_is_matrix(x) && ggml_is_contiguous(product));
    auto matrix = ggml_reshape_2d(c, residual, x->ne[0] / 32, product->ne[0]);
    GGML_ASSERT(ggml_backend_view_init(matrix) == GGML_STATUS_SUCCESS);
    matrix->extra = &correction;
    // Consecutive Q/K/V or gate/up projections reuse the same graph node.
    if (!sums || sums->src[1] != x) {
        sums = ggml_new_tensor_2d(c, GGML_TYPE_F32, x->ne[0] / 32, x->ne[1]);
        sums->op = GGML_OP_MUL_MAT;
        sums->src[0] = matrix;
        sums->src[1] = x;
    }
    auto op = ggml_dup_tensor(c, product);
    op->op = GGML_OP_MUL_MAT;
    op->src[0] = matrix;
    op->src[1] = sums;
    op->src[3] = product;
    return op;
}

ggml_tensor * project_swiglu(ggml_context * c, ggml_tensor * gate, ggml_tensor * up, ggml_tensor * x,
                             ggml_tensor * gate_delta, ggml_tensor * up_delta) {
    auto * kernel = dynamic_cast<const Gemv *>(static_cast<const ggml::spacemit::tensor_traits_base *>(gate->extra));
    // Both weights must use the same kernel and complete N32 panels.
    // Dense Q6_K may have a padded last tile; compact Q6_K is a head only.
    if (!kernel || kernel->layout == Layout::Compact || gate->ne[1] % 32 || up->extra != gate->extra) return nullptr;
    if (gate_delta && !fits_corrected(x, pair_bytes)) return nullptr;
    auto * op = ggml_mul_mat(c, gate, x);
    // Slot 2 is reserved by the SDK.
    op->src[3] = up;
    op->src[offset_slot] = gate_delta;
    op->src[offset_slot + 1] = up_delta;
    return op;
}

ggml_tensor * project_gqa(ggml_context * c, ggml_tensor * weight, ggml_tensor * query,
                          ggml_tensor * keys, ggml_tensor * values, ggml_tensor * slots,
                          ggml_tensor * gate, ggml_tensor * packed, ggml_tensor * residual) {
    const int kv = keys->ne[2], rows = query->ne[2];
    if (keys->ne[1] < 128 || rows > 128 || !ggml_is_contiguous(query)) return nullptr;
    const char * workers = std::getenv("GGML_SPACEMIT_WORKERS");
    const int nth = workers ? std::atoi(workers) : 8;
    const int dim = query->ne[0], heads = query->ne[1];
    const bool grouped = decode_gqa(dim, heads, kv, gate != nullptr);
    if (rows < 64 && !grouped) {
        // Other GQA ratios never split KV. Follow the SDK's head ranges
        // even in the first cache bucket, where it scans a mostly masked tail.
        // A separate gate does not change the SDK's split-KV decision.
        // Keep gated G2/G4/G8 on the SDK unless dispatch supports the split.
        if (dim > 128 || heads == kv || (gate && decode_gqa(dim, heads, kv, false))) return nullptr;
    } else if (dim == 256 && keys->ne[1] < 512 && ((rows >= 2 && rows <= 4) || rows >= 64)) {
        // Short gated split-KV and tiled batches are faster on the SDK.
        return nullptr;
    } else if (rows <= 4 && keys->ne[1] < 128 * (nth / kv)) {
        // SDK 0.2.7 requires at least 128 keys per split.
        return nullptr;
    }
    auto * gemv = dynamic_cast<const Gemv *>(static_cast<const ggml::spacemit::tensor_traits_base *>(weight->extra));
    if (!gemv || (rows < 64 && gemv->layout == Layout::Q5)) return nullptr;
    // The correction must sum PV, not Q. Only M1..4 consume PV directly
    // in the affine kernel; larger batches need the separate graph node.
    if (residual && (gemv->layout != Layout::Affine || rows > 4 || !fits_corrected(query))) return nullptr;
    auto * op = ggml_mul_mat(c, weight, ggml_reshape_2d(c, query, weight->ne[0], rows));
    op->src[3] = keys;
    op->src[4] = values;
    op->src[5] = slots;
    op->src[6] = gate;
    op->src[7] = packed;
    op->src[offset_slot] = residual;
    return op;
}

void attach_split_head(ggml_tensor * weight, bool compact) {
    static SplitHead dense(false), narrow(true);
    weight->extra = compact ? &narrow : &dense;
}

ggml_tensor * project_candidates(ggml_context * c, ggml_tensor * weight, ggml_tensor * x, ggml_tensor * draft) {
    // SDK 0.2.7 rejects views of packed Q8_0. Dispatch the private
    // projection on the full weight; only its output is reduced.
    GGML_ASSERT(dynamic_cast<const SplitHead *>(
        static_cast<const ggml::spacemit::tensor_traits_base *>(weight->extra)));
    auto op = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2 * head_readers, x->ne[1]);
    op->op = GGML_OP_MUL_MAT;
    op->src[0] = weight;
    op->src[1] = x;
    op->src[3] = draft;
    return op;
}

void attach_gemv(ggml_tensor * weight, bool compact) {
    // SDK 0.2.7 uses one immutable trait per panel format.
    auto * sdk = static_cast<const ggml::spacemit::tensor_traits_base *>(weight->extra);
    if (weight->type == GGML_TYPE_Q4_K && weight->ne[2] > 1) {
        static Gemv experts(sdk, Layout::ExpertQ4);
        weight->extra = &experts;
    } else if (weight->type == GGML_TYPE_Q6_K && weight->view_src) {
        static Gemv direct(nullptr, Layout::Direct);
        weight->extra = &direct;
    } else if (compact) {
        static Gemv head(sdk, Layout::Compact);
        weight->extra = &head;
    } else if (weight->type == GGML_TYPE_Q5_K) {
        // Same allocation size as Q51, different payload. Never delegate.
        static Gemv five(nullptr, Layout::Q5);
        weight->extra = &five;
    } else if (weight->type == GGML_TYPE_Q5_0) {
        // Private Q5_0 panels are not SDK Q8_0. Never delegate a read
        // or repack to the SDK: its stride would overrun the allocation.
        static Gemv signed5(nullptr, Layout::Q8);
        weight->extra = &signed5;
    } else if (weight->type == GGML_TYPE_Q8_0) {
        static Gemv eight(sdk, Layout::Q8);
        weight->extra = &eight;
    } else if (weight->type == GGML_TYPE_Q6_K) {
        static Gemv dense(sdk, Layout::Dense);
        weight->extra = &dense;
    } else {
        static Gemv affine(sdk, Layout::Affine);
        weight->extra = &affine;
    }
}
