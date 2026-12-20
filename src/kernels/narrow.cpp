#include "narrow.h"
#include <spacemit-context.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <riscv_vector.h>
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace {
struct Q4 {
    ggml_fp16_t d, dmin;
    uint8_t scales[12], qs[128];
};
struct Q8 {
    float d;
    int8_t qs[256];
    int16_t sums[16];
};
static_assert(sizeof(Q4) == 144 && sizeof(Q8) == 292);

// One 256-element superblock from eight rows. The SDK reserves 152 bytes
// per row. Expand only metadata, retaining both multipliers and all 6 bits.
struct Weights {
    float d[8], dmin[8];
    uint8_t scale[8][8], minimum[8][8];
    uint8_t data[8][8][16];
};
static_assert(sizeof(Weights) == 8 * 152);
struct Inputs {
    float d[8];
    int16_t sum[8][8];
    int8_t data[8][2][8][16];
};

void pack_row(Weights & w, int r, const Q4 & q) {
    w.d[r] = ggml_fp16_to_fp32(q.d);
    w.dmin[r] = ggml_fp16_to_fp32(q.dmin);
    for (int j = 0; j < 4; ++j) {
        w.scale[j][r] = q.scales[j] & 63;
        w.minimum[j][r] = q.scales[j + 4] & 63;
        w.scale[j + 4][r] = (q.scales[j + 8] & 15) | ((q.scales[j] >> 6) << 4);
        w.minimum[j + 4][r] = (q.scales[j + 8] >> 4) | ((q.scales[j + 4] >> 6) << 4);
        for (int p = 0; p < 16; ++p) {
            const uint8_t a = q.qs[32*j + p], b = q.qs[32*j + p + 16];
            w.data[2*j][r][p] = (a & 15) | (b << 4);
            w.data[2*j + 1][r][p] = (a >> 4) | (b & 240);
        }
    }
}

// IME2 multiplies [8,16] by [8,16]^T twice. The narrow GGML reference
// reduces each 32-element group in int16 before scaling, including wrap.
inline vint32m2_t dot32(const int8_t * a, const uint8_t * b) {
    vint32m2_t dot;
    asm volatile(
        "vsetvli t0,zero,e8,m1,ta,ma\n\t"
        "vl2re8.v v8,(%1)\n\t"
        "vle8.v v10,(%2)\n\t"
        "vand.vi v11,v10,15\n\t"
        "vsrl.vi v10,v10,4\n\t"
        "vsetvli t0,zero,e32,m2,ta,ma\n\t"
        "vmv.v.i %0,0\n\t"
        "vsetvli t0,zero,e32,m1,ta,ma\n\t"
        "vmadot %0,v8,v11,i8\n\t"
        "vmadot %0,v9,v10,i8"
        : "=&vr"(dot) : "r"(a), "r"(b) : "t0", "memory", "v8", "v9", "v10", "v11");
    return dot;
}

// Interleaving equal operands doubles the live prefix on each vpack.
// Eight row sums or scales become eight runs of eight identical lanes.
template<class Pair, class Vector>
inline Pair broadcast_rows(Vector v) {
    constexpr int bits = std::is_same_v<Pair, vint16m2_t> ? 16 : 32;
    Pair rows;
    asm volatile(
        "vsetvli t0,zero,e%2,m1,ta,ma\n\t"
        "smt.vpack.vv v4,%1,%1,0\n\t"
        "smt.vpack.vv v6,v4,v4,0\n\t"
        "smt.vpack.vv %0,v6,v6,0"
        : "=&vr"(rows) : "vr"(v), "i"(bits) : "t0", "v4", "v5", "v6", "v7");
    return rows;
}

// Each group has eight unsigned 6-bit coefficients. Broadcast the packed
// word before widening instead of gathering individual lanes.
inline vint16m1_t columns(const uint8_t * p, int rows) {
    uint64_t word;
    std::memcpy(&word, p, sizeof(word));
    auto bytes = __riscv_vreinterpret_v_u64m1_u8m1(__riscv_vmv_v_x_u64m1(word, rows));
    auto values = __riscv_vlmul_trunc_v_u8m1_u8mf2(bytes);
    return __riscv_vreinterpret_v_u16m1_i16m1(__riscv_vzext_vf2_u16m1(values, 8 * rows));
}

template<bool single, int width>
void tile(const Inputs * x, const Weights * w, int blocks, float * out, int rows) {
    const int vl = single ? 8 : 8 * rows;
    auto acc = __riscv_vfmv_v_f_f32m2(0, vl);
    for (int b = 0; b < blocks; ++b) {
        auto dot = __riscv_vmv_v_x_i32m2(0, vl), bias = dot;
        for (int j = 0; j < 8; ++j) {
            auto minimum = columns(w[b].minimum[j], rows);
            if constexpr (single) {
                bias = __riscv_vwmacc(bias, x[b].sum[j][0], minimum, vl);
            } else {
                auto sums = broadcast_rows<vint16m2_t>(__riscv_vle16_v_i16m1(x[b].sum[j], 8));
                bias = __riscv_vwmacc(bias, __riscv_vget_i16m1(sums, 0), minimum, vl);
            }
            auto product = dot32(x[b].data[j][0][0], w[b].data[j][0]);
            // Preserve the reference's int16 wrap before the widening MAC.
            auto lo = __riscv_vncvt_x_x_w_i16m1(product, vl);
            dot = __riscv_vwmacc(dot, lo, columns(w[b].scale[j], rows), vl);
        }
        vfloat32m2_t dx;
        if constexpr (!single) dx = broadcast_rows<vfloat32m2_t>(__riscv_vle32_v_f32m1(x[b].d, 8));
        auto scale = [&](const float * p) {
            auto v = __riscv_vle32_v_f32m2(p, 8);
            if constexpr (single) return __riscv_vfmul(v, x[b].d[0], vl);
            for (int i = 8; i < vl; i *= 2) v = __riscv_vslideup(v, v, i, 2 * i);
            return __riscv_vfmul(dx, v, vl);
        };
        acc = __riscv_vfnmsac_vv_f32m2(acc, scale(w[b].dmin), __riscv_vfcvt_f_x_v_f32m2(bias, vl), vl);
        acc = __riscv_vfmacc_vv_f32m2(acc, scale(w[b].d), __riscv_vfcvt_f_x_v_f32m2(dot, vl), vl);
    }
    if constexpr (single) {
        __riscv_vse32(out, acc, vl);
    } else {
        auto lane = __riscv_vid_v_u32m2(vl);
        auto col = __riscv_vand_vx_u32m2(lane, 7, vl);
        auto row = __riscv_vsrl_vx_u32m2(lane, 3, vl);
        auto offsets = __riscv_vsll_vx_u32m2(__riscv_vmacc_vx_u32m2(col, width, row, vl), 2, vl);
        __riscv_vsuxei32_v_f32m2(out, offsets, acc, vl);
    }
}

template<int width>
class Narrow final : public ggml::spacemit::tensor_traits_base {
public:
    bool work_size(int, const ggml_tensor * op, size_t & bytes) const override {
        bytes = sizeof(Inputs) * ((op->ne[1] + 7) / 8) * (op->src[0]->ne[0] / 256);
        return true;
    }
    int repack(ggml_tensor * t, const void * data, size_t size) const override {
        if (size != ggml_nbytes(t)) return -1;
        auto src = static_cast<const Q4 *>(data);
        auto dst = static_cast<Weights *>(t->data);
        const int blocks = t->ne[0] / 256;
        for (int r = 0; r < width; ++r)
            for (int b = 0; b < blocks; ++b) pack_row(dst[r/8 * blocks + b], r%8, src[r * blocks + b]);
        return 0;
    }
    void unpack(const ggml_tensor * t, void * data, size_t size) const override {
        GGML_ASSERT(size == ggml_nbytes(t));
        auto dst = static_cast<Q4 *>(data);
        const int blocks = t->ne[0] / 256;
        for (int i = 0; i < width * blocks; ++i) {
            int r = i / blocks % 8;
            auto & w = static_cast<const Weights *>(t->data)[i / blocks / 8 * blocks + i % blocks];
            auto & q = dst[i];
            q.d = ggml_fp32_to_fp16(w.d[r]);
            q.dmin = ggml_fp32_to_fp16(w.dmin[r]);
            for (int j = 0; j < 4; ++j) {
                q.scales[j] = w.scale[j][r] | ((w.scale[j+4][r] >> 4) << 6);
                q.scales[j+4] = w.minimum[j][r] | ((w.minimum[j+4][r] >> 4) << 6);
                q.scales[j+8] = (w.scale[j+4][r] & 15) | (w.minimum[j+4][r] << 4);
                for (int p = 0; p < 16; ++p) {
                    auto a = w.data[2*j][r][p], b = w.data[2*j+1][r][p];
                    q.qs[32*j+p] = (a & 15) | (b << 4);
                    q.qs[32*j+p+16] = (a >> 4) | (b & 240);
                }
            }
        }
    }
    bool compute_forward(ggml::spacemit::context & ctx, ggml_tensor * op) const override {
        if (__riscv_vlenb() != 128 || !ggml_is_contiguous(op->src[1]) || !ggml_is_contiguous(op)) return false;
        auto x = static_cast<Inputs *>(ctx.workspace);
        auto w = static_cast<const Weights *>(op->src[0]->data);
        auto in = static_cast<const float *>(op->src[1]->data);
        auto out = static_cast<float *>(op->data);
        auto quant = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
        const int blocks = op->src[0]->ne[0] / 256, m = op->ne[1], tiles = (m + 7) / 8;
        for (int i = ctx.ith; i < tiles * blocks; i += ctx.nth) {
            auto & a = x[i];
            int start = i / blocks * 8;
            if (start + 8 > m) memset(&a, 0, sizeof(a));
            for (int r = 0; r < 8 && start + r < m; ++r) {
                Q8 q;
                quant(in + ((start + r) * blocks + i % blocks) * 256, &q, 256);
                a.d[r] = q.d;
                for (int j = 0; j < 8; ++j) {
                    a.sum[j][r] = q.sums[2*j] + q.sums[2*j+1];
                    memcpy(a.data[j][0][r], q.qs + j*32, 16);
                    memcpy(a.data[j][1][r], q.qs + j*32 + 16, 16);
                }
            }
        }
        ctx.sync();
        constexpr int panels = width / 8;
        for (int i = ctx.ith; i < tiles * panels; i += ctx.nth) {
            int start = i / panels * 8;
            auto in_tile = x + i/panels * blocks;
            auto weights = w + i%panels * blocks;
            auto dst = out + start*width + i%panels*8;
            if (m - start == 1) tile<true, width>(in_tile, weights, blocks, dst, 1);
            else tile<false, width>(in_tile, weights, blocks, dst, std::min(8, m-start));
        }
        return true;
    }
};
} // namespace

void attach_narrow(ggml_tensor * t) {
    static Narrow<32> trait;
    if (t->type != GGML_TYPE_Q4_K || t->ne[1] != 32 || !ggml_is_matrix(t) || !t->extra ||
        ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(t->buffer), t) < 4 * sizeof(Weights) * (t->ne[0]/256))
        throw std::runtime_error("incompatible Q4_K allocation");
    t->extra = &trait;
}

ggml_tensor * narrow_gate(ggml_context * ctx, const ggml_tensor * source) {
    GGML_ASSERT(source->type == GGML_TYPE_Q4_K && source->ne[1] == 16 && ggml_is_matrix(source));
    auto storage = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, 2 * sizeof(Weights) * (source->ne[0] / 256));
    auto gate = ggml_dup_tensor(ctx, source);
    gate->view_src = storage;
    return ggml_set_name(gate, source->name);
}

void pack_gate(ggml_tensor * t, const void * source) {
    static Narrow<16> trait;
    GGML_ASSERT(t->ne[1] == 16 && t->view_src && ggml_nbytes(t->view_src) == 2 * sizeof(Weights) * (t->ne[0] / 256));
    t->extra = &trait;
    GGML_ASSERT(trait.repack(t, source, ggml_nbytes(t)) == 0);
}
