#include <ggml-backend.h>
#include <rvv_kernels.h>
#include <algorithm>
#include <cstring>

namespace {
using Half = _Float16;
using Tensor = ggml_tensor *;
constexpr int width = 72, tile = 64, limit = 1088;

// One head per worker. Keep all transposed keys and dense values in TCM
// across query tiles. Preserve the SDK's 64-key online softmax boundaries.
struct Scratch {
    Half keys[limit / tile][width][tile], values[limit][width];
    float queries[tile][width], scores[tile * tile], output[tile * width];
};
static_assert(sizeof(Scratch) <= 384 * 1024);

void dot(Scratch & s, int block, int rows, int len) {
    for (int i = 0; i < rows; i += 8) {
        auto a = __riscv_vfmv_v_f_f32m2(0, len);
        auto b = a, c = a, d = a, e = a, f = a, g = a, h = a;
        for (int j = 0; j < width; ++j) {
            // One expansion shared by eight FP32 FMAs beats eight widening FMAs on A100.
            auto k = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(s.keys[block][j], len), len);
            a = __riscv_vfmacc_vf_f32m2(a, s.queries[i][j], k, len);
            b = __riscv_vfmacc_vf_f32m2(b, s.queries[i+1][j], k, len);
            c = __riscv_vfmacc_vf_f32m2(c, s.queries[i+2][j], k, len);
            d = __riscv_vfmacc_vf_f32m2(d, s.queries[i+3][j], k, len);
            e = __riscv_vfmacc_vf_f32m2(e, s.queries[i+4][j], k, len);
            f = __riscv_vfmacc_vf_f32m2(f, s.queries[i+5][j], k, len);
            g = __riscv_vfmacc_vf_f32m2(g, s.queries[i+6][j], k, len);
            h = __riscv_vfmacc_vf_f32m2(h, s.queries[i+7][j], k, len);
        }
        float * p = s.scores + i * tile;
        __riscv_vse32(p, a, len);
        __riscv_vse32(p + tile, b, len);
        __riscv_vse32(p + 2*tile, c, len);
        __riscv_vse32(p + 3*tile, d, len);
        __riscv_vse32(p + 4*tile, e, len);
        __riscv_vse32(p + 5*tile, f, len);
        __riscv_vse32(p + 6*tile, g, len);
        __riscv_vse32(p + 7*tile, h, len);
    }
}

// One score row fits in m2. Keep it live through both reductions.
void softmax(Scratch & s, int rows, int len, float * peak, float * sum) {
    using namespace spacemit_kernels::rvv::detail;
    for (int i = 0; i < rows; ++i) {
        float * p = s.scores + i * tile;
        auto x = __riscv_vle32_v_f32m2(p, len);
        auto m = __riscv_vfredmax(x, __riscv_vfmv_v_f_f32m1(peak[i], 1), len);
        float next = __riscv_vfmv_f_s_f32m1_f32(m);
        if (next > peak[i]) {
            float factor = expf(peak[i] - next);
            rvv_scale_f32(s.output + i * width, factor, width);
            sum[i] *= factor;
            peak[i] = next;
        }
        auto prob = rvv_expf_approx_f32m2(__riscv_vfsub(x, next, len), len);
        __riscv_vse32(p, prob, len);
        sum[i] += reduce_sum_f32m2_vlen1024(prob, len);
    }
}

// IME2's PV kernel rounds probabilities to half. Widen V instead.
template<int group>
void accumulate(Scratch & s, int first, int begin, int end, int len) {
    // Six m4 accumulators leave room for both the half and widened V.
    static_assert(group == 4 || group == 6);
    for (int i = begin; i < end; i += group) {
        float * out = s.output + i * width;
        const float * p = s.scores + i * tile;
        auto a = __riscv_vle32_v_f32m4(out, width);
        auto b = __riscv_vle32_v_f32m4(out + width, width);
        auto c = __riscv_vle32_v_f32m4(out + 2*width, width);
        auto d = __riscv_vle32_v_f32m4(out + 3*width, width);
        vfloat32m4_t e, f;
        if constexpr (group == 6) {
            e = __riscv_vle32_v_f32m4(out + 4*width, width);
            f = __riscv_vle32_v_f32m4(out + 5*width, width);
        }
        for (int j = 0; j < len; ++j) {
            auto v = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(s.values[first+j], width), width);
            a = __riscv_vfmacc_vf_f32m4(a, p[j], v, width);
            b = __riscv_vfmacc_vf_f32m4(b, p[tile+j], v, width);
            c = __riscv_vfmacc_vf_f32m4(c, p[2*tile+j], v, width);
            d = __riscv_vfmacc_vf_f32m4(d, p[3*tile+j], v, width);
            if constexpr (group == 6) {
                e = __riscv_vfmacc_vf_f32m4(e, p[4*tile+j], v, width);
                f = __riscv_vfmacc_vf_f32m4(f, p[5*tile+j], v, width);
            }
        }
        __riscv_vse32(out, a, width);
        __riscv_vse32(out + width, b, width);
        __riscv_vse32(out + 2*width, c, width);
        __riscv_vse32(out + 3*width, d, width);
        if constexpr (group == 6) {
            __riscv_vse32(out + 4*width, e, width);
            __riscv_vse32(out + 5*width, f, width);
        }
    }
}

struct VisualAttention final : ggml::spacemit::tensor_traits_base {
    bool work_size(int, const ggml_tensor *, size_t & bytes) const override { bytes = 0; return true; }
    int repack(Tensor, const void *, size_t) const override { return -1; }
    bool compute_forward(ggml::spacemit::context & ctx, Tensor op) const override {
        using namespace spacemit_kernels::rvv::detail;
        GGML_ASSERT(__riscv_vlenb() == 128 && ctx.shared.data && ctx.shared.size >= sizeof(Scratch));
        auto & s = *static_cast<Scratch *>(ctx.shared.data);
        auto q = op->src[1], k = op->src[3], v = op->src[4];
        const int n = q->ne[1], heads = q->ne[2];
        float scale;
        std::memcpy(&scale, op->op_params, sizeof(scale));
        for (int h = ctx.ith; h < heads; h += ctx.nth) {
            auto row = [h](Tensor t, int i) { return static_cast<uint8_t *>(t->data) + t->nb[1]*i + t->nb[2]*h; };
            for (int i = 0; i < n; ++i) {
                auto key = __riscv_vle16_v_f16m2(reinterpret_cast<const Half *>(row(k, i)), width);
                __riscv_vsse16(&s.keys[i/tile][0][i%tile], tile*sizeof(Half), key, width);
                __riscv_vse16(s.values[i], __riscv_vle16_v_f16m2(reinterpret_cast<const Half *>(row(v, i)), width), width);
            }
            for (int r = 0; r < n; r += tile) {
                const int rows = std::min(tile, n-r);
                float peak[tile], sum[tile] = {};
                std::fill_n(peak, rows, -INFINITY);
                rvv_zero_f32(s.output, rows*width);
                // Match the SDK's rounding of scaled Q before expanding it for reuse.
                for (int j = 0; j < rows; ++j) {
                    auto x = __riscv_vle32_v_f32m4(reinterpret_cast<const float *>(row(q, r+j)), width);
                    auto half = __riscv_vfncvt_f_f_w_f16m2(__riscv_vfmul(x, scale, width), width);
                    __riscv_vse32(s.queries[j], __riscv_vfwcvt_f_f_v_f32m4(half, width), width);
                }
                for (int first = 0; first < n; first += tile) {
                    const int len = std::min(tile, n-first);
                    dot(s, first/tile, rows, len);
                    softmax(s, rows, len, peak, sum);
                    // Take sixes in pairs so the remaining rows divide by four.
                    const int bulk = rows / 12 * 12;
                    accumulate<6>(s, first, 0, bulk, len);
                    accumulate<4>(s, first, bulk, rows, len);
                }
                fa_store_tile(static_cast<float *>(op->data) + (r*heads+h)*width, heads*width*sizeof(float),
                              s.output, width, rows, peak, sum, nullptr);
            }
        }
        return true;
    }
};
} // namespace

void visual_attention(ggml_context * c, ggml_tensor * op, ggml_tensor * bias) {
    auto q = op->src[0], k = op->src[1], v = op->src[2];
    if (op->src[3] || q->type != GGML_TYPE_F32 || q->ne[0] != width || q->ne[3] != 1 ||
        q->ne[1] < tile || q->ne[1] > limit || q->ne[1] % 8 || !ggml_are_same_shape(q, k) ||
        !ggml_are_same_shape(q, v) || !bias || !bias->buffer || bias->type != GGML_TYPE_F32 ||
        ggml_nelements(bias) != width*q->ne[2] || !ggml_is_contiguous(bias) ||
        std::strcmp(ggml_backend_buffer_name(bias->buffer), "SPACEMIT")) return;
    // As for GDN, bind the dispatch view before scheduling. The SDK resets
    // traits on allocation; the bias itself is untouched and not read here.
    static VisualAttention traits;
    auto matrix = ggml_reshape_2d(c, bias, width, q->ne[2]);
    GGML_ASSERT(ggml_backend_view_init(matrix) == GGML_STATUS_SUCCESS);
    matrix->extra = &traits;
    op->op = GGML_OP_MUL_MAT;
    op->src[0] = matrix;
    op->src[1] = q;
    op->src[2] = nullptr; // Reserved for post-matmul scaling.
    op->src[3] = k;
    op->src[4] = v;
}
