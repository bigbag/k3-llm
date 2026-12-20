#include <ggml-backend.h>
#include <spacemit-context.h>
#include <riscv_vector.h>
#include <algorithm>
#include <cstring>

namespace {
using Half = _Float16;
using Tensor = ggml_tensor *;
constexpr int side = 14, depth = side*side*3, block = 64, pitch = 640, batch = 144;
struct PatchTile {
    float weights[block][pitch];
    Half pixels[batch][pitch];
};
static_assert(sizeof(PatchTile) <= 384 * 1024);

// The SDK multiplies rounded FP16 pixels by unrounded FP32 filters.
// Preserve its 128 partial sums and reduction order on the A100.
inline float reduce(vfloat32m4_t x) {
    auto zero = __riscv_vfmv_v_f_f32m1(0, 1);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum(x, zero, 128));
}

struct PatchProjection final : ggml::spacemit::tensor_traits_base {
    bool work_size(int, const ggml_tensor *, size_t & bytes) const override { bytes = 0; return true; }
    int repack(Tensor, const void *, size_t) const override { return -1; }
    bool compute_forward(ggml::spacemit::context & ctx, Tensor op) const override {
        GGML_ASSERT(__riscv_vlenb() == 128 && ctx.shared.data && ctx.shared.size >= sizeof(PatchTile));
        auto & s = *static_cast<PatchTile *>(ctx.shared.data);
        auto weights = static_cast<const float *>(op->src[0]->data);
        auto image = static_cast<const float *>(op->src[1]->data);
        const int width = op->src[1]->ne[0], height = op->src[1]->ne[1];
        const int channels = op->ne[0], n = op->ne[1];
        const int first = n * ctx.ith / ctx.nth, end = n * (ctx.ith+1) / ctx.nth;
        for (int r = first; r < end; r += batch) {
            const int rows = std::min(batch, end-r);
            for (int i = 0; i < rows; ++i) {
                int y = (r+i) / (width/side), x = (r+i) % (width/side);
                for (int c = 0; c < 3; ++c) {
                    const float * p = image + (c*height+y*side)*width+x*side;
                    for (int j = 0; j < side; ++j) {
                        auto v = __riscv_vle32_v_f32m1(p + j*width, side);
                        __riscv_vse16(s.pixels[i] + (c*side+j)*side, __riscv_vfncvt_f_f_w_f16mf2(v, side), side);
                    }
                }
            }
            for (int start = 0; start < channels; start += block) {
                const int count = std::min(block, channels-start);
                for (int i = 0; i < count; ++i)
                    std::memcpy(s.weights[i], weights + (start+i)*depth, depth*sizeof(float));
                for (int i = 0; i < rows; ++i) {
                    float * out = static_cast<float *>(op->data) + (r+i)*channels + start;
                    for (int j = 0; j < count; j += 4) {
                        auto a = __riscv_vfmv_v_f_f32m4(0, 128);
                        auto b = a, c = a, d = a;
                        for (int k = 0; k < depth;) {
                            size_t vl = __riscv_vsetvl_e32m4(depth-k);
                            auto x = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(s.pixels[i]+k, vl), vl);
                            a = __riscv_vfmacc_vv_f32m4_tu(a, x, __riscv_vle32_v_f32m4(s.weights[j]+k, vl), vl);
                            b = __riscv_vfmacc_vv_f32m4_tu(b, x, __riscv_vle32_v_f32m4(s.weights[j+1]+k, vl), vl);
                            c = __riscv_vfmacc_vv_f32m4_tu(c, x, __riscv_vle32_v_f32m4(s.weights[j+2]+k, vl), vl);
                            d = __riscv_vfmacc_vv_f32m4_tu(d, x, __riscv_vle32_v_f32m4(s.weights[j+3]+k, vl), vl);
                            k += vl;
                        }
                        out[j] = reduce(a);
                        out[j+1] = reduce(b);
                        out[j+2] = reduce(c);
                        out[j+3] = reduce(d);
                    }
                }
            }
        }
        return true;
    }
};
} // namespace

// Replace non-overlapping RGB im2col, projection and output transpose.
// Small grids cannot amortize staging each filter panel on each worker.
ggml_tensor * patch_projection(ggml_context * c, ggml_tensor * w, ggml_tensor * image, int stride) {
    const int64_t patches = (image->ne[0] / side) * (image->ne[1] / side);
    if (w->type != GGML_TYPE_F32 || w->ne[0] != side || w->ne[1] != side || w->ne[2] != 3 || w->ne[3] % 4 ||
        stride != side || patches < 64 || image->type != GGML_TYPE_F32 || image->ne[2] != 3 ||
        image->ne[3] != 1 || image->ne[0] % side || image->ne[1] % side || !ggml_is_contiguous(w) ||
        !w->buffer || std::strcmp(ggml_backend_buffer_name(w->buffer), "SPACEMIT")) return nullptr;
    static PatchProjection traits;
    auto matrix = ggml_reshape_2d(c, w, depth, w->ne[3]);
    GGML_ASSERT(ggml_backend_view_init(matrix) == GGML_STATUS_SUCCESS);
    matrix->extra = &traits;
    auto out = ggml_new_tensor_3d(c, GGML_TYPE_F32, w->ne[3], patches, 1);
    out->op = GGML_OP_MUL_MAT;
    out->src[0] = matrix;
    out->src[1] = image;
    return out;
}
