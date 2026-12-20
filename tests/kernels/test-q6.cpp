// Check the actual A100 dispatch, including unwritten lanes. Replay alone
// cannot detect a kernel that consistently leaves the destination untouched.
#include "compact.h"
#include "gemv.h"
#include "guard.h"
#include <llama.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
constexpr int batches[] = {1, 2, 4, 5, 8, 9, 17, 57, 64, 121, 128};
constexpr int rows = batches[std::size(batches) - 1];

// Two nonzeros per K32, one per half. Rotating the active lanes tests
// every coefficient. The peak fixes the activation scale exactly; keep
// one row zero to exercise both scalar and batched zero-scale paths.
void inputs(float * x, int width) {
    std::fill_n(x, rows * width, 0.f);
    for (int r = 0; r < rows; ++r) {
        if (r == 3) continue;
        for (int k = 0; k < width; k += 32) {
            auto p = x + r * width + k;
            const float scale = std::ldexp(1.f, (r + k / 32) % 7 - 5);
            p[r % 16] = 127 * scale;
            p[16 + (r * 7) % 16] = -(1 + (r * 13 + k / 32) % 127) * scale;
        }
    }
}

void weights(uint8_t * dst, const float * x, float * ref, int width, int n) {
    const auto unpack = ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float;
    uint32_t seed = 253;
    for (int i = 0; i < n; i += 32) {
        for (int k = 0; k < width; k += 256) {
            alignas(64) uint8_t tile[32][210];
            for (int j = 0; j < 32; ++j) {
                auto q = tile[j];
                for (int b = 0; b < 208; ++b) {
                    seed = seed * 1664525 + 1013904223;
                    q[b] = seed >> 24;
                }
                // Power-of-two factors make each K32 dot exact in FP32.
                // Only the running sum rounds, in the order used by IME2.
                const auto d = static_cast<_Float16>(std::ldexp(j % 2 ? -1.f : 1.f, int(seed % 12) - 13));
                std::memcpy(q + 208, &d, sizeof(d));
                float w[256];
                unpack(q, w, 256);
                for (int r = 0; r < rows; ++r) {
                    float & sum = ref[r * n + i + j];
                    for (int b = 0; b < 256; b += 32) {
                        auto a = x + r * width + k + b;
                        const int lo = r % 16, hi = 16 + (r * 7) % 16;
                        sum += a[lo] * w[b + lo] + a[hi] * w[b + hi];
                    }
                }
            }
            compact_tile<false, false>(dst, tile[0], sizeof(tile[0]));
            dst += direct_bytes;
        }
    }
}

void check(ggml_backend_t device, int width, int n) {
    constexpr size_t nodes = 8;
    constexpr size_t count = std::size(batches);
    const size_t bytes = (3 + 2 * count) * ggml_tensor_overhead() + count * ggml_graph_overhead_custom(nodes, false);
    ggml_context_ptr arena(ggml_init({bytes, nullptr, true}));
    if (!arena) throw std::runtime_error("cannot allocate graph metadata");
    auto c = arena.get();
    auto storage = ggml_new_tensor_1d(c, GGML_TYPE_I8, ggml_row_size(GGML_TYPE_Q6_K, width) * n);
    auto w = ggml_new_tensor_2d(c, GGML_TYPE_Q6_K, width, n);
    w->view_src = storage;
    auto x = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, rows);
    std::array<ggml_cgraph *, count> graphs;
    std::array<ggml_tensor *, count> outputs;
    for (size_t i = 0; i < count; ++i) {
        auto input = ggml_view_2d(c, x, width, batches[i], x->nb[1], 0);
        outputs[i] = ggml_mul_mat(c, w, input);
        graphs[i] = ggml_new_graph_custom(c, nodes, false);
        ggml_build_forward_expand(graphs[i], outputs[i]);
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, device));
    if (!buf) throw std::runtime_error("cannot allocate test tensors");
    BufferGuard guard(device);
    guard.check("Q6_K test", buf.get());
    attach_gemv(w, false);
    auto data = static_cast<float *>(x->data);
    inputs(data, width);
    std::vector<float> ref(rows * n);
    weights(static_cast<uint8_t *>(w->data), data, ref.data(), width, n);
    for (size_t i = 0; i < count; ++i) {
        auto out = static_cast<float *>(outputs[i]->data);
        std::fill_n(out, batches[i] * n, std::numeric_limits<float>::quiet_NaN());
        if (ggml_backend_graph_compute(device, graphs[i]) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Q6_K graph failed");
        for (int j = 0; j < batches[i] * n; ++j) {
            if (out[j] == ref[j]) continue;
            fprintf(stderr, "K=%d N=%d M=%d row=%d col=%d expected=%a actual=%a\n",
                    width, n, batches[i], j / n, j % n, ref[j], out[j]);
            throw std::runtime_error("direct Q6_K mismatch");
        }
    }
    printf("direct Q6_K K=%d N=%d batches=%zu exact\n", width, n, count);
}
} // namespace

int main() try {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
    }, nullptr);
    llama_backend_init();
    {
        ggml_backend_ptr device(ggml_backend_init_by_name("SPACEMIT0", nullptr));
        if (!device) throw std::runtime_error("need SPACEMIT0");
        check(device.get(), 8192, 256);  // split K, up to eight groups
        check(device.get(), 2304, 1056); // uneven N32 splits
        check(device.get(), 512, 4128);  // single group
    }
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    fprintf(stderr, "test-q6: %s\n", e.what());
    return 1;
}
