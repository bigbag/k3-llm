// Scalar oracle for the standalone Q41 correction, independent of the
// SDK's base projection. Replay alone cannot catch stale shared sums.
#include "gemv.h"
#include "guard.h"
#include <llama.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {
constexpr int blocks = 192, width = blocks * 32, stride = width + 32;
constexpr int columns[] = {96, 288, 160}; // uneven N32 splits

float activation(int r, int k) {
    // All 32 terms sum exactly in any reduction order. Include a zero row.
    return r == 3 ? 0.f : ((r * 41 + k * 13 + k / 32 * 7) % 131 - 65) / 64.f;
}

_Float16 offset(int p, int j, int b) {
    return static_cast<_Float16>(((j * 37 + b * 53 + p * 17) % 197 - 98) / 97.f);
}

float base(int p, int r, int j) { return (p * 19 + r * 3 - j) / 13.f; }

void check(ggml_backend_t device, int rows) {
    constexpr int nodes = 32;
    ggml_context_ptr weights(ggml_init({3 * ggml_tensor_overhead(), nullptr, true}));
    ggml_context_ptr arena(ggml_init({nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false), nullptr, true}));
    if (!weights || !arena) throw std::runtime_error("cannot allocate graph metadata");
    ggml_tensor * delta[3], * product[3], * result[3];
    for (int p = 0; p < 3; ++p) delta[p] = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F16, blocks * columns[p]);
    ggml_backend_buffer_ptr params(ggml_backend_alloc_ctx_tensors(weights.get(), device));
    if (!params) throw std::runtime_error("cannot allocate offsets");
    auto c = arena.get();
    auto graph = ggml_new_graph_custom(c, nodes, false);
    auto storage = ggml_new_tensor_2d(c, GGML_TYPE_F32, stride, rows + 1);
    auto x = ggml_view_2d(c, storage, width, rows, storage->nb[1], 0);
    ggml_tensor * sums = nullptr;
    for (int p = 0; p < 3; ++p) {
        if (p == 2) x = ggml_view_2d(c, storage, width, rows, storage->nb[1], storage->nb[1]);
        product[p] = ggml_new_tensor_2d(c, GGML_TYPE_F32, columns[p], rows);
        result[p] = correct_q41(c, delta[p], x, product[p], sums);
        ggml_build_forward_expand(graph, result[p]);
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, device));
    if (!buf) throw std::runtime_error("cannot allocate test tensors");
    BufferGuard guard(device);
    guard.check("Q41 offsets", params.get());
    guard.check("Q41 graph", buf.get());
    const float poison = std::numeric_limits<float>::quiet_NaN();
    auto data = static_cast<float *>(storage->data);
    for (int r = 0; r <= rows; ++r)
        for (int k = 0; k < stride; ++k) data[r * stride + k] = k < width ? activation(r, k) : poison;
    for (int p = 0; p < 3; ++p) {
        const int n = columns[p];
        auto d = static_cast<_Float16 *>(delta[p]->data);
        for (int j = 0; j < n; ++j)
            for (int b = 0; b < blocks; ++b) d[(j / 32 * blocks + b) * 32 + j % 32] = offset(p, j, b);
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < n; ++j) static_cast<float *>(product[p]->data)[r*n+j] = base(p, r, j);
        std::fill_n(static_cast<float *>(result[p]->data), rows * n, poison);
    }
    if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("Q41 graph failed");
    for (int r = 0; r < rows; ++r) {
        for (int p = 0; p < 3; ++p) {
            std::array<float, blocks> ref{};
            for (int k = 0; k < width; ++k) ref[k / 32] += activation(r + (p == 2), k);
            for (int j = 0; j < columns[p]; ++j) {
                float expected = base(p, r, j);
                for (int b = 0; b < blocks; ++b) expected = std::fma(ref[b], float(offset(p, j, b)), expected);
                float actual = static_cast<float *>(result[p]->data)[r * columns[p] + j];
                if (expected == actual) continue;
                fprintf(stderr, "M=%d projection=%d row=%d col=%d expected=%a actual=%a\n", rows, p, r, j, expected, actual);
                throw std::runtime_error("Q41 correction mismatch");
            }
        }
    }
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
        for (int rows : {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 31, 63, 127, 128}) check(device.get(), rows);
    }
    llama_backend_free();
    puts("Q41 correction: shared and shifted inputs, 16 batches exact");
    return 0;
} catch (const std::exception & e) {
    fprintf(stderr, "test-q41: %s\n", e.what());
    return 1;
}
