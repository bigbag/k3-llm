#pragma once
#include "activation.h"
#include "cache.h"
#ifdef K3_SCREENED
#include "screen.h"
#endif
#include <ggml-cpp.h>
#include <spacemit-context.h>
#include <algorithm>
#include <cstdio>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
// SDK 0.2.7 exposes its session workspace only to kernel traits. Dispatch a
// separate, synchronous probe through the same hook as GEMV. Request no
// scratch: allocating more here would change the very pages being tested.
class BufferGuard final : public ggml::spacemit::tensor_traits_base {
    ggml_backend_t device;
    ggml_context_ptr ctx;
    ggml_cgraph * graph;
    ggml_backend_buffer_ptr storage;
    uint8_t * target = nullptr;
    size_t bytes = 0, checked_workspace = 0;
    mutable size_t workspace_size = 0;
    struct Region { size_t offset, size; };
    std::vector<Region> regions;
    enum class Result { Pending, Clean, Mismatch };
    mutable Result results[8];
    struct Mismatch {
        const volatile uint8_t * address;
        size_t offset, readers;
        uint8_t actual, inverse;
    };
    mutable Mismatch mismatches[8];

    bool work_size(int, const ggml_tensor *, size_t & size) const override {
        size = 0;
        return true;
    }
    int repack(ggml_tensor *, const void *, size_t) const override { return -1; }

    bool compute_forward(ggml::spacemit::context & worker, ggml_tensor *) const override {
        const size_t id = worker.ith;
        if (worker.nth != 8 || __riscv_vlenb() != 128) return true; // Pending fails admission.
#ifdef K3_SCREENED
        if (worker.workspace != screened.workspace || worker.workspace_size != screened.workspace_bytes) return true;
#endif
        if (id == 0) workspace_size = worker.workspace_size;
        if (!target && worker.workspace_size == checked_workspace) {
            results[id] = Result::Clean;
            return true;
        }
        auto data = target ? target : static_cast<uint8_t *>(worker.workspace);
        const size_t size = target ? bytes : worker.workspace_size;
        // Whole vectors per worker, with a bounded last load even for an
        // unaligned realloc. Keep the coupling line at its physical phase.
        constexpr size_t block = 512, line = sizeof(coupling_line.inverse);
        const Region full{0, size};
        std::span<const Region> ranges = regions;
        if (ranges.empty()) ranges = {&full, 1};
        auto indices = __riscv_vadd(__riscv_vid_v_u8m4(block), static_cast<uint8_t>(uintptr_t(data) % line), block);
        auto inverse = __riscv_vrgather(__riscv_vle8_v_u8m4(reinterpret_cast<const uint8_t *>(coupling_line.inverse), line),
                                       __riscv_vand(indices, line - 1, block), block);
        // Small graphs can fit entirely in the two 1 MiB A100 L2s. Start
        // each reader group cold there; larger probes stream through both.
        const bool cold = size <= (2u << 20);
        bool failed = false;
        // Write once, then make two full passes at each decoder fan-out.
        // Match GEMV's spread across clusters. Even idle or failed workers
        // must reach the barrier before the next group changes ownership.
        constexpr size_t readers[] = {8, 8, 8, 4, 4, 6, 6};
        for (size_t pass = 0; pass < std::size(readers); ++pass) {
            const size_t count = readers[pass], lane = id * count / 8;
            const bool first_read = pass == 1 || (pass && count != readers[pass - 1]);
            if (first_read) worker.sync();
            if (failed || id != (lane * 8 + count - 1) / count) continue;
            asm volatile("" ::: "memory");
            for (const auto & r : ranges) {
                const size_t blocks = (r.size + block - 1) / block;
                const size_t begin = r.offset + blocks * lane / count * block;
                const size_t end = r.offset + std::min(r.size, blocks * (lane + 1) / count * block);
                if (begin == end) continue;
                if (!pass) {
                    // K3 can issue a full store before applying VL. Bound
                    // the tail relative to this stripe, not the allocation.
                    size_t i = begin;
                    for (; i + block <= end; i += block)
                        __riscv_vse8(data + i, __riscv_vnot(inverse, block), block);
                    const auto * pattern = reinterpret_cast<const uint8_t *>(coupling_line.inverse);
                    for (; i < end; ++i)
                        static_cast<volatile uint8_t *>(data)[i] = ~pattern[uintptr_t(data + i) % line];
                    continue;
                }
                if (cold && first_read) k3_cache::flush(data + begin, end - begin);
                for (size_t i = begin; i < end; i += block) {
                    size_t vl = std::min(block, end - i);
                    auto x = __riscv_vle8_v_u8m4(data + i, vl);
                    auto first = __riscv_vfirst(__riscv_vmsne(__riscv_vnot(x, vl), inverse, vl), vl);
                    if (first >= 0) {
                        // Preserve the failing lane: even an immediate reload may be clean.
                        mismatches[id] = {data + i + first, i + size_t(first), count,
                                          __riscv_vmv_x(__riscv_vslidedown(x, first, vl)),
                                          __riscv_vmv_x(__riscv_vslidedown(inverse, first, vl))};
                        failed = true;
                        break;
                    }
                }
                if (failed) break;
            }
        }
        results[id] = failed ? Result::Mismatch : Result::Clean;
        return true;
    }

public:
#ifdef K3_SCREENED
    ScreenedMemory screened;
#endif
    explicit BufferGuard(ggml_backend_t backend) : device(backend) {
        k3_cache::require_flush();
        constexpr int nodes = 4;
        ctx.reset(ggml_init({3 * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false), nullptr, true}));
        if (!ctx) throw std::runtime_error("cannot allocate probe metadata");
        graph = ggml_new_graph_custom(ctx.get(), nodes, false);
        // MUL_MAT is the SDK's per-weight dispatch point, not a model op.
        auto w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 2, 2);
        auto x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 2);
        ggml_build_forward_expand(graph, ggml_mul_mat(ctx.get(), w, x));
        storage.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
        if (!storage) throw std::runtime_error("cannot allocate probe buffers");
        w->extra = this;
    }

    void check(const char * name, ggml_backend_buffer_t buffer = nullptr) {
        regions.clear();
        bytes = buffer ? ggml_backend_buffer_get_size(buffer) : 0;
        probe(name, buffer);
    }

    // Only K and V are FP16. All other state is live from startup.
    void check_state(ggml_backend_buffer_t buffer, ggml_context * state, int first, int end, int bounded_rows) {
        regions.clear();
        auto base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(buffer));
        for (auto t = ggml_get_first_tensor(state); t; t = ggml_get_next_tensor(state, t)) {
            if (t->view_src) continue;
            size_t offset = static_cast<uint8_t *>(t->data) - base;
            if (t->type != GGML_TYPE_F16) {
                if (!first) regions.push_back({offset, ggml_nbytes(t)});
                continue;
            }
            // Never probe live sliding-window or NextN rows a second time.
            const int limit = t->ne[1] == bounded_rows ? std::min(end, bounded_rows) : end;
            if (first >= limit) continue;
            GGML_ASSERT(first >= 0 && limit <= t->ne[1]);
            for (int h = 0; h < t->ne[2]; ++h)
                regions.push_back({offset + h * t->nb[2] + first * t->nb[1], (limit - first) * t->nb[1]});
        }
        if (regions.empty()) throw std::runtime_error("empty state probe; refusing inference");
        const size_t size = ggml_backend_buffer_get_size(buffer);
        bytes = 0;
        for (const auto & r : regions) {
            // All stripes use the same phase of the coupling line.
            if (r.offset % sizeof(coupling_line.inverse) || r.offset > size || r.size > size - r.offset)
                throw std::runtime_error("invalid state probe range; refusing inference");
            bytes += r.size;
        }
        probe("state", buffer);
    }

private:
    void probe(const char * name, ggml_backend_buffer_t buffer) {
        target = buffer ? static_cast<uint8_t *>(ggml_backend_buffer_get_base(buffer)) : nullptr;
#ifdef K3_SCREENED
        if (buffer) {
            const size_t offset = uintptr_t(target) - screened.base;
            if (offset > screened.size || ggml_backend_buffer_get_size(buffer) > screened.size - offset)
                throw std::runtime_error(std::string(name) + " outside screened pool; refusing inference");
        }
#endif
        std::fill_n(results, 8, Result::Pending);
        if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("A100 probe dispatch failed; refusing inference");
        for (int i = 0; i < 8; ++i) {
            if (results[i] == Result::Clean) continue;
            std::string error = std::string("A100 memory check failed: ") + name;
            if (results[i] == Result::Pending) throw std::runtime_error(error + " incomplete probe; refusing inference");
            const auto & m = mismatches[i];
            const size_t phase = uintptr_t(m.address) % 512;
            const auto inverse = reinterpret_cast<const uint8_t *>(coupling_line.inverse)[phase % sizeof(coupling_line.inverse)];
            const uint8_t expected = ~inverse;
            char detail[160];
            std::snprintf(detail, sizeof(detail),
                          " mismatch at byte %zu readers=%zu phase512=%zu byte_xor=%#x reference_xor=%#x reread_xor=%#x",
                          m.offset, m.readers, phase, unsigned(m.actual ^ expected), unsigned(m.inverse ^ inverse),
                          unsigned(*m.address ^ expected));
            throw std::runtime_error(error + detail + "; refusing inference");
        }
        if (!buffer) checked_workspace = workspace_size;
    }
};
} // namespace
