// Compare the same RVV checksum directly and through two local DMA buffers.
#include <spert.hpp>
#include <riscv_vector.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <memory>

int main() {
    constexpr unsigned workers = 8, block = 16384;
    unsigned words = 1 << 20;
    spert::Stream stream(workers);
    if (!stream.valid() || stream.core_count() != workers) return 1;
    std::unique_ptr<void, decltype(&spert::Free)> mem(spert::Alloc(workers * words * 4, spert::kMemMMZ), spert::Free);
    while (!mem && words > 2 * block) {
        words /= 2;
        mem.reset(spert::Alloc(workers * words * 4, spert::kMemMMZ));
    }
    std::printf("MMZ bytes=%u\n", workers * words * 4);
    if (!mem) { std::perror("MMZ unavailable"); return 2; }
    auto data = static_cast<uint32_t *>(mem.get());
    std::array<uint32_t, workers> expected{};
    for (unsigned i = 0; i < workers * words; ++i) {
        data[i] = (i * 1664525u + 1013904223u) >> 9;
        expected[i / words] += data[i];
    }
    for (int run = 0; run <= 3; ++run) for (int mode = 0; mode < 3; ++mode) {
        std::array<int, workers> status{};
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        auto job = stream.launch(spert::Grid{workers}, [&](spert::Context * ctx) {
            const auto id = ctx->program_id();
            auto src = data + id * words;
            auto buf = ctx->alloc_shared(2 * block * 4);
            if (!buf) return;
            auto dst = static_cast<uint32_t *>(buf.data);
            auto check = [&] {
                auto sum = __riscv_vmv_v_x_u32m8(0, 256);
                spert::CopyFuture pending;
                if (mode == 2) pending = ctx->copy_async(dst, src, block * 4);
                for (unsigned i = 0; i < words; i += block) {
                    auto current = dst + (i / block % 2) * block;
                    if (mode == 1) pending = ctx->copy_async(current, src + i, block * 4);
                    if (mode && pending.sync() != spert::Status::Ok) return -1;
                    if (mode == 2 && i + block < words)
                        pending = ctx->copy_async(dst + (1 - i / block % 2) * block, src + i + block, block * 4);
                    auto p = mode ? current : src + i;
                    for (unsigned j = 0; j < block; j += 256)
                        sum = __riscv_vadd(sum, __riscv_vle32_v_u32m8(p + j, 256), 256);
                }
                auto zero = __riscv_vmv_v_x_u32m1(0, 1);
                return __riscv_vmv_x(__riscv_vredsum(sum, zero, 256)) == expected[id] ? 1 : -2;
            };
            status[id] = check();
            ctx->free_shared(buf);
        });
        if (!job.valid() || job.sync() != spert::Status::Ok) return 1;
        double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        for (auto result : status) if (result != 1) {
            std::printf("mode=%d failure=%d\n", mode, result);
            return 3;
        }
        std::printf("run=%d mode=%d GB/s=%.3f\n", run, mode, workers * words * 4 / seconds / 1e9);
    }
}
