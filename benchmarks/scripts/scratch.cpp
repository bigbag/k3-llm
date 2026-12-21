// Measure aggregate local RVV copy traffic and grid synchronization separately.
#include <spert.hpp>
#include <riscv_vector.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>

int main() {
    constexpr unsigned workers = 8, bytes = 128 * 1024, copies = 256, barriers = 512;
    spert::Stream stream(workers);
    if (!stream.valid() || stream.core_count() != workers) return 1;
    using Clock = std::chrono::steady_clock;
    std::array<double, workers> copy{}, sync{};
    std::array<int, workers> valid{};
    for (int run = 0; run <= 3; ++run) {
        auto job = stream.launch(spert::Grid{workers}, [&](spert::Context * ctx) {
            auto id = ctx->program_id();
            auto buf = ctx->shared_buffer();
            auto src = static_cast<unsigned char *>(buf.data);
            valid[id] = buf && buf.size >= bytes * 2;
            if (valid[id]) {
                for (unsigned j = 0; j < bytes; ++j) src[j] = (j + id + run) % 251;
                std::fill_n(src + bytes, bytes, 0);
            }
            ctx->sync();
            auto start = Clock::now();
            if (valid[id]) {
                for (unsigned i = 0; i < copies; ++i) {
                    auto from = src + (i % 2) * bytes;
                    auto to = src + (1 - i % 2) * bytes;
                    for (unsigned j = 0; j < bytes; j += 1024) {
                        auto x = __riscv_vle8_v_u8m8(from + j, 1024);
                        __riscv_vse8(to + j, x, 1024);
                    }
                    asm volatile("" ::: "memory");
                }
            }
            copy[id] = std::chrono::duration<double>(Clock::now() - start).count();
            ctx->sync();
            start = Clock::now();
            for (unsigned i = 0; i < barriers; ++i) ctx->sync();
            sync[id] = std::chrono::duration<double>(Clock::now() - start).count();
            if (valid[id]) for (unsigned j = 0; j < bytes; ++j) {
                unsigned char expected = (j + id + run) % 251;
                if (src[j] != expected || src[bytes + j] != expected) valid[id] = 0;
            }
        });
        if (!job.valid() || job.sync() != spert::Status::Ok || std::ranges::min(valid) != 1)
            throw std::runtime_error("scratch copy failed");
        printf("run=%d local_read_write_GB_s=%.2f barrier_us=%.3f\n", run,
               2.0 * workers * copies * bytes / std::ranges::max(copy) / 1e9,
               std::ranges::max(sync) * 1e6 / barriers);
    }
}
