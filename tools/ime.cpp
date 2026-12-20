// Register-resident IME2 throughput, not matrix streaming or model throughput.
#include <spert.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <stdexcept>

namespace {
constexpr unsigned cores = 8, accumulators = 8, unroll = 16, iterations = 65536;
struct alignas(128) Result { int32_t lane[accumulators * 64]; };
using Kernel = void (*)(Result &);

// All 64 entries of each 8x8 accumulator must match. A repeats 1,2,3,4
// (INT4) or 2 (INT8), B is all ones. 0x5 selects lanes 0 and 2 of four.
#define DOTS(op, suffix) \
    op " v16,v2,v8," suffix "\n\t" op " v18,v2,v8," suffix "\n\t" \
    op " v20,v2,v8," suffix "\n\t" op " v22,v2,v8," suffix "\n\t" \
    op " v24,v2,v8," suffix "\n\t" op " v26,v2,v8," suffix "\n\t" \
    op " v28,v2,v8," suffix "\n\t" op " v30,v2,v8," suffix "\n\t"
#define KERNEL(name, lhs, rhs, ops) \
void name(Result & out) { \
    unsigned count = iterations; \
    asm volatile( \
        "vsetvli t0,zero,e32,m8,ta,ma\n\t" \
        "vmv.v.i v16,0\n\tvmv.v.i v24,0\n\t" \
        "vsetvli t0,zero,e32,m1,ta,ma\n\t" \
        "vmv.v.x v0,%[mask]\n\tvmv.v.x v2,%[a]\n\tvmv.v.x v3,%[a]\n\tvmv.v.x v8,%[b]\n\t" \
        "1: .rept %c[unroll]\n\t" ops ".endr\n\t" \
        "addi %[count],%[count],-1\n\tbnez %[count],1b\n\t" \
        "vs8r.v v16,(%[lo])\n\tvs8r.v v24,(%[hi])" \
        : [count] "+&r"(count) \
        : [unroll] "i"(unroll), [mask] "r"(0x55555555), [a] "r"(lhs), [b] "r"(rhs), \
          [lo] "r"(out.lane), [hi] "r"(out.lane + 256) \
        : "t0", "memory", "v0", "v2", "v3", "v8", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", \
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"); \
}
KERNEL(i8, 0x02020202, 0x01010101, DOTS("smt.vmadot", "i8"))
KERNEL(i4, 0x43214321, 0x11111111, DOTS("smt.vmadot", "i4"))
KERNEL(sparse, 0x43214321, 0x11111111, DOTS("smt.vmadot.sp", "v0,0,i4"))
#undef KERNEL
#undef DOTS

void measure(spert::Stream & stream, const char * name, Kernel kernel, int k, int dot, int density_factor) {
    std::array<Result, cores> results;
    std::array<double, 9> times;
    using Clock = std::chrono::steady_clock;
    constexpr int repeats = iterations * unroll;
    for (int run = -1; run < int(times.size()); ++run) {
        auto start = Clock::now();
        auto job = stream.launch(spert::Grid{cores}, [&](spert::Context * ctx) {
            kernel(results[ctx->program_id()]);
        });
        if (!job.valid() || job.sync() != spert::Status::Ok) throw std::runtime_error("SPERT launch failed");
        auto seconds = std::chrono::duration<double>(Clock::now() - start).count();
        for (unsigned i = 0; i < cores; ++i) {
            for (int value : results[i].lane) {
                if (value != repeats * dot) {
                    fprintf(stderr, "%s worker=%u expected=%d actual=%d\n", name, i, repeats * dot, value);
                    throw std::runtime_error("IME2 accumulator mismatch");
                }
            }
        }
        if (run >= 0) times[run] = seconds;
    }
    std::sort(times.begin(), times.end());
    double ops = double(cores) * repeats * accumulators * 8 * 8 * k * 2;
    double median = ops / times[times.size()/2] / 1e12;
    printf("%s workers=%u median_TOPS=%.3f best_TOPS=%.3f nonzero_median_TOPS=%.3f\n",
           name, cores, median, ops / times.front() / 1e12, median / density_factor);
}
} // namespace

int main() try {
    auto info = spert::backend_info();
    if (info.core_arch_id != 0xa064 || info.vlen != 128 || info.num_cores < cores)
        throw std::runtime_error("need eight K3 A100 cores with VLEN=1024");
    spert::Stream stream(cores);
    if (!stream.valid() || stream.core_count() != cores) throw std::runtime_error("cannot reserve eight A100 workers");
    measure(stream, "dense_i8", i8, 16, 32, 1);
    measure(stream, "dense_i4", i4, 32, 80, 1);
    measure(stream, "sparse_i4_2of4", sparse, 64, 64, 2);
    return 0;
} catch (const std::exception & e) {
    fprintf(stderr, "ime: %s\n", e.what());
    return 1;
}
