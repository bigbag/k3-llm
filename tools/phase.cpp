// Scalar X100 control. Compile for rv64gc without the SDK or vector ISA.
#include "activation.h"
#include "physical.h"
#include <omp.h>
#include <sched.h>

namespace {
// Hold addresses fixed. Vary only which 256-byte halves contain the
// coupling line; the other halves contain its bitwise complement.
inline Word polarity(size_t i, unsigned mask) {
    return mask & (1u << ((i / 32) % 2)) ? ~Word(0) : 0;
}

inline Word expected(size_t i, unsigned mask) {
    return coupling_line.inverse[i % 8] ^ polarity(i, mask);
}

// Keep error accounting out of the hot loop: slower readers can hide the fault.
struct Counts {
    ReadErrors errors;
    size_t immediate = 0;
    Word positions = 0;

    [[gnu::cold, gnu::noinline]] void record(const volatile Word * data, size_t i, Word want, Word actual) {
        immediate += data[i] != want;
        errors.record(i, want, actual);
        positions |= Word(1) << (i % 64);
    }
};

size_t scan(const Region & region, const char * range, unsigned mask, int threads) {
    const int passes = threads == 1 ? 4 : 32;
    Counts total;
    unsigned cpus = 0;
    const auto start = omp_get_wtime();
    #pragma omp parallel num_threads(threads) reduction(|:cpus)
    {
        const int id = omp_get_thread_num(), n = omp_get_num_threads();
        const int cpu = sched_getcpu();
        if (cpu >= 0 && cpu < 8) cpus |= 1u << cpu;
        Counts local;
        for (int pass = 0; pass < passes; ++pass) {
            for (size_t j = id; j < region.size(); j += n) {
                const volatile Word * data = region[j];
                for (size_t base = 0; base < chunk_words; base += 32) {
                    const Word flip = polarity(base, mask);
                    #pragma GCC unroll 8
                    for (size_t k = 0; k < 32; ++k) {
                        const Word actual = data[base + k], want = coupling_line.inverse[k % 8] ^ flip;
                        if (actual != want) local.record(data, base + k, want, actual);
                    }
                }
            }
        }
        #pragma omp critical
        {
            total.errors.merge(local.errors);
            total.immediate += local.immediate;
            total.positions |= local.positions;
        }
    }
    const double elapsed = omp_get_wtime() - start;
    if (__builtin_popcount(cpus) != threads)
        throw std::runtime_error("need distinct X100 CPUs; discard phase comparison");
    size_t later = 0;
    for (const volatile Word * data : region)
        for (size_t i = 0; i < chunk_words; ++i) later += data[i] != expected(i, mask);
    const auto & e = total.errors;
    std::fprintf(stderr, "scalar range=%s mask=%u threads=%d MiB=%zu GB/s=%.2f errors=%zu low256=%zu high256=%zu "
                         "immediate_errors=%zu reread_errors=%zu set_bits=%#llx cleared_bits=%#llx word_mask=%#llx\n",
                 range, mask, threads, bytes * passes >> 20, bytes * passes / elapsed / 1e9,
                 e.count, e.low, e.count - e.low, total.immediate, later,
                 (unsigned long long) e.set_bits, (unsigned long long) e.cleared_bits,
                 (unsigned long long) total.positions);
    return e.count + later;
}

size_t compare(const Region & lower, const Region & upper) {
    size_t errors = 0;
    for (const auto * region : {&lower, &upper}) {
        // Repeat in reverse order to distinguish a phase effect from run order.
        for (unsigned mask : {3, 1, 2, 0, 2, 1, 3}) {
            for (volatile Word * data : *region)
                for (size_t i = 0; i < chunk_words; ++i) data[i] = expected(i, mask);
            for (int threads : {1, 8})
                errors += scan(*region, region == &lower ? "below" : "above_or_equal", mask, threads);
        }
    }
    return errors;
}
} // namespace

int main(int argc, char ** argv) try {
    if (argc != 2) return 2;
    return ranges(argv[1], compare) ? 1 : 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "phase: %s\n", e.what());
    return 2;
}
