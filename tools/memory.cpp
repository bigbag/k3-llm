// Independent X100 control: check the source directly and after libc memcpy.
// Run without a model or accelerator runtime. A clean sample is not a RAM certification.
#include "activation.h"
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <omp.h>
#include <riscv_vector.h>
#include <sched.h>

namespace {
using Word = uint64_t;
constexpr size_t count = 1u << 24;
Word pattern(size_t index) { return (index + 57) * 0x93779f4ac7bfb3bfULL; }

// Exercise the pinned inference core with full-width RVV loads. Scalar
// reads alone missed failures on a single X100. Inspect the failing vector
// before another load can replace it with clean data.
template<size_t N>
bool check_x100(const char * name, const Pattern<N> & line) {
    constexpr size_t lanes = 32, words = (64u << 20) / sizeof(Word), passes = 64;
    static_assert(lanes % N == 0);
    std::unique_ptr<Word, decltype(&std::free)> data(
        static_cast<Word *>(std::aligned_alloc(512, words * sizeof(Word))), std::free);
    if (!data) throw std::bad_alloc();
    for (size_t i = 0; i < words; ++i) data.get()[i] = line[i % N];
    static_assert((N & (N - 1)) == 0);
    auto indices = __riscv_vand(__riscv_vid_v_u64m8(lanes), N - 1, lanes);
    auto inverse = __riscv_vrgather(__riscv_vle64_v_u64m8(line.inverse, N), indices, lanes);
    ReadErrors errors;
    for (size_t pass = 0; pass < passes; ++pass) {
        asm volatile("" ::: "memory");
        for (size_t i = 0; i < words; i += lanes) {
            auto x = __riscv_vle64_v_u64m8(data.get() + i, lanes);
            if (!errors.compare<lanes>(i, x, inverse, line)) {
                std::fprintf(stderr, "X100 pattern=%s inconsistent RVV reference; discard scan\n", name);
                return false;
            }
        }
    }
    std::fprintf(stderr, "X100 cpu=%d MiB=%zu pattern=%s errors=%zu set_bits=%#llx cleared_bits=%#llx\n",
                 sched_getcpu(), words * sizeof(Word) * passes >> 20, name, errors.count,
                 (unsigned long long) errors.set_bits, (unsigned long long) errors.cleared_bits);
    return errors.count == 0;
}

// Keep this reproducer scalar and independent of the accelerator runtime.
template<size_t N>
bool check_line(const char * pattern_name, const Pattern<N> & line) {
    constexpr size_t line_words = 64 / sizeof(Word);
    static_assert(N >= line_words);
    constexpr size_t words = (64u << 20) / sizeof(Word);
    constexpr int passes = 64;
    std::unique_ptr<Word, decltype(&std::free)> buffer(
        static_cast<Word *>(std::aligned_alloc(512, words * sizeof(Word))), std::free);
    if (!buffer) throw std::bad_alloc();
    for (size_t i = 0; i < words; ++i) buffer.get()[i] = line[i % line_words];
    const volatile Word * data = buffer.get();
    bool clean = true;
    for (int threads : {1, 8}) {
        size_t repeated = 0, later = 0;
        ReadErrors total;
        int workers = 0;
        #pragma omp parallel num_threads(threads) reduction(+:repeated,later)
        {
            ReadErrors local;
            const int id = omp_get_thread_num(), n = omp_get_num_threads();
            if (!id) workers = n;
            const size_t begin = words * id / n, end = words * (id + 1) / n;
            size_t first = words;
            for (int pass = 0; pass < passes; ++pass) {
                for (size_t i = begin; i < end; ++i) {
                    const Word expected = line[i % line_words];
                    const Word actual = data[i];
                    if (actual == expected) continue;
                    local.record(i, expected, actual);
                    repeated += data[i] != expected;
                    if (first == words) first = i;
                }
            }
            #pragma omp barrier
            if (first != words) later += data[first] != line[first % line_words];
            #pragma omp critical
            total.merge(local);
        }
        // Recheck the entire buffer without rewriting it or running other readers.
        size_t reread = 0;
        if (total.count) {
            for (size_t i = 0; i < words; ++i) reread += data[i] != line[i % line_words];
        }
        std::printf("line threads=%d MiB=%zu errors=%zu xor_or=%#llx immediate_errors=%zu first_still_bad_workers=%zu "
                    "low256=%zu high256=%zu set_bits=%#llx cleared_bits=%#llx pattern=%s reread_errors=%zu\n",
                    workers, words * sizeof(Word) * passes >> 20, total.count,
                    (unsigned long long) (total.set_bits | total.cleared_bits), repeated, later,
                    total.low, total.count - total.low, (unsigned long long) total.set_bits, (unsigned long long) total.cleared_bits,
                    pattern_name, reread);
        clean &= total.count == 0 && workers == threads;
    }
    return clean;
}
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::strcmp(argv[1], "x100") == 0) {
        if (__riscv_vlenb() != 32 || unsigned(sched_getcpu()) >= 8) {
            std::fprintf(stderr, "expected X100 with VLEN=256\n");
            return EXIT_FAILURE;
        }
        bool clean = check_x100("coupling", coupling_line);
        clean &= check_x100("stress", stress_line);
        clean &= check_x100("activation", activation_lines);
        return clean ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "line") != 0)) {
        std::fprintf(stderr, "usage: memory [line|x100]\n");
        return 2;
    }
    bool failed = !check_line("activation", activation_lines);
    failed |= !check_line("stress", stress_line);
    failed |= !check_line("coupling", coupling_line);
    if (argc == 2) return failed ? EXIT_FAILURE : EXIT_SUCCESS;
    auto source = std::make_unique_for_overwrite<Word[]>(count);
    auto copy = std::make_unique_for_overwrite<Word[]>(count);
    for (size_t i = 0; i < count; ++i) source[i] = pattern(i);
    for (int threads : {1, 8}) {
        for (bool copying : {false, true}) {
            std::atomic<size_t> errors = 0;
            const int passes = threads == 1 ? 48 : 512;
            #pragma omp parallel num_threads(threads)
            {
                const int id = omp_get_thread_num(), workers = omp_get_num_threads();
                const size_t begin = count * id / workers, end = count * (id + 1) / workers;
                const volatile Word * data = copying ? copy.get() : source.get();
                for (int pass = 0; pass < passes; ++pass) {
                    if (copying) std::memcpy(copy.get() + begin, source.get() + begin, (end - begin) * sizeof(Word));
                    for (size_t i = begin; i < end; ++i) {
                        Word diff = data[i] ^ pattern(i);
                        if (diff && errors.fetch_add(1, std::memory_order_relaxed) < 4)
                            std::fprintf(stderr, "worker=%d pass=%d word=%zu xor=%#llx\n", id, pass, i, (unsigned long long) diff);
                    }
                }
            }
            std::printf("%s threads=%d MiB=%zu errors=%zu\n", copying ? "copy" : "read", threads,
                        count * sizeof(Word) * passes >> 20, errors.load());
            failed |= errors.load() != 0;
        }
    }
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
