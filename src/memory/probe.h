#pragma once
#include "activation.h"
#include "physical.h"
#include <spert.hpp>
#include <chrono>
#include <optional>

namespace {
constexpr size_t lanes = 64;
constexpr unsigned cores = 8, passes = 64;
static_assert(Region{}.size() % cores == 0 && chunk_words % lanes == 0);

template<size_t N>
std::optional<ReadErrors> scan(Word * const * chunks, size_t count, const Pattern<N> & pattern) {
    static_assert(lanes % N == 0 && (N & (N - 1)) == 0);
    // Don't materialize a second copy of the stress pattern on the stack:
    // it can suffer the very same read faults as the buffer being tested.
    auto indices = __riscv_vand(__riscv_vid_v_u64m4(lanes), N - 1, lanes);
    auto inverse = __riscv_vrgather(__riscv_vle64_v_u64m4(pattern.inverse, N), indices, lanes);
    ReadErrors result;
    for (unsigned pass = 0; pass < passes; ++pass) {
        // Every pass must reload the data, not reuse an earlier comparison.
        asm volatile("" ::: "memory");
        for (size_t c = 0; c < count; ++c) {
            const Word * data = chunks[c];
            // Chunk and pass strides are multiples of 512 bytes, so the
            // flattened word index preserves the physical low/high phase.
            const size_t base = (pass * count + c) * chunk_words;
            for (size_t i = 0; i < chunk_words; i += lanes) {
                auto x = __riscv_vle64_v_u64m4(data + i, lanes);
                if (!result.compare<lanes>(base + i, x, inverse, pattern)) return std::nullopt;
            }
        }
    }
    return result;
}

template<size_t N>
size_t probe(const Region & region, unsigned workers, const Pattern<N> & pattern, const char * name,
             const char * range = "") {
    // A failed parallel scan can leave mismatches visible even to X100.
    // Start each worker count from an independently written pattern.
    for (Word * data : region)
        for (size_t i = 0; i < chunk_words; ++i) data[i] = pattern[i % N];
    spert::StreamConfig config;
    config.n_cores = workers;
    // Mirror the first active worker of each GEMV group, including Q5's six.
    for (unsigned i = 0; i < workers; ++i) config.core_ids.push_back(8 + (i * cores + workers - 1) / workers);
    spert::Stream stream(config);
    if (!stream.valid() || stream.core_count() != workers) throw std::runtime_error("cannot reserve A100 workers");
    std::optional<ReadErrors> results[cores];
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    auto job = stream.launch(spert::Grid{workers}, [&](spert::Context * ctx) {
        const unsigned id = ctx->program_id();
        const size_t begin = region.size() * id / workers;
        const size_t end = region.size() * (id + 1) / workers;
        results[id] = scan(region.data() + begin, end - begin, pattern);
    });
    if (!job.valid() || job.sync() != spert::Status::Ok) throw std::runtime_error("SPERT read probe failed");
    double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    ReadErrors total;
    for (unsigned i = 0; i < workers; ++i) {
        if (!results[i]) throw std::runtime_error("inconsistent RVV reference; discard scan; refusing inference");
        total.merge(*results[i]);
    }
    fprintf(stderr, "A100 workers=%u MiB=%zu GB/s=%.2f errors=%zu first_xor=%#llx "
            "low256=%zu high256=%zu set_bits=%#llx cleared_bits=%#llx pattern=%s%s\n", workers,
            bytes * passes >> 20, bytes * passes / seconds / 1e9, total.count, (unsigned long long) total.first_xor,
            total.low, total.count - total.low, (unsigned long long) total.set_bits, (unsigned long long) total.cleared_bits, name, range);
    if (!total.count) return 0;
    for (unsigned id = 0; id < workers; ++id) {
        const auto & error = *results[id];
        if (!error.count) continue;
        const size_t begin = region.size() * id / workers;
        const size_t end = region.size() * (id + 1) / workers;
        const size_t per_pass = (end - begin) * chunk_words;
        const size_t offset = (begin * chunk_words + error.first_index % per_pass) * sizeof(Word);
        fprintf(stderr, "A100 worker=%u pass=%zu sample_byte=%zu phase512=%zu word_xor=%#llx\n",
                id, 1 + error.first_index / per_pass, offset, offset % 512,
                (unsigned long long) error.first_xor);
    }
    size_t mismatches = 0;
    for (const volatile Word * host : region)
        for (size_t i = 0; i < chunk_words; ++i)
            mismatches += host[i] != pattern[i % N];
    fprintf(stderr, "X100 reread after %u A100 worker(s): mismatched_words=%zu\n", workers, mismatches);
    return total.count;
}

constexpr std::array admission_groups = {4u, 6u, cores};

template<class Sample>
void preflight(Sample sample) {
    for (size_t i = 0; i < admission_groups.size(); ++i) {
        unsigned readers = admission_groups[i];
        auto region = sample(i);
        if (probe(region, readers, coupling_line, "coupling") ||
            probe(region, readers, stress_line, "stress") ||
            probe(region, readers, activation_lines, "activation"))
            throw std::runtime_error("memory read errors; refusing inference");
    }
}
} // namespace
