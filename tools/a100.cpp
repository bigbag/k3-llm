// Run before the GGML backend initializes its process-wide worker pool.
#include "cache.h"
#include "probe.h"
#include <riscv_vector.h>
#include <spert.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <latch>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {
size_t compare_ranges(const Region & lower, const Region & upper) {
    size_t errors = 0;
    for (unsigned workers : {4u, 6u, 8u, 1u}) {
        errors += probe(lower, workers, stress_line, "stress", " range=below");
        errors += probe(upper, workers, stress_line, "stress", " range=above_or_equal");
        errors += probe(upper, workers, activation_lines, "activation", " range=above_or_equal");
        errors += probe(lower, workers, activation_lines, "activation", " range=below");
        errors += probe(lower, workers, coupling_line, "coupling", " range=below");
        errors += probe(upper, workers, coupling_line, "coupling", " range=above_or_equal");
    }
    return errors;
}

// Cross the writer and reader on the same pages. Track distinct faulty words
// separately from repeated observations; neither count is a count of bad cells.
constexpr size_t page_words = 4096 / sizeof(Word);
struct Sample {
    ReadErrors errors;
    Word bad[page_words / 64]{};
};

template<bool accelerator>
bool sample_reads(const Word * data, Sample * samples, size_t begin, size_t end) {
    constexpr size_t width = accelerator ? 64 : 32;
    if (__riscv_vlenb() != (accelerator ? 128 : 32)) return false;
    auto load = [](const Word * p, size_t n) {
        if constexpr (accelerator) return __riscv_vle64_v_u64m4(p, n);
        else return __riscv_vle64_v_u64m8(p, n);
    };
    auto ids = [] {
        if constexpr (accelerator) return __riscv_vid_v_u64m4(width);
        else return __riscv_vid_v_u64m8(width);
    }();
    auto inverse = __riscv_vrgather(load(coupling_line.inverse, 8), __riscv_vand(ids, 7, width), width);
    for (unsigned pass = 0; pass < passes / 2; ++pass) {
        asm volatile("" ::: "memory");
        for (size_t i = begin; i < end; i += width) {
            auto & s = samples[i / page_words];
            if (!s.errors.compare<width>(i % page_words, load(data + i, width), inverse, coupling_line, s.bad))
                return false;
        }
    }
    return true;
}

constexpr size_t line = k3_cache::line;

// A later clean scan alone doesn't distinguish eviction from an intermittent
// load. Alternate *lines*, not words: neighbours share a cache operation.
struct Rereads {
    size_t same_rvv = 0, control = 0, control_bad = 0, selected = 0, selected_bad = 0;
};

Rereads compare_flush(const Word * p, const std::vector<Word> & repeated,
                      const std::vector<Sample> & samples, bool select_first) {
    constexpr size_t per_line = line / sizeof(Word);
    const volatile Word * host = p;
    Rereads result;
    auto visit = [&](auto fn) {
        bool selected = select_first;
        for (size_t block = 0; block < repeated.size(); ++block) {
            Word mask = repeated[block];
            while (mask) {
                const size_t start = std::countr_zero(mask) / per_line * per_line;
                const Word hits = (mask >> start) & ((Word(1) << per_line) - 1);
                fn(block * 64 + start, hits, selected);
                mask &= ~(hits << start);
                selected = !selected;
            }
        }
    };
    visit([&](size_t i, Word, bool selected) {
        if (selected) k3_cache::flush_line(p + i);
    });
    asm volatile("fence rw,rw" ::: "memory");
    visit([&](size_t i, Word hits, bool selected) {
        for (; hits; hits &= hits - 1) {
            const size_t j = i + std::countr_zero(hits);
            const bool bad = host[j] != coupling_line[j % 8];
            const Word rvv = samples[j / page_words].bad[j % page_words / 64];
            result.same_rvv += (rvv >> (j % 64)) & 1;
            if (selected) {
                ++result.selected;
                result.selected_bad += bad;
            } else {
                ++result.control;
                result.control_bad += bad;
            }
        }
    });
    return result;
}

bool locality() {
    k3_cache::require_flush();
    constexpr size_t page = page_words * sizeof(Word), workers = 4, part = words / workers;
    static_assert(part % page_words == 0);
    if (getpagesize() != page || __riscv_vlenb() != 32) throw std::runtime_error("need X100 and 4 KiB pages");
    std::unique_ptr<Word, decltype(&std::free)> data(static_cast<Word *>(std::aligned_alloc(page, bytes)), std::free);
    if (!data) throw std::bad_alloc();
    Word * p = data.get();
    if (madvise(p, bytes, MADV_NOHUGEPAGE)) throw std::runtime_error("cannot request base pages");
    for (size_t i = 0; i < words; i += page_words) p[i] = i;
    const auto frames = page_frames(p, bytes, page);
    std::vector<Sample> samples(frames.size());
    spert::Stream stream(spert::StreamConfig{workers, {8, 10, 12, 14}});
    if (!stream.valid() || stream.core_count() != workers) throw std::runtime_error("cannot reserve four A100 workers");
    auto launch = [&](auto fn) {
        auto job = stream.launch(spert::Grid{workers}, [&](spert::Context * ctx) { fn(ctx->program_id()); });
        if (!job.valid() || job.sync() != spert::Status::Ok) throw std::runtime_error("SPERT locality probe failed");
    };
    // Keep the two scalar scans separate from the hot RVV samples.
    std::vector<Word> repeated(words / 64);
    auto scalar = [&](Word * masks = nullptr, bool intersect = false) {
        const volatile Word * host = p;
        size_t count = 0;
        for (size_t i = 0; i < words; i += 64) {
            Word mask = 0;
            for (size_t j = 0; j < 64; ++j) {
                if (host[i + j] != coupling_line[j % 8]) {
                    ++count;
                    mask |= Word(1) << j;
                }
            }
            if (masks) masks[i / 64] = intersect ? masks[i / 64] & mask : mask;
        }
        return count;
    };
    struct Band { size_t pages = 0, affected[4]{}, events[4]{}, repeated[4]{}; };
    std::map<Word, Band> bands;
    for (Word f : frames) ++bands[f / ((1u << 30) / page)].pages;
    bool failed = false;
    for (int trial = 0; trial < 4; ++trial) {
        const bool write_ai = trial & 1, read_ai = trial < 2;
        std::fill(samples.begin(), samples.end(), Sample{});
        auto fill = [&](size_t id) {
            for (size_t i = id * part; i < (id + 1) * part; ++i) p[i] = coupling_line[i % 8];
        };
        if (write_ai) launch(fill);
        else for (size_t id = 0; id < workers; ++id) fill(id);
        const size_t before = scalar();
        std::array<bool, workers> valid{};
        if (read_ai) {
            launch([&](size_t id) { valid[id] = sample_reads<true>(p, samples.data(), id * part, (id + 1) * part); });
        } else {
            std::jthread threads[workers];
            for (size_t id = 0; id < workers; ++id)
                threads[id] = std::jthread([&, id] { valid[id] = sample_reads<false>(p, samples.data(), id * part, (id + 1) * part); });
        }
        if (std::find(valid.begin(), valid.end(), false) != valid.end())
            throw std::runtime_error("wrong VLEN or inconsistent RVV reference; discard locality scan");
        const size_t after = scalar(repeated.data());
        const size_t again = scalar(repeated.data(), true);
        const auto check = compare_flush(p, repeated, samples, trial % 2 == 0);
        // Flush only our private sample. A clean reread cannot undo a prior failure.
        k3_cache::flush(p, bytes);
        const size_t flushed = scalar();
        if (page_frames(p, bytes, page) != frames) throw std::runtime_error("pages moved; discard locality scan");
        ReadErrors total;
        size_t distinct = 0;
        Word positions = 0;
        for (size_t i = 0; i < samples.size(); ++i) {
            const auto & s = samples[i];
            auto & band = bands.at(frames[i] / ((1u << 30) / page));
            for (size_t j = 0; j < page_words / 64; ++j)
                band.repeated[trial] += std::popcount(repeated[i * (page_words / 64) + j]);
            if (!s.errors.count) continue;
            ++band.affected[trial];
            band.events[trial] += s.errors.count;
            total.merge(s.errors);
            for (Word mask : s.bad) {
                positions |= mask;
                distinct += std::popcount(mask);
            }
        }
        fprintf(stderr, "trial=%d writer=%s reader=%s before=%zu errors=%zu distinct=%zu word_mask=%#llx "
                "set_bits=%#llx cleared_bits=%#llx after=%zu again=%zu flushed=%zu\n",
                trial, write_ai ? "A100" : "X100", read_ai ? "A100" : "X100", before, total.count, distinct,
                (unsigned long long) positions, (unsigned long long) total.set_bits,
                (unsigned long long) total.cleared_bits, after, again, flushed);
        fprintf(stderr, "reread trial=%d repeated=%zu same_rvv=%zu control_bad=%zu/%zu selected_bad=%zu/%zu\n",
                trial, check.control + check.selected, check.same_rvv, check.control_bad, check.control,
                check.selected_bad, check.selected);
        failed |= before || total.count || after || again || flushed;
    }
    fprintf(stderr, "physical placement matched; GiB pages affected:errors:repeated per trial (0..3)\n");
    for (const auto & [gib, band] : bands) {
        fprintf(stderr, "%llu %zu", (unsigned long long) gib, band.pages);
        for (int i = 0; i < 4; ++i) fprintf(stderr, " %zu:%zu:%zu", band.affected[i], band.events[i], band.repeated[i]);
        fputc('\n', stderr);
    }
    return failed;
}

// A quiet single-reader sample can miss faults under concurrent host traffic.
// Keep the X100 stream disjoint: no shared writes or changes to the test pattern.
size_t mixed(const Region & region) {
    auto traffic = std::make_unique_for_overwrite<Word[]>(words);
    // Even the unrequested words in each cache line affect the error rate.
    for (size_t i = 0; i < words; ++i) traffic[i] = i * 0x9e3779b97f4a7c15ULL;

    constexpr unsigned trials = 8;
    size_t errors = 0;
    for (bool load : {false, true, false, true}) {
        size_t sweeps = 0;
        std::jthread reader;
        std::latch started(1);
        if (load) {
            reader = std::jthread([&](std::stop_token stop) {
                const volatile Word * src = traffic.get();
                do {
                    // One scalar load per 64-byte cache line.
                    for (size_t i = 0; i < words; i += 8) (void) src[i];
                    if (++sweeps == 1) started.count_down();
                } while (!stop.stop_requested());
            });
            started.wait();
        }
        size_t count = 0;
        for (unsigned i = 0; i < trials; ++i) count += probe(region, 1, activation_lines, "activation");
        if (load) {
            reader.request_stop();
            reader.join();
        }
        fprintf(stderr, "mixed x100=%s sweeps=%zu A100_MiB=%zu errors=%zu\n",
                load ? "on" : "off", sweeps, bytes * passes * trials >> 20, count);
        errors += count;
    }
    return errors;
}
} // namespace

int main(int argc, char ** argv) try {
    const bool admission = argc == 2 && std::string_view(argv[1]) == "preflight";
    const bool stress = argc == 2 && std::string_view(argv[1]) == "mixed";
    const bool compare = argc == 3 && std::string_view(argv[1]) == "ranges";
    const bool locate = argc == 2 && std::string_view(argv[1]) == "locality";
    if (argc != 1 && !admission && !stress && !compare && !locate) return 2;
    auto info = spert::backend_info();
    if (info.core_arch_id != 0xa064 || info.vlen != 128 || info.num_cores < cores)
        throw std::runtime_error("need eight K3 A100 cores with VLEN=1024");
    if (compare) return ranges(argv[2], compare_ranges);
    if (locate) return locality();
    // Four readers saturate memory sooner than eight on K3. Start there.
    // Sample distinct pages per group for admission, but keep the same
    // pages across reader counts for diagnostic comparisons.
    const size_t samples = admission ? admission_groups.size() : 1;
    std::unique_ptr<Word, decltype(&std::free)> data(
        static_cast<Word *>(std::aligned_alloc(4096, bytes * samples)), std::free);
    if (!data) throw std::bad_alloc();
    auto sample = [&](size_t index) {
        Region region;
        for (size_t i = 0; i < region.size(); ++i)
            region[i] = data.get() + index * words + i * chunk_words;
        return region;
    };
    if (stress) return mixed(sample(0)) != 0;

    if (admission) {
        preflight(sample);
        return 0;
    }
    size_t errors = 0;
    const auto region = sample(0);
    for (unsigned workers : {4u, 6u, cores, 1u}) {
        errors += probe(region, workers, coupling_line, "coupling");
        errors += probe(region, workers, stress_line, "stress");
        errors += probe(region, workers, activation_lines, "activation");
    }
    return errors != 0;
} catch (const std::exception & e) {
    fprintf(stderr, "A100: %s\n", e.what());
    return 1;
}
