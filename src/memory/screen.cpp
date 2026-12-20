#include "screen.h"
#include "probe.h"
#include <spacemit-session.h>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <sys/stat.h>

namespace {
using std::runtime_error;
constexpr size_t batch = 128u << 20, blocks = batch / chunk;
constexpr size_t reserve_bytes = 2ul << 30;

size_t available_bytes() {
    std::ifstream info("/proc/meminfo");
    std::string key, unit;
    size_t kib;
    while (info >> key >> kib >> unit) {
        if (key == "MemAvailable:" && unit == "kB") return kib * 1024;
    }
    throw runtime_error("cannot read MemAvailable from /proc/meminfo");
}

size_t memory_budget(size_t available) {
    unsigned percent = 80;
    if (const char * value = std::getenv("K3_MEMORY_PERCENT")) {
        const auto end = value + std::strlen(value);
        auto parsed = std::from_chars(value, end, percent);
        if (parsed.ec != std::errc{} || parsed.ptr != end || percent < 1 || percent > 100)
            throw runtime_error("K3_MEMORY_PERCENT must be 1..100");
    }
    if (available <= reserve_bytes) return 0;
    return std::min(available * percent / 100, available - reserve_bytes);
}

// Keep rejected pages mapped until selection ends. Otherwise Linux tends to
// return the very same frames on the next mmap, making no forward progress.
struct Candidates {
    struct Mapping { void * base; size_t size; };
    std::vector<Mapping> mappings;
    size_t scanned = 0;
    size_t excluded = 0, failed = 0;
    std::string stats() const {
        return "scanned_MiB=" + std::to_string(scanned >> 20) +
               " rejected_MiB=" + std::to_string((excluded + failed) * chunk >> 20) +
               " below_min_MiB=" + std::to_string(excluded * chunk >> 20) +
               " read_failed_MiB=" + std::to_string(failed * chunk >> 20);
    }
    const size_t max_scan;
    explicit Candidates(size_t limit) : max_scan(limit) { mappings.reserve(limit / batch); }
    ~Candidates() {
        for (auto [base, size] : mappings) munmap(base, size);
    }
    Word * allocate(size_t length) {
        if (!length || length > max_scan - scanned)
            throw runtime_error("screening scan limit reached: " + stats() + "; refusing inference");
        auto p = mmap(nullptr, length + chunk, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw runtime_error("cannot allocate screening sample");
        mappings.push_back({p, length + chunk});
        scanned += length;
        auto start = reinterpret_cast<Word *>((uintptr_t(p) + chunk - 1) & -chunk);
        if (madvise(start, length, MADV_HUGEPAGE)) throw runtime_error("cannot advise screening sample");
        return start;
    }
};

// The selection pass is not admission. Reject an entire 2 MiB block on
// the first mismatch, then independently stress-test the assembled pool.
enum class Sweep { Write, Read, Both };
void filter(Word * data, std::array<bool, blocks> & bad, unsigned readers, Sweep sweep) {
    spert::StreamConfig config;
    config.n_cores = readers;
    for (unsigned i = 0; i < readers; ++i) config.core_ids.push_back(8 + (i * cores + readers - 1) / readers);
    spert::Stream stream(config);
    if (!stream.valid() || stream.core_count() != readers) throw runtime_error("cannot reserve screening workers");
    auto job = stream.launch(spert::Grid{readers}, [&](spert::Context * ctx) {
        unsigned id = ctx->program_id();
        auto indices = __riscv_vand(__riscv_vid_v_u64m4(lanes), 7, lanes);
        auto inverse = __riscv_vrgather(__riscv_vle64_v_u64m4(coupling_line.inverse, 8), indices, lanes);
        // Keep all lanes streaming even after a rejection. Skipping failed
        // blocks can turn a mixed batch into a cache-resident single-reader
        // test precisely when the remaining blocks need full DRAM pressure.
        const int last = sweep == Sweep::Write ? 0 : 8;
        for (int pass = sweep == Sweep::Read ? 1 : 0; pass <= last; ++pass) {
            asm volatile("" ::: "memory");
            for (size_t i = id; i < blocks; i += readers) {
                auto p = data + i * chunk_words;
                bool failed = false;
                for (size_t j = 0; j < chunk_words; j += lanes) {
                    if (!pass) {
                        __riscv_vse64(p + j, __riscv_vnot(inverse, lanes), lanes);
                        continue;
                    }
                    auto x = __riscv_vle64_v_u64m4(p + j, lanes);
                    failed |= __riscv_vfirst(__riscv_vmsne(__riscv_vnot(x, lanes), inverse, lanes), lanes) >= 0;
                }
                bad[i] |= failed;
            }
        }
    });
    if (!job.valid() || job.sync() != spert::Status::Ok) throw runtime_error("A100 screening failed");
}

void populate(void * pool, size_t size, void * workspace, int model_fd, size_t budget) {
    // Under lighter contention even a faulty region can pass short scans.
    // Optionally exclude a measured physical prefix, never instead of testing.
    constexpr size_t page = 4096, frames_per_chunk = chunk / page;
    Word minimum = 0;
    if (const char * value = std::getenv("K3_SCREEN_MIN_GIB")) {
        unsigned gib;
        const char * end = value + std::strlen(value);
        auto parsed = std::from_chars(value, end, gib);
        if (parsed.ec != std::errc{} || parsed.ptr != end || !gib)
            throw runtime_error("K3_SCREEN_MIN_GIB requires a positive integer");
        minimum = (Word(gib) << 30) / page;
    }
    // Donors become the pool via mremap, not a second copy. Rejected
    // blocks stay resident until selection ends and count against the cap.
    Candidates candidates(budget / batch * batch);
    size_t moved = 0;
    // Amortize pagemap startup only over batches we need even if every
    // block passes. Keep the pressure and free-page checks per batch.
    constexpr size_t group = 4;
    const size_t total = size + ScreenedMemory::workspace_bytes;
    while (moved < total) {
        const size_t count = minimum ? std::min({group, (total - moved + batch - 1) / batch,
                                                 (candidates.max_scan - candidates.scanned) / batch}) : 1;
        auto base = candidates.allocate(count * batch);
        std::array<std::array<bool, blocks>, group> rejected{};
        for (size_t j = 0; j < count; ++j) {
            constexpr long reserve_pages = (reserve_bytes + batch) / page;
            long free_pages = sysconf(_SC_AVPHYS_PAGES);
            if (free_pages >= 0 && free_pages < reserve_pages && model_fd >= 0) {
                // The next upload can reread clean GGUF pages. Advise once,
                // never discard other files or retry a failed memory probe.
                const int status = posix_fadvise(model_fd, 0, 0, POSIX_FADV_DONTNEED);
                model_fd = -1;
                const long before = free_pages;
                free_pages = sysconf(_SC_AVPHYS_PAGES);
                fprintf(stderr, "A100 GGUF cache release: status=%d free_pages=%ld->%ld\n",
                        status, before, free_pages);
            }
            if (free_pages < reserve_pages)
                throw runtime_error("screening needs 2 GiB free: free_pages=" + std::to_string(free_pages) +
                                    "; refusing inference");
            // Fault in private pages before reading pagemap. With a floor,
            // defer all read sweeps until we know which batches can qualify.
            filter(base + j * (batch / sizeof(Word)), rejected[j], cores,
                   minimum ? Sweep::Write : Sweep::Both);
        }
        std::array<size_t, group> excluded{};
        if (minimum) {
            const auto frames = page_frames(base, count * batch, page);
            for (size_t i = 0; i < blocks * count; ++i) {
                auto first = frames.begin() + i * frames_per_chunk;
                if (*std::min_element(first, first + frames_per_chunk) < minimum) {
                    ++excluded[i / blocks];
                    rejected[i / blocks][i % blocks] = true;
                }
            }
        }
        for (size_t j = 0; j < count; ++j) {
            auto data = base + j * (batch / sizeof(Word));
            auto & bad = rejected[j];
            // Even one eligible block needs the full batch streaming at
            // all three reader counts, including blocks below the floor.
            if (excluded[j] != blocks) {
                if (minimum) filter(data, bad, cores, Sweep::Read);
                for (unsigned readers : {4u, 6u}) filter(data, bad, readers, Sweep::Read);
            }
            // A block below the floor is ineligible even if a read also failed.
            candidates.excluded += excluded[j];
            candidates.failed += std::count(bad.begin(), bad.end(), true) - excluded[j];
            for (size_t i = 0; i < blocks && moved < total;) {
                if (bad[i]) { ++i; continue; }
                const bool first = moved < size;
                auto dest = first ? static_cast<char *>(pool) + moved : static_cast<char *>(workspace) + (moved - size);
                size_t remaining = (first ? size : total) - moved;
                size_t n = 1;
                while (i + n < blocks && !bad[i + n] && n * chunk < remaining) ++n;
                const size_t length = std::min(n * chunk, remaining);
                // DONTUNMAP retains the donor address range until cleanup, so
                // munmap cannot tear down an intervening SDK allocation.
                if (mremap(data + i * chunk_words, length, length,
                           MREMAP_MAYMOVE | MREMAP_FIXED | MREMAP_DONTUNMAP, dest) != dest)
                    throw runtime_error("cannot move screened pages; refusing inference");
                i += n;
                moved += length;
            }
        }
    }
    if (minimum) {
        auto verify = [&](void * start, size_t length) {
            const auto frames = page_frames(static_cast<Word *>(start), length, page);
            if (*std::min_element(frames.begin(), frames.end()) < minimum)
                throw runtime_error("screened placement changed; refusing inference");
        };
        verify(pool, size);
        verify(workspace, ScreenedMemory::workspace_bytes);
        fprintf(stderr, "A100 placement verified at allocation: minimum_GiB=%zu\n", minimum * page >> 30);
    }
    fprintf(stderr, "A100 screened pool=%zu workspace=%zu %s\n",
            size, ScreenedMemory::workspace_bytes, candidates.stats().c_str());
}
} // namespace

ScreenPlan::ScreenPlan(ggml_backend_t device, ggml_context * tensors)
    : available(available_bytes()), budget(memory_budget(available)), type(ggml_backend_get_default_buffer_type(device)) {
    const auto info = spert::backend_info();
    if (getpagesize() != 4096 || info.core_arch_id != 0xa064 || info.vlen != 128 || info.num_cores != cores ||
        std::string_view(ggml_backend_name(device)) != "SPACEMIT0")
        throw runtime_error("screening requires eight K3 A100s and 4 KiB base pages");
    weights = ggml_backend_alloc_ctx_tensors_from_buft_size(tensors, type);
    // Both backends share a lowest-address-first allocator. Leave room for
    // the reference and projector before the decoder gets its first scratch
    // buffer. Estimates are not a guarantee: guard every actual allocation.
    const auto mode = std::getenv("K3_SCREEN_MODE");
    paired = mode && std::string_view(mode).starts_with("check");
    extra = 64u << 20;
    if (paired) extra += 256u << 20;
    if (const char * path = std::getenv("K3_SCREEN_PROJECTOR")) {
        struct stat file{};
        if (stat(path, &file) || file.st_size <= 0)
            throw runtime_error("invalid projector for screened pool");
        // MTMD allocates through the same backend. IME2 keeps both the
        // original BF16 matrices and their packed copies in that buffer.
        ggml_context * raw = nullptr;
        gguf_context_ptr meta(gguf_init_from_file(path, {true, &raw}));
        ggml_context_ptr tensors(raw);
        if (!meta || !tensors) throw runtime_error("invalid projector metadata");
        const size_t packed = ggml_backend_alloc_ctx_tensors_from_buft_size(tensors.get(), type);
        if (!packed || packed > SIZE_MAX / 8) throw runtime_error("invalid projector allocation size");
        extra += std::max(size_t(file.st_size), packed) + (128u << 20);
    }
}

void ScreenPlan::layout(ggml_context * tensors, size_t scratch) {
    state = ggml_backend_alloc_ctx_tensors_from_buft_size(tensors, type);
    if (!weights || !state || std::max({weights, state, scratch, extra}) > SIZE_MAX / 8)
        throw runtime_error("invalid screened allocation size");
    const size_t requested = (weights + state + scratch) * (paired ? 2 : 1) + extra;
    // Leave one page in the SDK chunk for the guard graph. Its live
    // allocation keeps the pool mapped when the reservation is released.
    pool = GGML_PAD(std::max(bytes * admission_groups.size(), requested) + 4096, chunk) - 4096;
    required = GGML_PAD(pool + ScreenedMemory::workspace_bytes, batch);
}

ggml_backend_buffer_ptr ScreenedMemory::reserve(ggml_backend_t device, const ScreenPlan & plan, int model_fd) {
    if (!plan.fits())
        throw runtime_error("screened memory requires " + std::to_string(plan.required >> 20) +
                            " MiB, budget " + std::to_string(plan.budget >> 20) + " MiB; refusing inference");
    size = plan.pool;
    ggml_backend_buffer_ptr pool(ggml_backend_alloc_buffer(device, size));
    if (!pool) throw runtime_error("cannot reserve screened pool");
    auto p = static_cast<Word *>(ggml_backend_buffer_get_base(pool.get()));
    base = uintptr_t(p);
    if (!p || base % 4096 || ggml_backend_buffer_get_size(pool.get()) != size)
        throw runtime_error("incompatible SDK pool alignment or size");

    // SDK 0.2.7 normally uses realloc, whose first page also holds malloc
    // metadata. Install free-compatible, aligned storage before any graph.
    // Only the pinned diagnostic build has access to this private ABI.
    auto & session = *static_cast<spacemit_session *>(device->context);
    std::lock_guard lock(session.stream_mutex);
    if (session.workspace || session.workspace_size || session.num_cores != cores || session.vlen != 128)
        throw runtime_error("screening requires a fresh SDK session");
    std::unique_ptr<void, decltype(&std::free)> aligned(std::aligned_alloc(chunk, workspace_bytes), std::free);
    if (!aligned) throw std::bad_alloc();
    populate(p, size, aligned.get(), model_fd, plan.budget);
    preflight([&](size_t index) {
        Region sample;
        for (size_t i = 0; i < sample.size(); ++i) sample[i] = p + index * words + i * chunk_words;
        return sample;
    });
    workspace = session.workspace = aligned.release();
    session.workspace_size = workspace_bytes;
    return pool;
}
