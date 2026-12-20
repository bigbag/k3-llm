#pragma once
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {
using Word = std::uint64_t;
constexpr size_t bytes = 32u << 20, words = bytes / sizeof(Word);
constexpr size_t chunk = 2u << 20, chunk_words = chunk / sizeof(Word);
using Region = std::array<Word *, bytes / chunk>;
static_assert(bytes % chunk == 0);

// Only explicit physical diagnostics need page frame numbers. Elevate
// just dd, never the SDK or model process. Do not print or persist PFNs.
std::vector<Word> page_frames(const Word * data, size_t bytes, size_t page) {
    std::vector<Word> frames(bytes / page);
    char command[256];
    std::snprintf(command, sizeof(command),
        "/usr/bin/sudo -n /usr/bin/dd if=/proc/%d/pagemap iflag=skip_bytes,count_bytes "
        "skip=%zu count=%zu bs=65536 status=none",
        getpid(), reinterpret_cast<uintptr_t>(data) / page * sizeof(Word), frames.size() * sizeof(Word));
    FILE * pipe = popen(command, "r");
    if (!pipe) throw std::runtime_error("cannot start pagemap reader");
    size_t n = std::fread(frames.data(), sizeof(Word), frames.size(), pipe);
    if (pclose(pipe) != 0 || n != frames.size())
        throw std::runtime_error("cannot read probe pagemap; physical diagnostics need sudo -n for dd");
    for (auto & entry : frames) {
        constexpr Word present = Word(1) << 63, mask = (Word(1) << 55) - 1;
        if (!(entry & present) || !(entry & mask)) throw std::runtime_error("missing or hidden page frame");
        entry &= mask;
    }
    return frames;
}

template<class Test>
bool ranges(std::string_view arg, Test test) {
    unsigned gib;
    auto end = arg.data() + arg.size();
    auto parsed = std::from_chars(arg.data(), end, gib);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !gib)
        throw std::runtime_error("expected a positive physical address in GiB");
    constexpr size_t pool = 512u << 20;
    const size_t page = getpagesize(), split = (Word(gib) << 30) / page;
    std::unique_ptr<Word, decltype(&std::free)> data(static_cast<Word *>(std::aligned_alloc(chunk, pool)), std::free);
    if (!data) throw std::bad_alloc();
    madvise(data.get(), pool, MADV_HUGEPAGE);
    // Fault in private pages before looking up their physical placement.
    for (size_t i = 0; i < pool / sizeof(Word); i += page / sizeof(Word)) data.get()[i] = i;
    const auto before = page_frames(data.get(), pool, page);
    Region lower, upper;
    size_t low = 0, high = 0;
    const size_t stride = chunk / page;
    for (size_t i = 0; i < before.size(); i += stride) {
        // A huge page is a hint, not a guarantee. Check every base page.
        auto [lo, hi] = std::minmax_element(before.begin() + i, before.begin() + i + stride);
        auto ptr = data.get() + i * (page / sizeof(Word));
        if (*hi < split && low < lower.size()) lower[low++] = ptr;
        if (*lo >= split && high < upper.size()) upper[high++] = ptr;
    }
    if (low != lower.size() || high != upper.size())
        throw std::runtime_error("insufficient 2 MiB blocks on both sides of the physical split; no comparison");
    fprintf(stderr, "physical split_GiB=%u sample_MiB_per_range=%zu (not DDR channel or rank IDs)\n", gib, bytes >> 20);
    const size_t errors = test(lower, upper);
    const auto after = page_frames(data.get(), pool, page);
    for (auto region : {&lower, &upper}) {
        for (auto ptr : *region) {
            size_t i = (ptr - data.get()) / (page / sizeof(Word));
            if (!std::equal(before.begin() + i, before.begin() + i + stride, after.begin() + i))
                throw std::runtime_error("probe pages moved; discard range comparison");
        }
    }
    fprintf(stderr, "physical placement matched before/after; sampled_errors=%zu\n", errors);
    return errors != 0;
}
} // namespace
