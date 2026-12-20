#pragma once
#include <cstddef>
#include <cstdint>
#ifdef __riscv_vector
#include <riscv_vector.h>
#endif

// Only the buffer under test should hold the fault-provoking bit pattern.
// Keep its complement in both the constant table and the live RVV reference
// (which can be saved to DRAM on a context switch).
template<std::size_t N>
struct Pattern {
    std::uint64_t inverse[N];

    consteval Pattern(const std::uint64_t (&words)[N]) {
        for (std::size_t i = 0; i < N; ++i) inverse[i] = ~words[i];
    }
    constexpr std::uint64_t operator[](std::size_t i) const { return ~inverse[i]; }
};

// Two adjacent LFM activation lines that exposed intermittent read errors.
// Preserve alignment and word order: shifting by one word can hide a fault.
alignas(128) inline constexpr Pattern<16> activation_lines({
    0xbeab50803dc5b0b4, 0x3e1c11493ca5011c, 0xbf4474f33edf903e, 0x3e94f2633f1e3310,
    0xbdfae6e33eef2dd5, 0xbe974ea6bf5f80a0, 0x3c2490e43ebba6c2, 0x3d0e5da0be007ac5,
    0x3dbb18c9bedaf4f2, 0xbe985fe9be155c2e, 0x3e223ba93d2adf71, 0x3d1ed718bf6424a3,
    0x3de8bb17be986b17, 0x3e8760adbe9d30ad, 0xbcfdba443ead7294, 0xbe344d80be43c3b2,
});

// A bit sweep over the first activation line exposed failures even on a
// single A100. Repeat this 64-byte line without the second activation line.
alignas(64) inline constexpr Pattern<8> stress_line({
    0xbeabd0803dcdb0b4, 0x3e1c13493ca7011c, 0xbf4674f33ed7903e, 0x3ed0f2633f1e3310,
    0xbddae7e33eef2dd5, 0xde974ea6bf5f80a0, 0x2c6490e43ebba6c2, 0x39065da0be007ac5,
});

// Flipping neighbouring bits of stress_line exposed many more 0->1
// errors on the same pages, including with a single RVV reader.
alignas(64) inline constexpr Pattern<8> coupling_line({
    0xba83d0803dcdf0b4, 0x3e1c53493cf7811c, 0xbfe674f33ed6903e, 0x3ed0f2633f1e3310,
    0xbdc0e7e33eef3dd5, 0xde974ea6bf5e80a0, 0x2c6490e43e1ba6c2, 0x39067da0be00fac5,
});

// Compare the same address phases on scalar and vector readers. These are
// byte offsets within a 512-byte block, not physical DDR channel numbers.
struct ReadErrors {
    using Word = std::uint64_t;
    std::size_t count = 0, low = 0, first_index = 0;
    Word first_xor = 0, set_bits = 0, cleared_bits = 0;

    void record(std::size_t index, Word expected, Word actual) {
        const Word diff = expected ^ actual;
        if (!diff) return;
        if (!count) {
            first_index = index;
            first_xor = diff;
        }
        ++count;
        low += (index * sizeof(Word) & 256) == 0;
        set_bits |= diff & actual;
        cleared_bits |= diff & expected;
    }

#ifdef __riscv_vector
    // A long-lived RVV reference can itself change under load. Check the
    // actual comparison lane against the original line before assigning
    // the fault to a data address. A disagreement invalidates the scan.
    // A call per vector throttles the reader and masks load-dependent errors.
    template<std::size_t lanes, class Vector, std::size_t N>
    [[gnu::always_inline]] bool compare(std::size_t index, Vector x, Vector inverse, const Pattern<N> & line,
                                        Word * bad_words = nullptr) {
        auto inverted = __riscv_vnot(x, lanes);
        auto first = __riscv_vfirst(__riscv_vmsne(inverted, inverse, lanes), lanes);
        if (first < 0) return true;
        alignas(128) Word diff[lanes];
        __riscv_vse64(diff, __riscv_vxor(inverted, inverse, lanes), lanes);
        asm volatile("" ::: "memory");
        for (std::size_t j = first; j < lanes; ++j) {
            if (!diff[j]) continue;
            Word expected = line[j % N];
            if (__riscv_vmv_x(__riscv_vslidedown(inverse, j, lanes)) != ~expected) return false;
            record(index + j, expected, expected ^ diff[j]);
            if (bad_words) bad_words[(index + j) / 64] |= Word(1) << ((index + j) % 64);
        }
        return true;
    }
#endif

    void merge(const ReadErrors & other) {
        if (!count) {
            first_index = other.first_index;
            first_xor = other.first_xor;
        }
        count += other.count;
        low += other.low;
        set_bits |= other.set_bits;
        cleared_bits |= other.cleared_bits;
    }
};
