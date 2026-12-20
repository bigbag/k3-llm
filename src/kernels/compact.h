#pragma once
#include <cstdint>
#include <cstring>
#include <riscv_vector.h>

namespace {
// SpacemiT 0.2.7 compact Q6_K: 32 rows by 256 coefficients. The first
// three octets of rows each donate two bits per byte to the fourth.
constexpr size_t tile_bytes = 6784;
// The split layout drops the SDK's 64 padding bytes per tile. Store
// signed high nibbles together, then two bit planes in IME2 lane order.
constexpr size_t compact_high = 576 + 8 * 512, compact_low = 8 * 256;
constexpr size_t direct_bytes = compact_high + compact_low;
static_assert(direct_bytes == 32 * 210 && direct_bytes + 64 == tile_bytes);
template<bool split = false, bool padded = !split>
inline void compact_tile(uint8_t * dst, const uint8_t * src, size_t stride, uint8_t * low = nullptr) {
    for (int row = 0; row < 32; ++row) {
        const auto * block = src + row * stride;
        std::memcpy(dst + 2 * row, block + 208, 2);
        for (int i = 0; i < 16; ++i) dst[64 + i * 32 + row] = block[192 + i];
    }
    if constexpr (padded) std::memset(dst + 576, 0, 64);
    for (int row = 0; row < 8; ++row) {
        for (int g = 0; g < 8; ++g) {
            auto unpack = [&](int bank) {
                const auto * block = src + (row + 8 * bank) * stride;
                auto lo = __riscv_vle8_v_u8m1(block + 64 * (g / 4) + 32 * (g % 2), 32);
                auto hi = __riscv_vle8_v_u8m1(block + 128 + 32 * (g / 4), 32);
                lo = __riscv_vand(__riscv_vsrl(lo, 4 * (g / 2 % 2), 32), 15, 32);
                hi = __riscv_vsll(__riscv_vsrl(hi, 2 * (g % 4), 32), 4, 32);
                return __riscv_vxor(__riscv_vor(lo, hi, 32), 32, 32);
            };
            if constexpr (split) {
                for (int bank = 0; bank < 4; ++bank) {
                    auto x = unpack(bank);
                    auto y = __riscv_vslidedown(x, 16, 32);
                    auto hi = __riscv_vand(__riscv_vsrl(x, 2, 16), 15, 16);
                    auto lo = __riscv_vand(__riscv_vsll(y, 2, 16), 240, 16);
                    int lane = 128 * bank + row * 16;
                    __riscv_vse8(dst + 576 + 512 * g + lane, __riscv_vor(hi, lo, 16), 16);
                    for (int bit = 0; bit < 2; ++bit) {
                        auto mask = low + 256 * g + 128 * bit + lane / 8;
                        __riscv_vsm(mask, __riscv_vmsne(__riscv_vand(x, 1 << bit, 16), 0, 16), 16);
                        __riscv_vsm(mask + 64, __riscv_vmsne(__riscv_vand(y, 1 << bit, 16), 0, 16), 16);
                    }
                }
                continue;
            }
            auto fourth = unpack(3);
            for (int bank = 0; bank < 3; ++bank) {
                auto bits = __riscv_vand(__riscv_vsrl(fourth, 2 * bank, 32), 3, 32);
                auto data = __riscv_vor(__riscv_vsll(unpack(bank), 2, 32), bits, 32);
                auto out = dst + (padded ? 640 : 576) + 768 * g + 128 * bank + row * 16;
                __riscv_vse8(out, __riscv_vlmul_trunc_v_u8m1_u8mf2(data), 16);
                __riscv_vse8(out + 384, __riscv_vlmul_trunc_v_u8m1_u8mf2(__riscv_vslidedown(data, 16, 32)), 16);
            }
        }
    }
}
}
