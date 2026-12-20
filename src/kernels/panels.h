#pragma once
#include "gemv.h"
#include <riscv_vector.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>

namespace {
// The two K32 groups sharing a GGUF byte go to adjacent N32 panels.
// Q4_K keeps SDK Q41 order. Q5_K keeps the SDK scales and zero points
// but stores masks and nibbles in IME2 register order, as in Q5_0.
// Q4_K expert banks instead group eight scale-first panels followed by
// one K256 zero-point plane. They also round both operands to FP16.
template<bool five, bool experts = false>
void pack_affine(uint8_t * dst, const uint8_t * src, int width, int rows, _Float16 * residual = nullptr) {
    static_assert(!five || !experts);
    constexpr int panel = five ? 736 : experts ? 576 : 608;
    const int blocks = width / 256;
    for (int n = 0; n < rows; n += 32) {
        for (int b = 0; b < blocks; ++b) {
            for (int r = 0; r < 32; ++r) {
                auto q = src + ((n + r) * blocks + b) * (five ? 176 : 144);
                _Float16 d[2];
                std::memcpy(d, q, 4);
                auto s = q + 4;
                for (int j = 0; j < 8; ++j) {
                    int sc = j < 4 ? s[j] & 63 : (s[j+4] & 15) | ((s[j-4] >> 6) << 4);
                    int mn = j < 4 ? s[j+4] & 63 : (s[j+4] >> 4) | ((s[j] >> 6) << 4);
                    auto out = dst + j * panel;
                    float product = float(d[0]) * sc;
                    _Float16 scale = static_cast<_Float16>(product);
                    std::memcpy(out + (five || experts ? 0 : 544) + r * 2, &scale, 2);
                    float m = float(d[1]) * mn;
                    // SDK Q51 divides in FP32 with nearbyint. Q41 first rounds
                    // the divisor to FP16, then rounds ties away from zero.
                    if constexpr (experts) {
                        float zp = std::nearbyint(float(static_cast<_Float16>(m)) / float(scale));
                        dst[8 * panel + j * 32 + r] = uint8_t(std::min(15.f, std::max(0.f, zp)));
                    } else if constexpr (five) {
                        float zp = std::nearbyint(m / product);
                        out[64 + r] = uint8_t(std::min(31.f, std::max(0.f, zp)));
                    } else {
                        float zp = scale == 0 ? 0 : m / float(scale);
                        unsigned val;
                        asm("fcvt.wu.s %0,%1,rmm" : "=r"(val) : "f"(std::fmax(zp, 0.f)));
                        out[512 + r] = std::min(val, 255u);
                        // Preserve the discarded constant for all 32 coefficients.
                        if (residual) residual[n * (width / 32) + (8*b + j)*32 + r] =
                            static_cast<_Float16>(float(scale) * out[512 + r] - m);
                    }
                }
                if constexpr (five) {
                    // Each N8 bank contains eight low K16s, then eight high K16s.
                    auto high = __riscv_vle8_v_u8m1(q + 16, 32);
                    for (int j = 0; j < 8; ++j) {
                        auto bits = __riscv_vmsne(__riscv_vand(high, 1u << j, 32), 0, 32);
                        auto raw = __riscv_vreinterpret_v_b8_u8m1(bits);
                        uint32_t v = __riscv_vmv_x(__riscv_vreinterpret_v_u8m1_u32m1(raw));
                        auto mask = dst + j * panel + 96 + r/8 * 32 + r%8 * 2;
                        std::memcpy(mask, &v, 2);
                        std::memcpy(mask + 16, reinterpret_cast<const uint8_t *>(&v) + 2, 2);
                    }
                    // Pair rows 16 apart so a nibble split yields all eight registers.
                    if (r >= 16) continue;
                    for (int j = 0; j < 4; ++j) {
                        auto p = q + 48 + j*32;
                        auto a = __riscv_vle8_v_u8m1(p, 32);
                        auto b16 = __riscv_vle8_v_u8m1(p + 16 * blocks * 176, 32);
                        auto store = [](uint8_t * out, vuint8m1_t v) {
                            __riscv_vse8(out, v, 16);
                            __riscv_vse8(out + 128, __riscv_vslidedown(v, 16, 16), 16);
                        };
                        auto out = dst + 2*j*panel + 224 + r/8 * 256 + r%8 * 16;
                        store(out, __riscv_vor(__riscv_vand(a, 15, 32), __riscv_vsll(b16, 4, 32), 32));
                        store(out + panel, __riscv_vor(__riscv_vsrl(a, 4, 32), __riscv_vand(b16, 240, 32), 32));
                    }
                } else {
                    for (int j = 0; j < 4; ++j) {
                        auto pair = __riscv_vreinterpret_v_u8m1_u16m1(__riscv_vle8_v_u8m1(q + 16 + j*32, 32));
                        auto lo = __riscv_vnsrl_wx_u8mf2(pair, 0, 16);
                        auto hi = __riscv_vnsrl_wx_u8mf2(pair, 8, 16);
                        auto out = dst + 2*j*panel + (experts ? 64 : 0) + r*16;
                        __riscv_vse8(out, __riscv_vor(__riscv_vand(lo, 15, 16), __riscv_vsll(hi, 4, 16), 16), 16);
                        __riscv_vse8(out + panel, __riscv_vor(__riscv_vsrl(lo, 4, 16), __riscv_vand(hi, 240, 16), 16), 16);
                    }
                }
            }
            dst += 8 * panel + (experts ? 256 : 0);
        }
    }
}

// Q5_0 N32: 64 B scales, 512 B nibbles, 128 B sign mask. Pair rows
// 16 apart so splitting low/high nibbles gives the same eight K16
// registers as Q8_0. A clear GGUF high bit means subtract 16.
void pack_q5_0(uint8_t * dst, const uint8_t * src, int width, int rows) {
    const int blocks = width / 32;
    for (int n = 0; n < rows; n += 32) {
        for (int b = 0; b < blocks; ++b) {
            for (int r = 0; r < 16; ++r) {
                auto a = src + ((n + r) * blocks + b) * 22;
                auto b16 = a + 16 * blocks * 22;
                auto load = [&](const uint8_t * q, int row) {
                    std::memcpy(dst + 2 * row, q, 2);
                    // Each N8 bank has all eight low K16s, then all
                    // eight high K16s. Mask bits follow register order.
                    auto mask = dst + 576 + row/8 * 32 + row%8 * 2;
                    for (int h = 0; h < 2; ++h) {
                        mask[16*h] = ~q[2 + 2*h];
                        mask[16*h + 1] = ~q[3 + 2*h];
                    }
                    return __riscv_vle8_v_u8mf2(q + 6, 16);
                };
                auto lo = load(a, r), hi = load(b16, r + 16);
                auto out = dst + 64 + r/8 * 256 + r%8 * 16;
                __riscv_vse8(out, __riscv_vor(__riscv_vand(lo, 15, 16), __riscv_vsll(hi, 4, 16), 16), 16);
                __riscv_vse8(out + 128, __riscv_vor(__riscv_vsrl(lo, 4, 16), __riscv_vand(hi, 240, 16), 16), 16);
            }
            dst += 704;
        }
    }
}

// Pack each nibble plane across two IME2 banks. Only the high plane
// carries the scales; the low plane is read for exact refinement.
void split_panel(uint8_t * high, uint8_t * low, const uint8_t * src) {
    std::memcpy(high, src, 64);
    src += 64;
    for (int i = 0; i < 512; ) {
        size_t vl = __riscv_vsetvl_e8m4(512 - i);
        auto x = __riscv_vle8_v_u8m4(src + i, vl);
        auto y = __riscv_vle8_v_u8m4(src + 512 + i, vl);
        __riscv_vse8(high + 64 + i, __riscv_vor(__riscv_vsrl(x, 4, vl), __riscv_vand(y, 240, vl), vl), vl);
        __riscv_vse8(low + i, __riscv_vor(__riscv_vand(x, 15, vl), __riscv_vsll(y, 4, vl), vl), vl);
        i += vl;
    }
}

template<bool split = false>
void pack_dense(uint8_t * dst, const uint8_t * src, int width, int rows, uint8_t * low = nullptr) {
    const int blocks = width / 32;
    for (int n = 0; n < rows; n += 32) {
        for (int b = 0; b < blocks; ++b) {
            alignas(128) uint8_t tile[1088];
            auto dense = split ? tile : dst;
            for (int r = 0; r < 32; ++r) {
                auto q = src + ((n + r) * blocks + b) * 34;
                std::memcpy(dense + r * 2, q, 2);
                auto out = dense + 64 + r/8 * 256 + r%8 * 16;
                __riscv_vse8(out, __riscv_vle8_v_u8mf2(q + 2, 16), 16);
                __riscv_vse8(out + 128, __riscv_vle8_v_u8mf2(q + 18, 16), 16);
            }
            if constexpr (split) {
                split_panel(dst, low, tile);
                dst += head_high;
                low += head_low;
            } else dst += 1088;
        }
    }
}

// Reproduce the SDK's two FP32 scale divisions before narrowing the scale
// to FP16. Each IME2 register holds the same 16 columns of eight rows.
template<bool split = false>
void pack_q6(uint8_t * dst, const uint8_t * src, int width, int rows, uint8_t * low = nullptr) {
    constexpr int panel = 32 * 34;
    const int blocks = width / 256;
    for (int n = 0; n < rows; n += 32) {
        const int valid = std::min(32, rows - n);
        // SDK padding is all zero, unlike an actual zero-scale Q6 block.
        for (int b = 0; b < blocks; ++b) {
            alignas(128) uint8_t tile[8 * panel];
            auto dense = split ? tile : dst;
            if (valid < 32) std::memset(dense, 0, 8 * panel);
            for (int r = 0; r < valid; ++r) {
                const auto * q = src + ((n + r) * blocks + b) * 210;
                _Float16 hd;
                std::memcpy(&hd, q + 208, 2);
                float d = hd;
                for (int g = 0; g < 8; ++g) {
                    auto lo = __riscv_vle8_v_u8m1(q + 64 * (g / 4) + 32 * (g % 2), 32);
                    auto hi = __riscv_vle8_v_u8m1(q + 128 + 32 * (g / 4), 32);
                    lo = __riscv_vand(__riscv_vsrl(lo, 4 * (g / 2 % 2), 32), 15, 32);
                    hi = __riscv_vand(__riscv_vsll(__riscv_vsrl(hi, 2 * (g % 4), 32), 4, 32), 48, 32);
                    auto x = __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vsub(__riscv_vor(lo, hi, 32), 32, 32));
                    auto half = [&](vint8m1_t v) {
                        return __riscv_vfcvt_f(__riscv_vsext_vf4_i32m2(__riscv_vlmul_trunc_v_i8m1_i8mf2(v), 16), 16);
                    };
                    auto x0 = half(x), x1 = half(__riscv_vslidedown(x, 16, 32));
                    const auto * scales = reinterpret_cast<const int8_t *>(q + 192 + 2 * g);
                    float s0 = d * scales[0], s1 = d * scales[1];
                    auto peaks = __riscv_vfmax(__riscv_vfabs(__riscv_vfmul(x0, s0, 16), 16),
                                               __riscv_vfabs(__riscv_vfmul(x1, s1, 16), 16), 16);
                    auto zero = __riscv_vfmv_s_f_f32m1(0, 1);
                    float step = __riscv_vfmv_f(__riscv_vfredmax(peaks, zero, 16)) / 127.0f;
                    auto out = dense + g * panel;
                    _Float16 scale = static_cast<_Float16>(step);
                    std::memcpy(out + 2 * r, &scale, 2);
                    auto bytes = reinterpret_cast<int8_t *>(out + 64 + r/8 * 256 + r%8 * 16);
                    if (step == 0) {
                        // The SDK's RISC-V NaN-to-int conversion leaves 0xff
                        // in both halves of a zero block. Avoid dividing by zero.
                        std::memset(bytes, 0xff, 16);
                        std::memset(bytes + 128, 0xff, 16);
                        continue;
                    }
                    auto store = [&](int8_t * p, vfloat32m2_t values, float s) {
                        auto y = __riscv_vfncvt_x_f_w_i16m1(__riscv_vfmul(values, s / step, 16), 16);
                        __riscv_vse8(p, __riscv_vncvt_x_x_w_i8mf2(y, 16), 16);
                    };
                    store(bytes, x0, s0);
                    store(bytes + 128, x1, s1);
                }
            }
            if constexpr (split) {
                for (int g = 0; g < 8; ++g) {
                    split_panel(dst, low, tile + g * panel);
                    dst += head_high;
                    low += head_low;
                }
            } else dst += 8 * panel;
        }
    }
}
}
