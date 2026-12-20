#pragma once
#include <llama-cpp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <riscv_vector.h>
#include <span>
#include <stdexcept>

namespace sampling {
constexpr size_t window = 64, k = 50;

inline llama_sampler_ptr make_chain(int vocab) {
    llama_sampler_ptr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_penalties(vocab, window, 1.1f, 0, 0));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_top_k(k));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_temp(0.1f));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_dist(42));
    return chain;
}

inline size_t filter(std::span<const float> logits, llama_token_data * candidates) {
    constexpr size_t prefix = 1024;
    static_assert(k + window <= prefix);
    size_t count = std::min(prefix, logits.size());
    float scores[prefix];
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(logits[i])) throw std::runtime_error("non-finite sampling logits");
        scores[i] = logits[i];
        candidates[i] = {llama_token(i), logits[i], 0};
    }
    if (count == logits.size()) return count;
    // At most window distinct scores can fall, and none can increase.
    // Even after penalties, the prefix alone supplies k scores >= cutoff.
    // Keep the prefix intact and preserve order and ties for SDK partial_sort.
    auto cutoff = scores + k + window - 1;
    std::nth_element(scores, cutoff, scores + prefix, std::greater<float>());
    for (size_t i = prefix; i < logits.size(); ) {
        const size_t vl = __riscv_vsetvl_e32m4(std::min<size_t>(32, logits.size() - i));
        auto values = __riscv_vle32_v_f32m4(logits.data() + i, vl);
        auto bits = __riscv_vreinterpret_v_f32m4_u32m4(values);
        if (__riscv_vfirst(__riscv_vmsgeu(__riscv_vsll(bits, 1, vl), 0xff000000u, vl), vl) >= 0)
            throw std::runtime_error("non-finite sampling logits");
        auto keep = __riscv_vmfge(values, *cutoff, vl);
        size_t hits = __riscv_vcpop(keep, vl);
        if (hits) {
            uint32_t lanes[32];
            auto indices = __riscv_vcompress(__riscv_vid_v_u32m4(vl), keep, vl);
            __riscv_vse32(lanes, indices, hits);
            for (size_t j = 0; j < hits; ++j) {
                size_t id = i + lanes[j];
                candidates[count++] = {llama_token(id), logits[id], 0};
            }
        }
        i += vl;
    }
    return count;
}
} // namespace sampling
