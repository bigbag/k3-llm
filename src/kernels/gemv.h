#pragma once
#include <ggml.h>

// Only after validating the SDK's N32 Q41, Q5, dense Q8 or compact Q6 layout.
void attach_gemv(ggml_tensor * weight, bool compact);
ggml_tensor * correct_q41(ggml_context * c, ggml_tensor * residual, ggml_tensor * x, ggml_tensor * product,
                           ggml_tensor *& sums);

// Q6_K and Q8_0 heads. The reduced output contains one exact
// maximum and its token ID per A100 reader.
constexpr int head_readers = 6;
constexpr int head_high = 64 + 512, head_low = 512;
static_assert(head_high + head_low == 32 * 34);
void attach_split_head(ggml_tensor * weight, bool compact);
ggml_tensor * project_candidates(ggml_context * c, ggml_tensor * weight, ggml_tensor * x, ggml_tensor * draft);

// Only split-KV geometries can give a worker exclusive ownership of
// complete key tiles. Other ratios follow the SDK's head ranges.
inline bool decode_gqa(int dim, int heads, int kv, bool gated) {
    if (gated) return dim == 256 && kv >= 2 && heads == 4 * kv;
    return (dim == 64 || dim == 128) && (heads == 2 * kv || heads == 4 * kv || heads == 8 * kv);
}

// For commit-only batches the FP32 input is V instead of Q.
ggml_tensor * ring_attention(ggml_context * c, ggml_tensor * storage, ggml_tensor * input,
                             ggml_tensor * k, ggml_tensor * v, ggml_tensor * slots,
                             ggml_tensor * gate, ggml_tensor * prefix, ggml_tensor * frontier, int capacity,
                             bool commit_only = false, bool verify = false);

// Returns null for projections not handled by the fused A100 decoder.
ggml_tensor * project_swiglu(ggml_context * c, ggml_tensor * gate, ggml_tensor * up, ggml_tensor * x,
                             ggml_tensor * gate_delta, ggml_tensor * up_delta);
ggml_tensor * project_gqa(ggml_context * c, ggml_tensor * weight, ggml_tensor * query,
                          ggml_tensor * keys, ggml_tensor * values, ggml_tensor * slots,
                          ggml_tensor * gate, ggml_tensor * packed, ggml_tensor * residual);
