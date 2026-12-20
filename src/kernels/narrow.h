#pragma once
#include <ggml.h>

// Override the SDK's lossy 32-row Q41 trait before uploading Q4_K weights.
void attach_narrow(ggml_tensor * weight);

// N16 has no SDK panel allocation. Keep the original logical shape over
// private storage and pack directly from canonical GGUF rows.
ggml_tensor * narrow_gate(ggml_context * ctx, const ggml_tensor * source);
void pack_gate(ggml_tensor * weight, const void * source);
