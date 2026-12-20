#pragma once
#include <ggml-cpp.h>

// One snapshot per model. Metadata-only planning and admission use the
// same SDK tensor sizes, scratch estimates and allocation rounding.
struct ScreenPlan {
    ScreenPlan(ggml_backend_t device, ggml_context * weights);
    void layout(ggml_context * state, size_t scratch);
    bool fits() const { return required <= budget; }

    size_t available, budget, weights, state, pool, required;
private:
    ggml_backend_buffer_type_t type;
    size_t extra;
    bool paired;
};

void plan_memory(const char * path, int capacity, int vocab);

// Only for the single-model diagnostic executable built against SDK 0.2.7.
struct ScreenedMemory {
    static constexpr size_t workspace_bytes = 64u << 20;
    void * workspace = nullptr;
    uintptr_t base = 0;
    size_t size = 0;

    ggml_backend_buffer_ptr reserve(ggml_backend_t device, const ScreenPlan & plan, int model_fd);
};
