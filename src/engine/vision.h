#pragma once
#include "decoder.h"
#include <string>

struct VisionPart {
    std::string text;
    std::string image;
    bool special = false;
    bool cache_image = false;
};

class VisionSession {
public:
    // The model must outlive the session.
    VisionSession(const llama_model * model, const char * projector);
    ~VisionSession();

    // Use an empty decoder and, if supplied, an empty reference context.
    // next_pos reports the M-RoPE position after the prompt, not the KV slot count.
    std::span<const float> prompt(Decoder & engine, std::span<const VisionPart> parts,
                                  int capacity, llama_context * reference = nullptr,
                                  llama_pos * next_pos = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// With a reference context, replay exactly the same visual embeddings in llama.
std::span<const float> image_prompt(Decoder & engine, const llama_model * model,
                                    const char * projector, const char * path, const char * question,
                                    int capacity, llama_context * reference, llama_pos & next_pos);
