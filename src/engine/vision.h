#pragma once
#include "decoder.h"

// With a reference context, replay exactly the same visual embeddings in llama.
std::span<const float> image_prompt(Decoder & engine, const llama_model * model,
                                    const char * projector, const char * path, const char * question,
                                    int capacity, llama_context * reference, llama_pos & next_pos);
