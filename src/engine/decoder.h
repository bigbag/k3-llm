#pragma once

#include <llama.h>
#include <memory>
#include <span>

struct mtmd_image_tokens;

llama_token greedy(std::span<const float> values);

// Only the host-dispatched CPU library exports this. Never run IME1 with
// the SDK's default stream, even if it advertises an IME1 weight buffer.
extern "C" ggml_backend_buffer_type_t k3_x100_buft() __attribute__((weak));
extern "C" void k3_x100_pack_panels(ggml_tensor * t, const void * src) __attribute__((weak));

// One independent, bidirectional text sequence. Scores are valid until the next call.
class DecisionEncoder {
public:
    DecisionEncoder(const char * path, int capacity, int vocab);
    ~DecisionEncoder();
    std::span<const float> score(std::span<const llama_token> tokens, int column);
    std::span<const float> classify(std::span<const llama_token> tokens, std::span<const int32_t> scopes,
                                    std::span<const int32_t> positions, std::span<const llama_token> labels);
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// One append-only sequence. Output is valid until the next append/reset.
// position() counts KV slots, not the compressed canvas coordinates.
class Decoder {
public:
    enum class Backend { Spacemit, Cpu, Ime1 };
    // A positive reply limit enables greedy packing and hints at key reuse.
    Decoder(const char * path, int capacity, int vocab_size, Backend backend, int reply_limit, bool greedy_chat);
    ~Decoder();
    std::span<const float> append(std::span<const llama_token> tokens, bool emit = true);
    // Restore or save a text checkpoint. Append the returned suffix before decode.
    std::span<const llama_token> prepare_prompt(std::span<const llama_token> tokens, bool cache);
    // Same state and first maximum as greedy(append(tokens)), without
    // materializing all logits on supported output projections.
    llama_token append_greedy(std::span<const llama_token> tokens);
    // Immediately after a single-token append_greedy, recover all scores
    // without advancing the sequence. Only a split head needs another pass.
    std::span<const float> last_logits();
    // The first token is known. Commit it and only the matching draft
    // prefix, returning the next greedy token after the committed rows.
    static constexpr int verify_rows = 4;
    static constexpr int first_draft_vocab = 16384;
    struct Verified { int committed; llama_token next; };
    bool supports_drafts() const;
    bool can_verify() const;
    // Supply one shifted token for each committed hidden row, newest last.
    // Only the shifted inputs advance past. The rest are speculative.
    bool predict(std::span<const llama_token> shifted, int & past, std::span<llama_token, verify_rows - 1> predictions);
    Verified verify(std::span<const llama_token, verify_rows> tokens);
    void append_image(const mtmd_image_tokens * image, std::span<const float> embeddings);
    void profile(std::span<const llama_token> tokens);
    void benchmark_depth(std::span<const llama_token> tokens);
    void reset();
    int position() const;
    size_t scratch_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
