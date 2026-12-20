#include "vision.h"
#include "gemv.h"
#include <ggml-backend.h>
#include <mtmd-graph.h>
#include <mtmd-helper.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <omp.h>
#include <stdexcept>
#include <string_view>
#include <vector>

// SDK 0.2.7 only selects its cooperative Q8 plan for complete 64-row
// waves. MTMD owns the weights; reuse its packed N32 panels in place.
ggml_tensor * mtmd_graph::build_mm(ggml_tensor * w, ggml_tensor * x) const {
    if (w->type == GGML_TYPE_Q8_0 && w->extra && w->buffer && !w->view_src &&
        ggml_is_matrix(w) && w->ne[1] % 32 == 0 && ggml_is_contiguous(w) &&
        std::string_view(ggml_backend_buffer_name(w->buffer)) == "SPACEMIT" &&
        ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(w->buffer), w) == ggml_nbytes(w)) {
        attach_gemv(w, false);
    }
    return ggml_mul_mat(ctx0, w, x);
}

namespace {
using Clock = std::chrono::steady_clock;

mtmd::input_chunks_ptr tokenize(mtmd_context * ctx, std::span<const VisionPart> parts) {
    struct Input {
        mtmd_input_text text;
        mtmd::bitmap_ptr bitmap;
        mtmd_input_part part;
    };
    std::vector<Input> inputs(parts.size());
    std::vector<const mtmd_input_part *> ordered(parts.size());
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto & part = parts[i];
        auto & input = inputs[i];
        if (part.image.empty()) {
            input.text = {part.text.data(), part.text.size(), false, part.special};
            input.part = {&input.text, nullptr};
        } else {
            if (part.image.find('\0') != std::string::npos) throw std::invalid_argument("invalid image path");
            auto media = mtmd_helper_bitmap_init_from_file(ctx, part.image.c_str(), false, mtmd_helper_init_opt_default());
            mtmd_helper::video_ptr video(media.video_ctx);
            mtmd::bitmap_ptr bitmap(media.bitmap);
            if (!bitmap || video || mtmd_bitmap_is_audio(bitmap.get())) throw std::invalid_argument("expected an image file");
            // MTMD computes the SHA-256 ID from the file bytes, not its path.
            if (!part.cache_image) mtmd_bitmap_set_id(bitmap.get(), nullptr);
            input.bitmap = std::move(bitmap);
            input.part = {nullptr, input.bitmap.get()};
        }
        ordered[i] = &input.part;
    }
    mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    if (mtmd_tokenize_from_parts(ctx, chunks.get(), ordered.data(), ordered.size(), false))
        throw std::invalid_argument("cannot tokenize vision prompt");
    return chunks;
}
} // namespace

struct VisionSession::Impl {
    mtmd::context_ptr ctx;
    size_t width;
    // Per-projector LRU. Retain at most two 1 MiB canvases, never decoder state.
    struct Canvas {
        std::string id;
        std::vector<float> rows;
    } recent, older;

    float * encode(const mtmd_input_chunk * chunk, bool single_canvas) {
        const size_t n = mtmd_input_chunk_get_n_tokens(chunk);
        const size_t elements = n * width;
        const char * id = mtmd_input_chunk_get_id(chunk);
        const bool cache = single_canvas && id && *id && elements <= (1u << 20) / sizeof(float);
        if (cache) {
            if (older.id == id) std::swap(recent, older);
            if (recent.id == id && recent.rows.size() == elements) {
                fprintf(stderr, "image rows=%zu cache=hit\n", n);
                return recent.rows.data();
            }
        }
        const auto start = Clock::now();
        if (mtmd_encode_chunk(ctx.get(), chunk)) throw std::runtime_error("image encoder failed");
        auto data = mtmd_get_output_embd(ctx.get());
        if (!data) throw std::runtime_error("missing image embeddings");
        fprintf(stderr, "image rows=%zu positions=%d encode=%.3fs\n", n, mtmd_input_chunk_get_n_pos(chunk),
                std::chrono::duration<double>(Clock::now() - start).count());
        if (cache) {
            std::swap(recent, older);
            recent.id = id;
            recent.rows.assign(data, data + elements);
        }
        return data;
    }

    Impl(const llama_model * model, const char * projector) {
        if (!model || !projector || !*projector) throw std::invalid_argument("expected a vision model and projector");
        width = llama_model_n_embd_inp(model);
        if (width != 1024) throw std::invalid_argument("expected a 1024-wide vision model");
        auto params = mtmd_context_params_default();
        params.device = ggml_backend_dev_by_name("SPACEMIT0");
        params.use_gpu = params.device != nullptr;
        params.n_threads = omp_get_max_threads();
        params.warmup = false;
        const auto start = Clock::now();
        ctx.reset(mtmd_init_from_file(projector, model, params));
        if (!ctx || !mtmd_support_vision(ctx.get()) || !mtmd_decode_use_mrope(ctx.get()) ||
            mtmd_decode_use_non_causal(ctx.get(), nullptr)) throw std::runtime_error("expected a causal M-RoPE projector");
        fprintf(stderr, "projector load=%.3fs\n", std::chrono::duration<double>(Clock::now() - start).count());
    }
};

VisionSession::VisionSession(const llama_model * model, const char * projector)
    : impl(std::make_unique<Impl>(model, projector)) {}
VisionSession::~VisionSession() = default;

std::span<const float> VisionSession::prompt(Decoder & engine, std::span<const VisionPart> parts,
                                             int capacity, llama_context * reference, llama_pos * next_pos) {
    if (parts.empty()) throw std::invalid_argument("expected a vision prompt");
    if (capacity <= 0) throw std::invalid_argument("context capacity must be positive");
    if (engine.position() != 0) throw std::invalid_argument("expected an empty decoder");
    auto * ctx = impl->ctx.get();
    auto chunks = tokenize(ctx, parts);
    const size_t count = mtmd_input_chunks_size(chunks.get());
    const size_t slots = mtmd_helper_get_n_tokens(chunks.get());
    if (slots >= size_t(capacity)) throw std::invalid_argument("image prompt exceeds context");
    if (!slots || mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks.get(), 0)) != MTMD_INPUT_CHUNK_TYPE_TEXT ||
        mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks.get(), count - 1)) != MTMD_INPUT_CHUNK_TYPE_TEXT)
        throw std::invalid_argument("expected text at the start and end of the vision prompt");

    // Tiled projectors can give multiple chunks the same bitmap ID.
    size_t images = std::count_if(parts.begin(), parts.end(), [](const auto & p) { return !p.image.empty(); });
    size_t canvases = 0;
    for (size_t i = 0; i < count; ++i)
        canvases += mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks.get(), i)) == MTMD_INPUT_CHUNK_TYPE_IMAGE;
    llama_pos pos = 0;
    std::span<const float> output;
    for (size_t i = 0; i < count; ++i) {
        auto chunk = mtmd_input_chunks_get(chunks.get(), i);
        const bool last = i + 1 == count;
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n;
            auto tokens = mtmd_input_chunk_get_tokens_text(chunk, &n);
            output = engine.append({tokens, n}, last);
            if (reference && mtmd_helper_eval_chunk_single(ctx, reference, chunk, pos, 0, 128, last, &pos))
                throw std::runtime_error("reference text prefill failed");
        } else {
            auto image = mtmd_input_chunk_get_tokens_image(chunk);
            if (!image) throw std::runtime_error("expected image tokens");
            const size_t n = mtmd_input_chunk_get_n_tokens(chunk);
            auto data = impl->encode(chunk, images == canvases && !reference);
            // Both decoders must read these rows before the next encode replaces them.
            engine.append_image(image, {data, n * impl->width});
            if (reference && mtmd_helper_decode_image_chunk(ctx, reference, chunk, data, pos, 0, 128,
                                                            &pos, nullptr, nullptr))
                throw std::runtime_error("reference image prefill failed");
        }
    }
    if (output.empty() || size_t(engine.position()) != slots) throw std::runtime_error("incomplete image prompt");
    if (next_pos) *next_pos = reference ? pos : mtmd_helper_get_n_pos(chunks.get());
    return output;
}

std::span<const float> image_prompt(Decoder & engine, const llama_model * model,
                                    const char * projector, const char * path, const char * question,
                                    int capacity, llama_context * reference, llama_pos & next_pos) {
    if (!path || !*path) throw std::invalid_argument("expected an image file");
    if (!question || !*question) throw std::invalid_argument("expected a prompt");
    VisionSession session(model, projector);
    const VisionPart parts[] = {
        {"<|im_start|>user\n", {}, true},
        {{}, path},
        {question, {}},
        {"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", {}, true},
    };
    next_pos = 0;
    return session.prompt(engine, parts, capacity, reference, reference ? &next_pos : nullptr);
}
