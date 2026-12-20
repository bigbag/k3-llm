#include "vision.h"
#include "gemv.h"
#include <ggml-backend.h>
#include <mtmd-graph.h>
#include <mtmd-helper.h>
#include <chrono>
#include <cstdio>
#include <omp.h>
#include <stdexcept>
#include <string_view>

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

std::span<const float> image_prompt(Decoder & engine, const llama_model * model,
                                    const char * projector, const char * path, const char * question,
                                    int capacity, llama_context * reference, llama_pos & next_pos) {
    using std::runtime_error;
    using Clock = std::chrono::steady_clock;
    const int width = llama_model_n_embd_inp(model);
    if (width != 1024 || !*question) throw runtime_error("expected a 1024-wide vision model and a prompt");
    auto params = mtmd_context_params_default();
    params.device = ggml_backend_dev_by_name("SPACEMIT0");
    params.use_gpu = params.device != nullptr;
    params.n_threads = omp_get_max_threads();
    params.warmup = false;
    auto start = Clock::now();
    mtmd::context_ptr ctx(mtmd_init_from_file(projector, model, params));
    if (!ctx || !mtmd_support_vision(ctx.get()) || !mtmd_decode_use_mrope(ctx.get()) ||
        mtmd_decode_use_non_causal(ctx.get(), nullptr)) throw runtime_error("expected a causal M-RoPE projector");
    fprintf(stderr, "projector load=%.3fs\n", std::chrono::duration<double>(Clock::now() - start).count());
    auto media = mtmd_helper_bitmap_init_from_file(ctx.get(), path, false, mtmd_helper_init_opt_default());
    mtmd_helper::video_ptr video(media.video_ctx);
    mtmd::bitmap_ptr bitmap(media.bitmap);
    if (!bitmap || video || mtmd_bitmap_is_audio(bitmap.get())) throw runtime_error("expected an image file");
    auto part = [](std::string_view text, bool special) {
        return mtmd_input_text{text.data(), text.size(), false, special};
    };
    auto user = part("<|im_start|>user\n", true);
    auto prompt = part(question, false);
    auto assistant = part("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
    mtmd_input_part prefix{&user, nullptr}, picture{nullptr, bitmap.get()}, body{&prompt, nullptr}, suffix{&assistant, nullptr};
    const mtmd_input_part * parts[] = {&prefix, &picture, &body, &suffix};
    mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    if (mtmd_tokenize_from_parts(ctx.get(), chunks.get(), parts, 4, false)) throw runtime_error("cannot tokenize image");
    const size_t count = mtmd_input_chunks_size(chunks.get());
    const size_t slots = mtmd_helper_get_n_tokens(chunks.get());
    if (slots >= size_t(capacity)) throw runtime_error("image prompt exceeds context");
    next_pos = 0;
    std::span<const float> output;
    size_t images = 0;
    for (size_t i = 0; i < count; ++i) {
        auto chunk = mtmd_input_chunks_get(chunks.get(), i);
        const bool last = i + 1 == count;
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n;
            auto tokens = mtmd_input_chunk_get_tokens_text(chunk, &n);
            output = engine.append({tokens, n}, last);
            if (reference && mtmd_helper_eval_chunk_single(ctx.get(), reference, chunk, next_pos, 0, 128, last, &next_pos))
                throw runtime_error("reference text prefill failed");
        } else {
            auto image = mtmd_input_chunk_get_tokens_image(chunk);
            if (!image || last) throw runtime_error("expected a canvas followed by text");
            start = Clock::now();
            if (mtmd_encode_chunk(ctx.get(), chunk)) throw runtime_error("image encoder failed");
            const size_t n = mtmd_input_chunk_get_n_tokens(chunk);
            auto data = mtmd_get_output_embd(ctx.get());
            if (!data) throw runtime_error("missing image embeddings");
            fprintf(stderr, "image rows=%zu positions=%d encode=%.3fs\n", n, mtmd_input_chunk_get_n_pos(chunk),
                    std::chrono::duration<double>(Clock::now() - start).count());
            engine.append_image(image, {data, n * width});
            if (reference && mtmd_helper_decode_image_chunk(ctx.get(), reference, chunk, data, next_pos, 0, 128,
                                                            &next_pos, nullptr, nullptr))
                throw runtime_error("reference image prefill failed");
            ++images;
        }
    }
    if (!images || output.empty() || size_t(engine.position()) != slots) throw runtime_error("incomplete image prompt");
    return output;
}
