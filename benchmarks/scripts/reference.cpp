#include "decoder.h"
#include "kv8.h"
#include "sampling.h"
#include "vision.h"
#include <mtmd-helper.h>
#include <llama-cpp.h>
#include <ggml-backend.h>
#include <server-decision.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <type_traits>
#include <vector>

// Exported in the pinned SDK's llama-ext.h, not its public llama.h.
bool llama_batch_ext_set_attn_scope(llama_batch_ext *, int32_t, int32_t);

llama_token greedy(std::span<const float> logits) {
    if (logits.empty() || !std::all_of(logits.begin(), logits.end(), [](float v) {return std::isfinite(v);})) throw std::runtime_error("invalid logits");
    return std::max_element(logits.begin(), logits.end()) - logits.begin();
}
namespace {
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<llama_token>;
using Input = std::span<const llama_token>;
using Output = std::span<const float>;
using std::runtime_error;
using std::string;

double elapsed(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }
int number(const char * text) {
    int n;
    const char * end = text + std::char_traits<char>::length(text);
    auto result = std::from_chars(text, end, n);
    if (result.ec != std::errc{} || result.ptr != end || n < 1 || n > 262144) throw runtime_error("expected integer 1..262144");
    return n;
}

enum class Load { Vocab, Metadata, Reference };

llama_model_ptr load(const char * path, Load mode) {
    auto p = llama_model_default_params();
    ggml_backend_dev_t devices[] = {ggml_backend_dev_by_name("SPACEMIT0"), nullptr};
    if (!devices[0]) throw runtime_error("SPACEMIT0 not registered");
    p.devices = devices;
    p.use_extra_bufts = true;
    p.n_gpu_layers = mode == Load::Reference ? 99 : 0;
    p.load_mode = LLAMA_LOAD_MODE_NONE;
    p.vocab_only = mode == Load::Vocab;
    p.no_alloc = mode == Load::Metadata;
    llama_model_ptr m(llama_model_load_from_file(path, p));
    if (!m) throw runtime_error("could not load model");
    return m;
}

// Only the baseline and differential check use llama's decoder.
struct Reference {
    llama_model_ptr model;
    llama_context_ptr ctx;
    llama_batch_ext_ptr batch;
    int used = 0;
    Reference(const char * path, int capacity) : model(load(path, Load::Reference)) {
        auto p = llama_context_default_params();
        p.op_offload = p.offload_kqv = true;
        p.n_ctx = capacity;
        p.n_batch = 512;
        p.n_ubatch = 128;
        if (std::getenv("K3_SWA_RING")) p.swa_full = false;
        p.n_seq_max = 1;
        p.n_threads = p.n_threads_batch = omp_get_max_threads();
        p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        ctx.reset(llama_init_from_model(model.get(), p));
        if (!ctx) throw runtime_error("could not initialize reference");
        batch.reset(llama_batch_ext_init(ctx.get()));
        if (!batch) throw runtime_error("could not initialize batch");
    }
    void reset() {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        used = 0;
    }
    Output append(Input ids) {
        while (!ids.empty()) {
            int n = std::min<int>(ids.size(), 512);
            llama_batch_ext_clear(batch.get());
            for (int i = 0; i < n; ++i) {
                int pos = used + i;
                if (llama_batch_ext_add_token(batch.get(), 0, ids[i]) != i || !llama_batch_ext_set_pos(batch.get(), i, &pos))
                    throw runtime_error("bad batch");
            }
            if (!llama_batch_ext_set_output_logits(batch.get(), n - 1, true) ||
                llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) throw runtime_error("reference failed");
            used += n;
            ids = ids.subspan(n);
        }
        return logits();
    }
    llama_token append_greedy(Input ids) { return greedy(append(ids)); }
    Output logits() const {
        auto data = llama_get_logits_ith(ctx.get(), -1);
        if (!data) throw runtime_error("no reference logits");
        return {data, size_t(llama_vocab_n_tokens(llama_model_get_vocab(model.get())))};
    }
};

Tokens tokenize(const llama_vocab * vocab, const string & s, bool special = false) {
    Tokens ids(s.size() + 1);
    int n = llama_tokenize(vocab, s.data(), s.size(), ids.data(), ids.size(), false, special);
    if (n < 0) throw runtime_error("tokenization failed");
    ids.resize(n);
    return ids;
}

struct ReplyText {
    char piece[1024 + 3];
    int held = 0;

    void emit(const llama_vocab * vocab, llama_token token) {
        int n = llama_token_to_piece(vocab, token, piece + held, 1024, 0, false);
        if (n < 0) throw runtime_error("token piece too long");
        if (!n) return;
        n += held;
        int start = n - 1;
        while (start > 0 && n - start < 4 && (piece[start] & 0xc0) == 0x80) --start;
        const int length = std::countl_one(static_cast<unsigned char>(piece[start]));
        held = length <= 4 && length > n - start ? n - start : 0;
        if (n > held) std::cout.write(piece, n - held).flush();
        if (held) std::memmove(piece, piece + n - held, held);
    }

    void finish() {
        held = 0;
        std::cout << std::endl;
    }
};

Tokens sample(const llama_vocab * vocab) {
    string text;
    for (int i = 1; i <= 32; ++i) text += "Report " + std::to_string(i) + ": the local sensor is working normally.\n";
    auto ids = tokenize(vocab, text);
    if (ids.size() < 272) throw runtime_error("insufficient sample");
    return ids;
}

template<class Engine>
void benchmark(Engine & engine, Input ids) {
    constexpr int repeats = 3, decode = 16;
    const int n = ids.size() - decode;
    double pp = 0, tg = 0;
    std::vector<float> warmup;
    int drift = 0;
    for (int i = 0; i <= repeats; ++i) {
        engine.reset();
        auto start = Clock::now();
        auto out = engine.append(ids.first(n));
        double prefill = elapsed(start);
        start = Clock::now();
        for (int j = 0; j < decode; ++j) out = engine.append(ids.subspan(n + j, 1));
        double generation = elapsed(start);
        if (i) { pp += prefill; tg += generation; }
        const auto next = greedy(out);
        // Same forced tokens on every run. Compare outside the timing window;
        // the next append invalidates the engine's output span.
        if (!i) warmup.assign(out.begin(), out.end());
        else if (out.size() != warmup.size() || std::memcmp(out.data(), warmup.data(), out.size_bytes())) ++drift;
        fprintf(stderr, "run=%d pp%d=%.2f tg16=%.2f next=%d\n", i, n, n / prefill, decode / generation, next);
    }
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    printf("pp%d=%.2f tg16=%.2f peak_KiB=%ld replay_drift=%d/%d\n",
           n, n * repeats / pp, decode * repeats / tg, ru.ru_maxrss, drift, repeats);
    if (drift) throw runtime_error("final logits changed on replay; discard timings and check board memory");
}

void benchmark_prompts(Reference & engine, const llama_vocab * vocab) {
    auto ids = sample(vocab);
    for (int n : {128, 256}) {
        auto input = Input(ids).first(n + 16);
        benchmark(engine, input);
    }
}

// Only for differential checks. SDK 0.2.7 implements right padding only.
// Repair the SDK graph from its unpadded input, independently of the native graph.
bool repair_pad(ggml_tensor * t, bool ask, void *) {
    if (t->op != GGML_OP_PAD || (!t->op_params[0] && !t->op_params[2])) return false;
    if (ask) return true;
    auto src = t->src[0];
    auto dest = static_cast<char *>(t->data);
    size_t row = t->nb[1], bytes = ggml_nbytes(src);
    if (t->op_params[0] == 6 && t->ne[0] == src->ne[0] + 6 && ggml_is_matrix(t) &&
        ggml_is_contiguous(src) && ggml_is_contiguous(t) && t->ne[1] == src->ne[1]) {
        for (int i = 0; i < t->ne[1]; ++i) {
            auto dst = dest + i*row;
            std::memset(dst, 0, row - src->nb[1]);
            std::memcpy(dst + row - src->nb[1], static_cast<char *>(src->data) + i*src->nb[1], src->nb[1]);
        }
        return true;
    }
    if (t->op_params[2] != 1 || t->op_params[3] != 1 || !ggml_is_matrix(t) ||
        !ggml_is_contiguous(src) || !ggml_is_contiguous(t) || ggml_nbytes(t) != bytes + 2*row)
        return false;
    std::memset(dest, 0, row);
    std::memcpy(dest + row, src->data, bytes);
    std::memset(dest + row + bytes, 0, row);
    return true;
}

struct EncoderReference {
    llama_model_ptr model;
    llama_context_ptr ctx;
    llama_batch_ext_ptr batch;
    std::vector<float> output;

    EncoderReference(const char * path, int capacity, bool packed)
        : model(load(path, Load::Reference)) {
        auto p = llama_context_default_params();
        p.n_ctx = p.n_batch = p.n_ubatch = std::min(capacity, 16384);
        p.n_threads = p.n_threads_batch = omp_get_max_threads();
        p.embeddings = !packed;
        if (packed) p.n_outputs_max = COMMON_DECISION_LFM3_D1_SET_SIZE;
        else p.pooling_type = LLAMA_POOLING_TYPE_NONE;
        p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        p.op_offload = p.offload_kqv = true;
        p.cb_eval = repair_pad;
        ctx.reset(llama_init_from_model(model.get(), p));
        if (!ctx) throw runtime_error("could not initialize reference encoder");
        batch.reset(llama_batch_ext_init(ctx.get()));
        if (!batch) throw runtime_error("could not initialize encoder batch");
    }
    Output classify(Input ids, std::span<const int32_t> scopes, std::span<const int32_t> positions) {
        llama_batch_ext_clear(batch.get());
        size_t row = 0;
        for (int i = 0; i < int(ids.size()); ++i) {
            bool emit = row < positions.size() && positions[row] == i;
            if (llama_batch_ext_add_token(batch.get(), 0, ids[i]) != i ||
                !llama_batch_ext_set_pos(batch.get(), i, &i) ||
                !llama_batch_ext_set_attn_scope(batch.get(), i, scopes[i]) ||
                !llama_batch_ext_set_output_logits(batch.get(), i, emit))
                throw runtime_error("bad packed encoder batch");
            row += emit;
        }
        if (row != positions.size() || llama_process(ctx.get(), LLAMA_PROCESS_TYPE_ENCODE, batch.get()))
            throw runtime_error("reference classification failed");
        auto logits = llama_get_logits(ctx.get());
        if (!logits) throw runtime_error("no reference logits");
        return {logits, row * llama_vocab_n_tokens(llama_model_get_vocab(model.get()))};
    }
    Output score(Input ids, int column) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < int(ids.size()); ++i) {
            if (llama_batch_ext_add_token(batch.get(), 0, ids[i]) != i ||
                !llama_batch_ext_set_pos(batch.get(), i, &i) ||
                !llama_batch_ext_set_output_embd(batch.get(), i, true))
                throw runtime_error("bad encoder batch");
        }
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_ENCODE, batch.get()))
            throw runtime_error("reference encoder failed");
        output.resize(ids.size());
        for (int i = 0; i < int(ids.size()); ++i) {
            auto row = llama_get_embeddings_ith(ctx.get(), i);
            if (!row) throw runtime_error("no reference scores");
            output[i] = row[column];
        }
        return output;
    }
};

float label_score(const auto & head, size_t group, size_t & cursor, Output logits) {
    float best = -INFINITY;
    const int count = head.label_groups.empty() ? 1 : head.label_groups.at(group);
    for (int j = 0; j < count; ++j) {
        auto id = head.labels.at(cursor++);
        if (size_t(id) >= logits.size() || !std::isfinite(logits[id])) throw runtime_error("invalid decision logit");
        best = std::max(best, logits[id]);
    }
    return best;
}

void decide_set(EncoderReference & engine, const server_decision_context & protocol,
                const json & state, const std::vector<server_decision_question> & questions,
                int capacity, json & answers) {
    server_task task;
    protocol.fill_task_set(state, questions, {}, nullptr, {}, task);
    const auto & ids = task.tokens.get_tokens();
    if (ids.empty() || ids.size() > size_t(std::min(capacity, 16384)))
        throw runtime_error("packed decision prompt outside context");
    const auto & head = task.decision;
    std::vector<int32_t> positions;
    positions.reserve(questions.size());
    for (int p : head.label_pos) if (positions.empty() || positions.back() != p) positions.push_back(p);
    if (positions.size() != questions.size()) throw runtime_error("invalid decision answer positions");
    auto start = Clock::now();
    auto logits = engine.classify(ids, head.attn_scope, positions);
    const size_t stride = logits.size() / positions.size();
    fprintf(stderr, "decision input=%zu questions=%zu executor=%.6fs\n", ids.size(), questions.size(), elapsed(start));
    size_t cursor = 0, group = 0;
    for (const auto & q : questions) {
        std::vector<std::vector<float>> scores(1);
        scores.front().reserve(q.options.size());
        for (size_t i = 0; i < q.options.size(); ++i)
            scores.front().push_back(label_score(head, group++, cursor, logits.first(stride)));
        answers[q.id] = protocol.format_answer(q, scores);
        logits = logits.subspan(stride);
    }
}

void decide(EncoderReference & engine, server_decision_context & protocol, int capacity) {
    string line;
    while (std::getline(std::cin, line)) {
        auto body = json::parse(line);
        auto questions = protocol.parse_questions(body, false);
        if (body.size() != 2) throw runtime_error("expected only state and questions (no media)");
        std::vector<raw_buffer> files;
        auto state = protocol.prepare_state(protocol.parse_state(body, files));
        if (!files.empty()) throw runtime_error("decision media not supported");
        auto answers = json::object();
        for (const auto & q : questions)
            if (body.at("questions").at(q.id).contains("multiple"))
                throw runtime_error("multiple choice selection not supported");
         {
            if (size_t limit = protocol.set_size(questions)) {
                for (size_t i = 0; i < questions.size(); i += limit) {
                    if (questions.size() <= limit) decide_set(engine, protocol, state, questions, capacity, answers);
                    else decide_set(engine, protocol, state,
                                    {questions.begin()+i, questions.begin()+std::min(i+limit, questions.size())},
                                    capacity, answers);
                }
                std::cout << answers.dump() << std::endl;
                continue;
            }
        }
        for (const auto & q : questions) {
            std::vector<std::vector<float>> scores(protocol.n_variants(q));
            for (size_t v = 0; v < scores.size(); ++v) {
                server_task task;
                protocol.fill_task(state, questions, q, v, {}, nullptr, {}, task);
                const auto & ids = task.tokens.get_tokens();
                if (ids.empty() || ids.size() > size_t(capacity)) throw runtime_error("decision prompt outside context");
                const auto & head = task.decision;
                auto start = Clock::now();
                auto logits = engine.score(ids, head.column);
                double seconds = elapsed(start);
                fprintf(stderr, "decision input=%zu executor=%.6fs\n", ids.size(), seconds);
                 {
                    for (auto index : head.markers) {
                        if (size_t(index) >= logits.size() || !std::isfinite(logits[index]))
                            throw runtime_error("invalid decision marker score");
                        scores[v].push_back(logits[index]);
                    }
                    continue;
                }
            }
            answers[q.id] = protocol.format_answer(q, scores);
        }
        std::cout << answers.dump() << std::endl;
    }
}

void image_prompt(Reference & ref, const char * projector, const char * path, const char * question, int capacity) {
    auto model = ref.model.get();
    auto reference = ref.ctx.get();
    llama_pos next_pos = 0;
    using std::runtime_error;
    using Clock = std::chrono::steady_clock;
    const int width = llama_model_n_embd_inp(model);
    if (width != 1024 || !*question) throw runtime_error("expected a 1024-wide vision model and a prompt");
    auto params = mtmd_context_params_default();
    params.device = ggml_backend_dev_by_name("SPACEMIT0");
    params.use_gpu = true;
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

    size_t images = 0;
    for (size_t i = 0; i < count; ++i) {
        auto chunk = mtmd_input_chunks_get(chunks.get(), i);
        const bool last = i + 1 == count;
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {

            if (mtmd_helper_eval_chunk_single(ctx.get(), reference, chunk, next_pos, 0, 128, last, &next_pos))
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

            if (mtmd_helper_decode_image_chunk(ctx.get(), reference, chunk, data, next_pos, 0, 128,
                                                            &next_pos, nullptr, nullptr))
                throw runtime_error("reference image prefill failed");
            ++images;
        }
    }
    if (!images || ref.logits().empty()) throw runtime_error("incomplete image prompt");
    ref.used = next_pos;
}
void run(int argc, char ** argv) {
    if (argc < 3) throw runtime_error("expected MODE MODEL");
    string mode = argv[1];
    const bool vision = mode == "vision";
    int first = vision ? 6 : 3;
    if (argc < first || argc > first + 2)
        throw runtime_error(vision ? "expected MODEL PROJECTOR IMAGE QUESTION [context] [max_reply]" :
                                     "expected MODEL [context] [max_reply]");
    const int capacity = argc > first ? number(argv[first]) : 4096;
    const int limit = argc > first + 1 ? number(argv[first + 1]) : 2048;
    const bool decision = mode == "decide";
    if (decision && argc > first + 1) throw runtime_error("expected MODEL [context]");
    if (!vision && !decision && capacity < 512) throw runtime_error("use context >= 512 for measurements");
    auto start = Clock::now();
    if (mode == "reference") {
        Reference ref(argv[2], capacity);
        fprintf(stderr, "reference load=%.3fs\n", elapsed(start));
        benchmark_prompts(ref, llama_model_get_vocab(ref.model.get()));
        return;
    }
    if (decision) {
        auto tokenizer = load(argv[2], Load::Vocab);
        server_decision_context protocol;
        protocol.init(tokenizer.get());
        EncoderReference engine(argv[2], capacity, protocol.type == COMMON_DECISION_TYPE_LFM3_D1);
        fprintf(stderr,"encoder load=%.3fs\n",elapsed(start));
        decide(engine, protocol, capacity);
    } else if (vision) {
        Reference ref(argv[2], capacity);
        fprintf(stderr,"reference load=%.3fs\n",elapsed(start));
        start = Clock::now();
        image_prompt(ref, argv[3], argv[4], argv[5], capacity);
        fprintf(stderr,"prompt total=%.3fs\n",elapsed(start));
        auto vocab = llama_model_get_vocab(ref.model.get());
        ReplyText output;
        auto token = greedy(ref.logits());
        for(int i=0; i<limit && !llama_vocab_is_eog(vocab,token); ++i) {
            output.emit(vocab,token);
            token=ref.append_greedy({&token,1});
        }
        output.finish();
    } else throw runtime_error("expected reference, decide or vision");

}
} // namespace

int main(int argc, char ** argv) {
    setbuf(stdout, nullptr);
    auto logger = [](ggml_log_level level, const char * msg, void *) {
        if (level >= GGML_LOG_LEVEL_WARN) fputs(msg, stderr);
    };
    llama_log_set(logger, nullptr);
    mtmd_helper_log_set(logger, nullptr);
    llama_backend_init();
    int status = 0;
    try { run(argc, argv); }
    catch (const std::exception & e) { fprintf(stderr, "k3-llm: %s\n", e.what()); status = 1; }
    llama_backend_free();
    return status;
}
