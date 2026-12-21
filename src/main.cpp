#include "decoder.h"
#ifdef K3_SCREENED
#include "screen.h"
#endif
#include "kv8.h"
#include "sampling.h"
#include "vision.h"
#include <mtmd-helper.h>
#include <llama-cpp.h>
#include <ggml-backend.h>
#include <server-decision.h>
#include <json-schema-to-grammar.h>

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

llama_model_ptr load(const char * path, Load mode, Decoder::Backend backend) {
    const bool accel = backend == Decoder::Backend::Spacemit;
    auto p = llama_model_default_params();
    ggml_backend_dev_t devices[] = {accel ? ggml_backend_dev_by_name("SPACEMIT0") : nullptr, nullptr};
    if (accel && !devices[0]) throw runtime_error("SPACEMIT0 not registered");
    p.devices = devices;
    p.use_extra_bufts = backend != Decoder::Backend::Cpu;
    p.n_gpu_layers = mode == Load::Reference && accel ? 99 : 0;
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
    Reference(const char * path, int capacity, Decoder::Backend backend) : model(load(path, Load::Reference, backend)) {
        auto p = llama_context_default_params();
        p.op_offload = p.offload_kqv = backend == Decoder::Backend::Spacemit;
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

struct Reply {
    int generated;
    const char * stop;
    llama_token pending = LLAMA_TOKEN_NULL;
};

using Draft = std::array<llama_token, Decoder::verify_rows>;

enum class Match { None, Recent, Distant };

// Require a fourth matching token outside the recent window. Copy the
// continuation before appending anything: the history vector can grow.
Match suggest(Input history, const llama_vocab * vocab, Draft & draft, bool extend) {
    const int n = int(history.size());
    const int first = std::max(2, n - (extend ? 8192 : 256));
    int best = 2, start = -1;
    for (int i = n - int(draft.size()); i >= first; --i) {
        if (history[i] != draft[0] || history[i-1] != history[n-1] || history[i-2] != history[n-2]) continue;
        const bool distant = i < n - 256;
        if (distant && (i < 3 || history[i-3] != history[n-3])) continue;
        // Prefer the longest matching record. Keep the newest on ties.
        int length = 3;
        while (length <= i && length < 32 && history[i-length] == history[n-length]) ++length;
        if (length <= best) continue;
        best = length;
        start = i;
        if (best == 32) break;
    }
    if (start < 0) return Match::None;
    for (size_t j = 1; j < draft.size(); ++j) {
        draft[j] = history[start+j];
        if (llama_vocab_is_eog(vocab, draft[j])) return Match::None;
    }
    return start < n - 256 ? Match::Distant : Match::Recent;
}

// A repeated record can change by one vocabulary ID per column. Require
// three periods of evidence. Only verification can commit a prediction.
bool extrapolate(Input history, const llama_vocab * vocab, Draft & draft) {
    const int n = int(history.size());
    for (int period = 1; period <= std::min(16, n / 3); ++period) {
        bool changed = false, consistent = true;
        for (int i = n - period; i < n; ++i) {
            const int delta = history[i] - history[i-period];
            if (std::abs(delta) > 1 || delta != history[i-period] - history[i-2*period]) {
                consistent = false;
                break;
            }
            changed |= delta != 0;
        }
        if (!consistent || !changed) continue;
        for (int j = 0; j < int(draft.size()) - 1; ++j) {
            const int i = n - period + j % period;
            const int64_t id = int64_t(history[i]) + (1 + j / period) * (history[i] - history[i-period]);
            if (id < 0 || id >= llama_vocab_n_tokens(vocab) || llama_vocab_is_eog(vocab, id)) return false;
            draft[j+1] = llama_token(id);
        }
        return true;
    }
    return false;
}

// A token boundary can split a UTF-8 character. Keep at most three trailing
// bytes across /continue, never across a newline or a new conversation.
struct ReplyText {
    char piece[1024 + 3];
    int held = 0;
    string * buffer = nullptr;

    void emit(const llama_vocab * vocab, llama_token token) {
        int n = llama_token_to_piece(vocab, token, piece + held, 1024, 0, false);
        if (n < 0) throw runtime_error("token piece too long");
        if (!n) return;
        n += held;
        int start = n - 1;
        while (start > 0 && n - start < 4 && (piece[start] & 0xc0) == 0x80) --start;
        const int length = std::countl_one(static_cast<unsigned char>(piece[start]));
        held = length <= 4 && length > n - start ? n - start : 0;
        if (buffer) buffer->append(piece, n - held);
        else if (n > held) std::cout.write(piece, n - held).flush();
        if (held) std::memmove(piece, piece + n - held, held);
    }

    void finish() {
        held = 0;
        std::cout << std::endl;
    }
};

// Keep sampling separate from the greedy-only candidate and draft paths.
class Sampler {
    llama_sampler_ptr chain;
    std::vector<llama_token_data> candidates;
    const bool constrained = false;

    bool allowed(llama_token id) {
        // Grammar apply masks a score but does not commit the token.
        llama_token_data candidate{id, 0, 0};
        llama_token_data_array probe{&candidate, 1, -1, false};
        llama_sampler_apply(chain.get(), &probe);
        return std::isfinite(candidate.logit);
    }
public:
    explicit Sampler(int vocab) : chain(sampling::make_chain(vocab)), candidates(vocab) {}
    Sampler(const llama_vocab * vocab, const json & schema)
        : chain(llama_sampler_chain_init(llama_sampler_chain_default_params())),
          candidates(llama_vocab_n_tokens(vocab)), constrained(true) {
        const auto grammar = json_schema_to_grammar(schema, true);
        auto filter = llama_sampler_init_grammar(vocab, grammar.c_str(), "root");
        if (!filter) throw std::invalid_argument("unsupported response schema");
        llama_sampler_chain_add(chain.get(), filter);
        llama_sampler_chain_add(chain.get(), llama_sampler_init_greedy());
    }
    llama_token select(Output logits, bool rejected_best = false) {
        if (logits.size() != candidates.size()) throw runtime_error("invalid sampling logits");
        size_t count;
        if (constrained) {
            if (!rejected_best) {
                const auto best = greedy(logits);
                if (allowed(best)) return best;
            }
            // Equal scores must resolve in vocabulary order, including at the cut.
            auto higher = [](const auto & a, const auto & b) {
                return a.logit == b.logit ? a.id < b.id : a.logit > b.logit;
            };
            auto probe_top = [&](size_t n) {
                llama_token_data_array top{candidates.data(), n, -1, true};
                llama_sampler_apply(chain.get(), &top);
                if (size_t(top.selected) < n && std::isfinite(top.data[top.selected].logit))
                    return top.data[top.selected].id;
                return llama_token(LLAMA_TOKEN_NULL);
            };
            count = sampling::filter(logits, candidates.data());
            const auto k = std::min(count, sampling::k);
            auto begin = candidates.begin();
            std::partial_sort(begin, begin + k, begin + count, higher);
            if (auto id = probe_top(k); id != LLAMA_TOKEN_NULL) return id;

            // The RVV filter guarantees only the first k. Rebuild from the
            // original logits before widening the search or retrying a mask.
            count = logits.size();
            auto restore = [&] {
                for (size_t i = 0; i < count; ++i) candidates[i] = {llama_token(i), logits[i], 0};
            };
            restore();
            constexpr size_t wide = 1024;
            if (count > wide) {
                std::nth_element(begin, begin + wide, candidates.end(), higher);
                std::sort(begin, begin + wide, higher);
                if (auto id = probe_top(wide); id != LLAMA_TOKEN_NULL) return id;
                restore();
            }
        } else count = sampling::filter(logits, candidates.data());
        llama_token_data_array cur{candidates.data(), count, -1, false};
        llama_sampler_apply(chain.get(), &cur);
        if (size_t(cur.selected) >= cur.size || !std::isfinite(cur.data[cur.selected].logit))
            throw runtime_error("invalid sampler selection");
        return cur.data[cur.selected].id;
    }
    void reset() { llama_sampler_reset(chain.get()); }
    llama_token next(Decoder & engine, Input input) {
        if (constrained) {
            // The prompt uses select(). Decode commits one token at a time.
            GGML_ASSERT(input.size() == 1);
            auto best = engine.append_greedy(input);
            llama_sampler_accept(chain.get(), input.front());
            if (allowed(best)) return best;
            return select(engine.last_logits(), true);
        }
        auto logits = engine.append(input);
        // Accept only committed tokens: /continue may use the pending draw,
        // but a new question discards it. Earlier tokens leave the penalty window.
        for (auto id : input.last(std::min(input.size(), sampling::window))) llama_sampler_accept(chain.get(), id);
        return select(logits);
    }
};

Reply generate(Decoder & engine, const llama_vocab * vocab, llama_token id, int capacity, int limit,
               ReplyText & text, Tokens * history = nullptr, Sampler * sampler = nullptr) {
    int generated = 0, distant_misses = 0;
    int past = 0, committed = 1, nextn_misses = 0;
    auto emit = [&](llama_token token) {
        text.emit(vocab, token);
        if (history) history->push_back(token);
        ++generated;
    };
    while (!llama_vocab_is_eog(vocab, id) && engine.position() < capacity && generated < limit) {
        Draft draft{id};
        Match match = Match::None;
        const bool verify = history && limit - generated >= Decoder::verify_rows && engine.can_verify();
        if (verify) match = suggest(*history, vocab, draft, distant_misses < 2);
        emit(id);
        bool proposed = match != Match::None || (verify && extrapolate(*history, vocab, draft));
        // Skip NextN when most recent IDs fall outside its first draft window.
        if (verify && !proposed && generated > Decoder::verify_rows && nextn_misses < 3 &&
            std::count_if(history->end() - 4, history->end(),
                          [](auto t) { return t >= Decoder::first_draft_vocab; }) < 3) {
            auto predictions = std::span(draft).subspan<1>();
            proposed = engine.predict(Input(*history).last(committed), past, predictions);
            // Only the main loop can consume an end token.
            if (proposed) for (auto & token : predictions) {
                if (llama_vocab_is_eog(vocab, token)) token = id;
            }
        } else past = 0;
        if (proposed) {
            auto verified = engine.verify(draft);
            committed = verified.committed;
            // Only NextN advances its history. Lookup remains available
            // even when the draft vocabulary does not cover this reply.
            if (past) nextn_misses = committed == 1 ? nextn_misses + 1 : 0;
            if (match == Match::Distant && verified.committed == 1) ++distant_misses;
            for (int i = 1; i < verified.committed; ++i) emit(draft[i]);
            id = verified.next;
        } else {
            id = sampler ? sampler->next(engine, {&id, 1}) : engine.append_greedy({&id, 1});
            past = 0;
            committed = 1;
        }
    }
    if (llama_vocab_is_eog(vocab, id)) return {generated, "eog"};
    if (engine.position() == capacity) return {generated, "context_full"};
    return {generated, "max_reply", id};
}

// Only literal defaults in the no-system branches of plain ChatML.
// Never copy dynamic expressions or tool instructions into a user turn.
Tokens chat_prefix(const llama_vocab * vocab, std::string_view format, llama_token opening) {
    constexpr std::string_view marker = "'<|im_start|>system";
    constexpr std::string_view close = "<|im_end|>";
    Tokens prefix;
    for (size_t pos = 0; (pos = format.find(marker, pos)) != format.npos; pos += marker.size()) {
        auto before = format.substr(0, pos);
        auto expr = before.rfind("{{");
        if (expr == format.npos || before.substr(expr + 2).find_first_not_of("- \t\n\r") != format.npos) continue;
        auto branch = before.substr(0, expr);
        branch = branch.substr(0, branch.find_last_not_of(" \t\n\r") + 1);
        if (!branch.ends_with("if loop.first and messages[0]['role'] != 'system' %}")) {
            if (!branch.ends_with("{%- else %}")) continue;
            const auto condition = branch.rfind("{%- if ");
            if (condition == branch.npos ||
                !branch.substr(condition).starts_with("{%- if messages|length > 0 and messages[0].get('role', '') == 'system' %}"))
                continue;
        }
        auto text = format.substr(pos + marker.size());
        const std::string_view newline = text.starts_with("\\n") ? "\\n" : "\n";
        if (!text.starts_with(newline)) continue;
        text.remove_prefix(newline.size());
        const auto end = text.find(close);
        if (end == text.npos) continue;
        auto rest = text.substr(end + close.size());
        if (!rest.starts_with(newline) || !rest.substr(newline.size()).starts_with("' }}")) continue;
        text = text.substr(0, end);
        if (text.find_first_of("'\\") != text.npos || text.find("<|") != text.npos) continue;
        prefix = tokenize(vocab, "<|im_start|>system\n" + string(text) + "<|im_end|>\n", true);
        break;
    }
    const auto bos = llama_vocab_bos(vocab);
    const bool explicit_bos = format.find("bos_token") != format.npos;
    if (explicit_bos && bos == LLAMA_TOKEN_NULL) throw runtime_error("chat template requires a BOS token");
    if (explicit_bos || (llama_vocab_get_add_bos(vocab) && bos != LLAMA_TOKEN_NULL && bos != opening))
        prefix.insert(prefix.begin(), bos);
    return prefix;
}

string assistant_suffix(std::string_view format) {
    string suffix = "<|im_end|>\n<|im_start|>assistant\n";
    if (format.find("assistant\\n<think>") != format.npos) suffix += "<think>";
    else if (format.find("<think></think>") != format.npos) suffix += "<think></think>";
    else if (format.find("<think>\\n\\n</think>") != format.npos ||
             format.find("<think>\n\n</think>") != format.npos) suffix += "<think>\n\n</think>\n\n";
    return suffix;
}

std::string_view chat_format(const llama_model * model) {
    const char * tmpl = llama_model_chat_template(model, nullptr);
    const std::string_view format = tmpl ? tmpl : "";
    if (format.find("<|im_start|>") == format.npos || format.find("<|im_end|>") == format.npos)
        throw runtime_error("chat requires a ChatML template; use check or bench for raw GGUFs");
    return format;
}

void chat(Decoder & engine, const llama_model * model, int capacity, int limit, bool sample_tokens) {
    auto vocab = llama_model_get_vocab(model);
    const auto format = chat_format(model);
    const auto user = tokenize(vocab, "<|im_start|>user\n", true);
    const auto assistant = tokenize(vocab, assistant_suffix(format), true);
    // ChatML supplies its own opening token. In some vocabularies
    // <|im_start|> itself is BOS; automatic BOS would duplicate it.
    const auto prefix = chat_prefix(vocab, format, user.front());
    const auto end = tokenize(vocab, "<|im_end|>\n", true);
    llama_token pending = LLAMA_TOKEN_NULL;
    ReplyText output;
    auto finish_pending = [&] {
        if (pending != LLAMA_TOKEN_NULL) output.finish();
        pending = LLAMA_TOKEN_NULL;
    };
    Tokens turn;
    std::unique_ptr<Sampler> sampler;
    if (sample_tokens) sampler = std::make_unique<Sampler>(llama_vocab_n_tokens(vocab));
    const bool lookup = !sampler && engine.can_verify() && limit >= Decoder::verify_rows;
    auto respond = [&](llama_token first, int cached, size_t input, Clock::time_point start) {
        double prompt = elapsed(start);
        Reply r = generate(engine, vocab, first, capacity, limit, output, lookup ? &turn : nullptr, sampler.get());
        pending = r.pending;
        if (pending == LLAMA_TOKEN_NULL) output.finish();
        else std::cerr << '\n';
        fprintf(stderr, "cached=%d input=%zu generated=%d position=%d prefill=%.3fs total=%.3fs stop=%s%s\n",
                cached, input, r.generated, engine.position(), prompt, elapsed(start), r.stop,
                pending != LLAMA_TOKEN_NULL ? " (use /continue)" : "");
    };
    string line;
    while (std::getline(std::cin, line)) {
        if (line == "/reset") {
            finish_pending();
            engine.reset();
            if (sampler) sampler->reset();
            continue;
        }
        if (line == "/continue") {
            if (pending == LLAMA_TOKEN_NULL) std::cerr << "no truncated reply to continue\n";
            else respond(pending, engine.position(), 0, Clock::now());
            continue;
        }
        if (line.empty()) continue;
        auto text = tokenize(vocab, line);
        // Process the previous terminator with the new turn, not as a
        // separate forward pass whose vocabulary projection is discarded.
        int cached = engine.position();
        const auto & opening = cached ? end : prefix;
        size_t count = opening.size() + user.size() + text.size() + assistant.size();
        if (count >= size_t(capacity - cached)) { std::cerr << "context full; use /reset\n"; continue; }
        turn.clear();
        turn.reserve(count);
        turn.insert(turn.end(), opening.begin(), opening.end());
        turn.insert(turn.end(), user.begin(), user.end());
        turn.insert(turn.end(), text.begin(), text.end());
        turn.insert(turn.end(), assistant.begin(), assistant.end());
        finish_pending();
        auto start = Clock::now();
        respond(sampler ? sampler->next(engine, turn) : engine.append_greedy(turn), cached, turn.size(), start);
    }
    finish_pending();
}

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

// Force the same inputs as bench, but include token selection on every step.
// Check every winner against a separate full-vocabulary pass, outside timing.
template<class Engine>
void benchmark_greedy(Engine & engine, Input ids) {
    constexpr int repeats = 3, decode = 16;
    const int n = ids.size() - decode;
    std::array<llama_token, decode + 1> expected, actual;
    engine.reset();
    expected[0] = greedy(engine.append(ids.first(n)));
    for (int j = 0; j < decode; ++j)
        expected[j + 1] = greedy(engine.append(ids.subspan(n + j, 1)));

    double pp = 0, tg = 0;
    for (int run = 0; run <= repeats; ++run) {
        engine.reset();
        auto start = Clock::now();
        actual[0] = engine.append_greedy(ids.first(n));
        double prefill = elapsed(start);
        start = Clock::now();
        for (int j = 0; j < decode; ++j)
            actual[j + 1] = engine.append_greedy(ids.subspan(n + j, 1));
        double generation = elapsed(start);
        if (actual != expected) {
            auto step = std::mismatch(actual.begin(), actual.end(), expected.begin()).first - actual.begin();
            fprintf(stderr, "greedy run=%d position=%td expected=%d actual=%d\n",
                    run, n + step, expected[step], actual[step]);
            throw runtime_error("greedy mismatch; discard timings");
        }
        if (run) { pp += prefill; tg += generation; }
    }
    printf("greedy pp%d=%.2f tg16=%.2f checks=%d next=%d\n",
           n, n * repeats / pp, decode * repeats / tg, (repeats + 1) * (decode + 1), expected.back());
}

template<class Engine>
void benchmark_prompts(Engine & engine, const llama_vocab * vocab, bool select) {
    auto ids = sample(vocab);
    for (int n : {128, 256}) {
        auto input = Input(ids).first(n + 16);
        if (select) benchmark_greedy(engine, input);
        else benchmark(engine, input);
    }
}

// Keep per-step copies and comparisons out of throughput measurements.
// Force the same inputs even after a changed winner so later steps remain comparable.
void replay(Decoder & engine, Input ids, int vocab) {
    constexpr int prompt = 32, decode = 16, repeats = 6;
    auto baseline = std::make_unique_for_overwrite<float[]>(size_t(vocab) * (decode + 1));
    llama_token winners[decode + 1];
    int drift = 0, top = 0, first = 0;
    size_t changed = 0;
    auto input = [&](int step) {
        return step ? ids.subspan(prompt + step - 1, 1) : ids.first(prompt);
    };
    for (int run = 0; run <= repeats; ++run) {
        engine.reset();
        for (int step = 0; step <= decode; ++step) {
            auto out = engine.append(input(step));
            if (engine.position() != prompt + step || out.size() != size_t(vocab))
                throw runtime_error("unexpected replay position or logit shape");
            auto winner = greedy(out);
            auto ref = baseline.get() + size_t(step) * vocab;
            if (!run) {
                std::memcpy(ref, out.data(), out.size_bytes());
                winners[step] = winner;
                continue;
            }
            top += winner != winners[step];
            if (!std::memcmp(ref, out.data(), out.size_bytes())) continue;
            if (!drift++) first = engine.position();
            for (int i = 0; i < vocab; ++i)
                changed += std::bit_cast<uint32_t>(ref[i]) != std::bit_cast<uint32_t>(out[i]);
        }
    }
    printf("replay checks=%d drift=%d changed_logits=%zu top_changes=%d first_position=%d\n",
           repeats * (decode + 1), drift, changed, top, first);
    if (drift || top) throw runtime_error("logits changed on replay; check board memory");

    // Repeatable full logits cannot catch an unsafe bound in the chat path.
    engine.reset();
    for (int step = 0; step <= decode; ++step) {
        auto token = engine.append_greedy(input(step));
        if (token != winners[step] || engine.position() != prompt + step) {
            fprintf(stderr, "greedy position=%d expected=%d actual=%d\n",
                    engine.position(), winners[step], token);
            throw runtime_error("greedy replay mismatch");
        }
        if (step) {
            auto scores = engine.last_logits();
            if (engine.position() != prompt + step ||
                std::memcmp(scores.data(), baseline.get() + size_t(step) * vocab, scores.size_bytes()))
                throw runtime_error("recovered logits differ from full decode");
        }
    }
    printf("greedy checks=%d exact\n", decode + 1);
}

bool match(const char * label, int position, Output actual, Output expected, FILE * report = stdout) {
    if (actual.size() != expected.size()) throw runtime_error("logit shape mismatch");
    const auto a = greedy(actual), b = greedy(expected);
    // A single corrupt word can be invisible in the norm of a large vocabulary.
    const bool exact = !std::memcmp(actual.data(), expected.data(), actual.size_bytes());
    double rel = 0, maxerr = 0;
    if (!exact) {
        double err = 0, norm = 0;
        size_t changed = 0;
        for (size_t i = 0; i < actual.size(); ++i) {
            const float x = actual[i], y = expected[i];
            const auto bits = std::bit_cast<uint32_t>(x) ^ std::bit_cast<uint32_t>(y);
            if (bits && ++changed == 1)
                fprintf(stderr, "%s position=%d first_logit=%zu expected=%a actual=%a xor=%#x\n",
                        label, position, i, y, x, bits);
            double d = double(x) - y;
            maxerr = std::max(maxerr, std::abs(d));
            err += d * d;
            norm += double(y) * y;
        }
        if (!changed) throw runtime_error("inconsistent logit reads; check board memory");
        fprintf(stderr, "%s position=%d changed_logits=%zu\n", label, position, changed);
        if (err) rel = norm ? std::sqrt(err / norm) : INFINITY;
    }
    fprintf(report, "%s position=%d count=%zu expected=%d actual=%d rel_L2=%.7g max_abs=%.7g\n",
            label, position, actual.size(), b, a, rel, maxerr);
    return exact && a == b;
}

// Replaying the same graph misses deterministic mistakes in the last layer's
// commit-only path. Force identical batch boundaries, but compute every
// projection on the second pass. Compare after reset on both sides of wrap.
void check_ring(Decoder & engine, Input ids) {
    static_assert(kv8::ring_rows == 384);
    std::array<std::vector<float>, 3> reference;
    for (bool full : {false, true}) {
        engine.reset();
        size_t index = 0;
        auto check_next = [&] {
            auto out = engine.append(ids.subspan(engine.position() % ids.size(), 1));
            auto & saved = reference[index++];
            if (!full) saved.assign(out.begin(), out.end());
            else if (!match("ring", engine.position(), out, saved))
                throw runtime_error("compact KV commit mismatch");
        };
        engine.append(ids.first(128), full);
        engine.append(ids.subspan(128, 128), full);
        engine.append(ids.first(127), full);
        check_next(); // Last slot.
        check_next(); // First overwritten slot.
        engine.append(ids.subspan(1, 126), full);
        check_next(); // Decode after returning to prefill.
    }
    // Overwrite the first 128 ring slots, then restore a checkpoint that
    // still needs rows 64..127. Compare the entire output with a cold run.
    const auto prompt = ids.first(257);
    engine.reset();
    auto out = engine.append(engine.prepare_prompt(prompt, true));
    std::vector<float> expected(out.begin(), out.end());
    // Extend past the ring wrap, then rewind to the previous checkpoint.
    Tokens extended(prompt.begin(), prompt.end());
    extended.insert(extended.end(), ids.begin(), ids.begin() + 255);
    engine.append(engine.prepare_prompt(extended, true), false);
    auto tail = engine.prepare_prompt(prompt, true);
    if (tail.size() != 1 || !match("ring-restore", 257, engine.append(tail), expected))
        throw runtime_error("compact KV checkpoint mismatch");

    if (!engine.can_verify()) return;
    // Cross the ring wrap, reject each possible prediction, then compare
    // the following single step with the same compact history.
    auto prepare = [&] {
        engine.reset();
        engine.append(ids.first(256), false);
        engine.append(ids.first(125), false);
        if (engine.can_verify()) throw runtime_error("draft crosses compact tile boundary");
        return greedy(engine.append(ids.first(3)));
    };
    Draft draft{prepare()};
    std::array<std::vector<float>, Decoder::verify_rows> after;
    auto scores = engine.append({draft.data(), 1});
    Draft winners;
    for (int i = 0; i < Decoder::verify_rows; ++i) {
        winners[i] = greedy(scores);
        if (i + 1 < Decoder::verify_rows) draft[i + 1] = winners[i];
        scores = engine.append({&winners[i], 1});
        after[i].assign(scores.begin(), scores.end());
    }
    for (int keep = 1; keep <= Decoder::verify_rows; ++keep) {
        auto test = draft;
        if (keep < Decoder::verify_rows) test[keep] = draft[keep] ? 0 : 1;
        if (prepare() != draft.front()) throw runtime_error("compact seed mismatch");
        auto verified = engine.verify(test);
        if (verified.committed != keep || verified.next != winners[keep - 1] || engine.position() != 384 + keep)
            throw runtime_error("compact draft mismatch");
        if (!match("ring-verify", 385 + keep, engine.append({&verified.next, 1}), after[keep - 1]))
            throw runtime_error("compact draft state mismatch");
    }
}

void check(Decoder & engine, Reference & ref, Input ids, int capacity) {
    int mismatches = 0;
    auto compare = [&](const char * label, Output actual, Output expected) {
        if (!match(label, ref.used, actual, expected)) ++mismatches;
    };
    std::vector<float> initial, baseline;
    auto step = [&](Input input) {
        auto actual = engine.append(input);
        auto expected = ref.append(input);
        if (engine.position() != ref.used) throw runtime_error("position mismatch");
        compare("cross", actual, expected);
        if (ref.used != 17) return;
        if (initial.empty()) {
            initial.assign(actual.begin(), actual.end());
            baseline.assign(expected.begin(), expected.end());
        } else {
            compare("reference-replay", expected, baseline);
            compare("executor-replay", actual, initial);
        }
    };
    step(ids.first(17));
    step(ids.subspan(17, 1));
    step(ids.subspan(18, 1));
    step(ids.subspan(19, 9));
    // Exercise both M8 tiled prefill sizes with a nonempty cache, then
    // consume their state on the single-token path.
    step(ids.subspan(28, 64));
    step(ids.subspan(92, 128));
    step(ids.subspan(220, 1));
    engine.reset();
    ref.reset();
    step(ids.first(255));
    step(ids.subspan(255, 1));
    step(ids.subspan(256, 1));
    step(ids.subspan(257, 3));
    if (capacity >= 1024) {
        // Decode packs the prefix. Cross a 64-token tile with several
        // queries, extend it on decode, then return to tiled SDK prefill.
        step(ids.first(1));
        step(ids.subspan(1, 62));
        step(ids.subspan(63, 1));
        step(ids.subspan(64, 64));
        step(ids.subspan(128, 128));
        step(ids.first(256));
        step(ids.first(252));
    }
    engine.reset();
    ref.reset();
    step(ids.first(17));
    // Different input/output quantizations have different row strides.
    const llama_token last = llama_vocab_n_tokens(llama_model_get_vocab(ref.model.get())) - 1;
    step({&last, 1});
    if (mismatches) throw runtime_error("logit mismatches: " + std::to_string(mismatches));
    auto next = greedy(ref.logits());
    engine.reset();
    if (engine.append_greedy(ids.first(17)) != greedy(baseline) ||
        engine.append_greedy({&last, 1}) != next || engine.position() != ref.used)
        throw runtime_error("greedy replay mismatch");

    if (!engine.can_verify()) return;
    // Reject at each possible row, then accept a whole draft. Consume
    // the resulting KV with a single-token graph and compare every logit.
    auto check_draft = [&](int keep) {
        Draft draft{};
        for (int i = 0; i < keep; ++i) {
            draft[i] = next;
            next = greedy(ref.append({&next, 1}));
        }
        if (keep < Decoder::verify_rows) draft[keep] = next == 0 ? 1 : 0;
        auto verified = engine.verify(draft);
        if (verified.committed != keep || verified.next != next || engine.position() != ref.used)
            throw runtime_error("draft verification mismatch");
        step({&next, 1});
        next = greedy(ref.logits());
    };
    for (int keep = 1; keep <= Decoder::verify_rows; ++keep) check_draft(keep);
    if (capacity >= 8192) {
        // In the 512-slot span, 384 is both a tile edge and a four-way
        // split boundary. Move it through the draft with nonzero KV.
        for (int keep = 1; keep <= Decoder::verify_rows; ++keep) {
            engine.reset();
            ref.reset();
            step(ids.first(256));
            step(ids.subspan(128, 128 - keep));
            step(ids.first(1));
            next = greedy(ref.logits());
            check_draft(keep);
        }
    }
    if (mismatches) throw runtime_error("draft KV mismatch");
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
        : model(load(path, Load::Reference, Decoder::Backend::Spacemit)) {
        auto p = llama_context_default_params();
        p.n_ctx = p.n_batch = p.n_ubatch = std::min(capacity, 16384);
        p.n_threads = p.n_threads_batch = omp_get_max_threads();
        p.embeddings = !packed;
        if (packed) p.n_outputs_max = COMMON_DECISION_LFM3_D1_SET_SIZE;
        else p.pooling_type = LLAMA_POOLING_TYPE_NONE;
        p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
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

void decide_set(DecisionEncoder & engine, EncoderReference * ref, const server_decision_context & protocol,
                const json & state, const std::vector<server_decision_question> & questions,
                int capacity, json & answers, size_t & input_tokens) {
    server_task task;
    protocol.fill_task_set(state, questions, {}, nullptr, {}, task);
    const auto & ids = task.tokens.get_tokens();
    if (ids.empty() || ids.size() > size_t(std::min(capacity, 16384)))
        throw std::invalid_argument("packed decision prompt outside context");
    input_tokens += ids.size();
    const auto & head = task.decision;
    std::vector<int32_t> positions;
    positions.reserve(questions.size());
    for (int p : head.label_pos) if (positions.empty() || positions.back() != p) positions.push_back(p);
    if (positions.size() != questions.size()) throw runtime_error("invalid decision answer positions");
    auto start = Clock::now();
    Tokens labels = head.labels;
    std::sort(labels.begin(), labels.end());
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
    auto logits = engine.classify(ids, head.attn_scope, positions, labels);
    const size_t stride = logits.size() / positions.size();
    fprintf(stderr, "decision input=%zu questions=%zu executor=%.6fs\n", ids.size(), questions.size(), elapsed(start));
    if (ref) {
        start = Clock::now();
        auto expected = ref->classify(ids, head.attn_scope, positions);
        fprintf(stderr, "reference=%.6fs\n", elapsed(start));
        const size_t vocab = expected.size() / positions.size();
        std::vector<float> selected(labels.size());
        for (size_t row = 0; row < positions.size(); ++row) {
            for (size_t j = 0; j < labels.size(); ++j) selected[j] = expected[row*vocab + labels[j]];
            if (!match("decision", positions[row], logits.subspan(row*stride, labels.size()), selected, stderr))
                throw runtime_error("decision label logit mismatch");
        }
    }
    for (auto & id : task.decision.labels)
        id = std::lower_bound(labels.begin(), labels.end(), id) - labels.begin();
    size_t cursor = 0, group = 0;
    for (const auto & q : questions) {
        std::vector<std::vector<float>> scores(1);
        scores.front().reserve(q.options.size());
        for (size_t i = 0; i < q.options.size(); ++i)
            scores.front().push_back(label_score(head, group++, cursor, logits.first(labels.size())));
        answers[q.id] = protocol.format_answer(q, scores);
        logits = logits.subspan(stride);
    }
}

template<class Engine, class Baseline>
void decide(Engine & engine, server_decision_context & protocol, int capacity, Baseline * ref, bool serving) {
    auto evaluate_request = [&](const json & body, size_t & input_tokens) {
        auto questions = protocol.parse_questions(body, false);
        if (body.size() != 2) throw std::invalid_argument("expected only state and questions (no media)");
        std::vector<raw_buffer> files;
        auto state = protocol.prepare_state(protocol.parse_state(body, files));
        if (!files.empty()) throw std::invalid_argument("decision media not supported");
        auto answers = json::object();
        for (const auto & q : questions)
            if (body.at("questions").at(q.id).contains("multiple"))
                throw std::invalid_argument("multiple choice selection not supported");
        if constexpr (std::is_same_v<Engine, DecisionEncoder>) {
            if (size_t limit = protocol.set_size(questions)) {
                for (size_t i = 0; i < questions.size(); i += limit) {
                    if (questions.size() <= limit)
                        decide_set(engine, ref, protocol, state, questions, capacity, answers, input_tokens);
                    else decide_set(engine, ref, protocol, state,
                                    {questions.begin()+i, questions.begin()+std::min(i+limit, questions.size())},
                                    capacity, answers, input_tokens);
                }
                return answers;
            }
        }
        for (const auto & q : questions) {
            std::vector<std::vector<float>> scores(protocol.n_variants(q));
            for (size_t v = 0; v < scores.size(); ++v) {
                server_task task;
                protocol.fill_task(state, questions, q, v, {}, nullptr, {}, task);
                const auto & ids = task.tokens.get_tokens();
                if (ids.empty() || ids.size() > size_t(capacity))
                    throw std::invalid_argument("decision prompt outside context");
                input_tokens += ids.size();
                const auto & head = task.decision;
                auto evaluate = [&](auto & executor) -> Output {
                    if constexpr (std::is_same_v<Engine, DecisionEncoder>) return executor.score(ids, head.column);
                    else {
                        executor.reset();
                        return executor.append(ids);
                    }
                };
                auto start = Clock::now();
                auto logits = evaluate(engine);
                double seconds = elapsed(start);
                if (ref) {
                    start = Clock::now();
                    auto expected = evaluate(*ref);
                    fprintf(stderr, "reference=%.6fs\n", elapsed(start));
                    if (!match("decision", ids.size(), logits, expected, stderr))
                        throw runtime_error("decision logit mismatch");
                }
                fprintf(stderr, "decision input=%zu executor=%.6fs\n", ids.size(), seconds);
                if constexpr (std::is_same_v<Engine, DecisionEncoder>) {
                    for (auto index : head.markers) {
                        if (size_t(index) >= logits.size() || !std::isfinite(logits[index]))
                            throw runtime_error("invalid decision marker score");
                        scores[v].push_back(logits[index]);
                    }
                    continue;
                }
                const auto & groups = head.label_groups;
                scores[v].resize(groups.empty() ? head.labels.size() : groups.size());
                size_t i = 0;
                for (size_t o = 0; o < scores[v].size(); ++o) scores[v][o] = label_score(head, o, i, logits);
            }
            answers[q.id] = protocol.format_answer(q, scores);
        }
        return answers;
    };
    if (serving) std::cout << "{\"ready\":true,\"decision\":true}" << std::endl;
    string line;
    while (std::getline(std::cin, line)) {
        try {
            size_t input_tokens = 0;
            auto answers = evaluate_request(json::parse(line), input_tokens);
            if (serving) {
                json usage{{"input_tokens", input_tokens}, {"output_tokens", 0}};
                answers = json{{"answers", answers}, {"usage", usage}};
            }
            std::cout << answers.dump() << std::endl;
        } catch (const std::invalid_argument & e) {
            if (!serving) throw;
            std::cout << json{{"error", e.what()}}.dump() << std::endl;
        } catch (const common_json_error &) {
            if (!serving) throw;
            std::cout << "{\"error\":\"invalid decision request\"}" << std::endl;
        }
    }
}

// The local HTTP process validates the wire format and stages inline images.
// Every request supplies its complete history, even on a prefix hit.
void worker(Decoder & engine, const llama_model * model, const char * projector, int capacity) {
    const auto vocab = llama_model_get_vocab(model);
    std::unique_ptr<VisionSession> vision;
    if (projector) vision = std::make_unique<VisionSession>(model, projector);
    const auto format = projector ? std::string_view{} : chat_format(model);
    const string suffix = projector ? "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                                    : assistant_suffix(format);
    const auto prefix = projector ? Tokens{} :
        chat_prefix(vocab, format, tokenize(vocab, "<|im_start|>user\n", true).front());
    auto respond = [&](const json & request) {
        const int limit = request.at("max_tokens").get<int>();
        const auto & messages = request.at("messages");
        if (!messages.is_array() || !messages.size() || limit <= 0)
            throw std::invalid_argument("invalid messages or reply limit");
        std::vector<VisionPart> parts;
        bool has_image = false;
        const bool cache_images = request.contains("cache_images") && request.at("cache_images").get<bool>();
        for (const auto & message : messages) {
            const auto role = message.at("role").get<string>();
            if (role != "system" && role != "user" && role != "assistant")
                throw std::invalid_argument("invalid role");
            string start = parts.empty() ? "" : "<|im_end|>\n";
            parts.push_back({start + "<|im_start|>" + role + "\n", {}, true});
            for (const auto & item : message.at("content")) {
                if (item.contains("image")) {
                    if (!vision) throw std::invalid_argument("model has no image projector");
                    parts.push_back({{}, item.at("image").get<string>(), false, cache_images});
                    has_image = true;
                } else parts.push_back({item.at("text").get<string>(), {}, false});
            }
        }
        parts.push_back({suffix, {}, true});
        std::unique_ptr<Sampler> grammar;
        if (request.contains("schema")) {
            grammar = std::make_unique<Sampler>(vocab, request.at("schema"));
        }
        Tokens ids;
        llama_token first;
        if (has_image) {
            engine.reset();
            auto out = vision->prompt(engine, parts, capacity);
            first = grammar ? grammar->select(out) : greedy(out);
        } else {
            if (messages[0].at("role").get<string>() != "system") ids = prefix;
            for (const auto & part : parts) {
                auto tokens = tokenize(vocab, part.text, part.special);
                if (ids.size() + tokens.size() >= size_t(capacity))
                    throw std::invalid_argument("prompt exceeds context");
                ids.insert(ids.end(), tokens.begin(), tokens.end());
            }
            auto tail = engine.prepare_prompt(ids, request.contains("cache_text") && request.at("cache_text").get<bool>());
            first = grammar ? grammar->select(engine.append(tail)) : engine.append_greedy(tail);
        }
        const int used = engine.position();
        string answer;
        ReplyText text;
        text.buffer = &answer;
        // A boundary can block the first draft without blocking the reply.
        const bool lookup = !has_image && !grammar && limit >= Decoder::verify_rows && engine.supports_drafts();
        const auto reply = generate(engine, vocab, first, capacity, limit, text, lookup ? &ids : nullptr, grammar.get());
        return json{{"content", answer}, {"prompt_tokens", used}, {"completion_tokens", reply.generated},
                    {"finish_reason", std::string_view(reply.stop) == "eog" ? "stop" : "length"}};
    };
    std::cout << "{\"ready\":true}" << std::endl;
    string line;
    while (std::getline(std::cin, line)) {
        try {
            std::cout << respond(json::parse(line)).dump() << std::endl;
        } catch (const common_json_error &) {
            std::cout << "{\"error\":\"invalid request\"}" << std::endl;
        } catch (const std::invalid_argument & e) {
            std::cout << json{{"error", e.what()}}.dump() << std::endl;
        }
    }
}

void run(int argc, char ** argv) {
    if (argc < 3) throw runtime_error("expected MODE MODEL");
    string mode = argv[1];
    const bool vision = mode == "vision" || mode == "check-vision";
    const bool serving = mode == "worker" || mode == "worker-vision";
    const bool multimodal = mode == "worker-vision";
    int first = vision ? 6 : multimodal ? 4 : 3;
    if (argc < first || argc > first + 2)
        throw runtime_error(vision ? "expected MODEL PROJECTOR IMAGE QUESTION [context] [max_reply]" :
                                     "expected MODEL [context] [max_reply]");
    const char * workers = std::getenv("K3_WORKERS");
    const bool x100 = workers && std::string_view(workers) == "x100";
    if ((x100 || mode == "check-cpu") && (!k3_x100_buft || !k3_x100_buft()))
        throw runtime_error("need the X100 host backend; run ./k3.sh build-x100");
    const auto backend = mode == "check-cpu" ? Decoder::Backend::Cpu :
                         x100 ? Decoder::Backend::Ime1 : Decoder::Backend::Spacemit;
    const int capacity = argc > first ? number(argv[first]) : 4096;
    const int limit = argc > first + 1 ? number(argv[first + 1]) : 2048;
    const bool interactive = mode == "chat" || mode == "chat-sample";
    const bool decision_worker = mode == "worker-decision";
    const bool decision = decision_worker || mode == "decide" || mode == "check-decision";
#ifdef K3_SCREENED
    if (mode == "plan") {
        if (argc > first + 1) throw runtime_error("expected MODEL [context]");
        auto tokenizer = load(argv[2], Load::Vocab, backend);
        plan_memory(argv[2], capacity, llama_vocab_n_tokens(llama_model_get_vocab(tokenizer.get())));
        return;
    }
#endif
    if (decision && argc > first + 1) throw runtime_error("expected MODEL [context]");
    if (!vision && !interactive && !decision && capacity < 512) throw runtime_error("use context >= 512 for measurements");
    auto start = Clock::now();
    if (mode == "reference" || mode == "reference-greedy") {
        Reference ref(argv[2], capacity, backend);
        fprintf(stderr, "reference load=%.3fs\n", elapsed(start));
        benchmark_prompts(ref, llama_model_get_vocab(ref.model.get()), mode == "reference-greedy");
        return;
    }
    auto tokenizer = load(argv[2], (vision || multimodal) ? Load::Metadata : Load::Vocab, backend);
    auto vocab = llama_model_get_vocab(tokenizer.get());
    server_decision_context protocol;
    if (decision) {
        protocol.init(tokenizer.get());
        const bool packed = protocol.type == COMMON_DECISION_TYPE_LFM3_D1 || protocol.type == COMMON_DECISION_TYPE_LFM3_D1_OMNI;
        if (protocol.type == COMMON_DECISION_TYPE_LFM2_D1_OMNI || packed) {
            if (x100) throw runtime_error("bidirectional decision encoder requires A100");
            DecisionEncoder encoder(argv[2], capacity, llama_vocab_n_tokens(vocab));
            fprintf(stderr, "encoder load=%.3fs\n", elapsed(start));
            std::unique_ptr<EncoderReference> ref;
            if (mode == "check-decision") ref = std::make_unique<EncoderReference>(argv[2], capacity, packed);
            decide(encoder, protocol, capacity, ref.get(), decision_worker);
            return;
        }
        if (protocol.type != COMMON_DECISION_TYPE_LFM2_D1 && protocol.type != COMMON_DECISION_TYPE_LEV)
            throw runtime_error("decide requires an LFM2/LFM3 d1 or Lev decision GGUF");
    }
    const bool generation = serving || mode == "chat" || vision || mode == "check" || mode == "replay" || mode == "bench-greedy";
    Decoder engine(argv[2], capacity, llama_vocab_n_tokens(vocab), backend, generation ? limit : 0, mode == "chat");
    fprintf(stderr, "executor load=%.3fs\n", elapsed(start));
    if (serving) {
        worker(engine, tokenizer.get(), multimodal ? argv[3] : nullptr, capacity);
    } else if (decision) {
        std::unique_ptr<Reference> ref;
        if (mode == "check-decision") ref = std::make_unique<Reference>(argv[2], capacity, backend);
        decide(engine, protocol, capacity, ref.get(), decision_worker);
    } else if (vision) {
        std::unique_ptr<Reference> ref;
        if (mode == "check-vision") ref = std::make_unique<Reference>(argv[2], capacity, backend);
        llama_pos next = 0;
        start = Clock::now();
        auto out = image_prompt(engine, tokenizer.get(), argv[3], argv[4], argv[5], capacity,
                                ref ? ref->ctx.get() : nullptr, next);
        if (ref) {
            ref->used = next;
            if (!match("vision", next, out, ref->logits())) throw runtime_error("image logit mismatch");
            auto token = greedy(out);
            auto actual = engine.append({&token, 1});
            auto expected = ref->append({&token, 1});
            if (!match("vision-decode", ref->used, actual, expected)) throw runtime_error("image decode mismatch");
        } else {
            fprintf(stderr, "prompt slots=%d total=%.3fs\n", engine.position(), elapsed(start));
            ReplyText output;
            auto reply = generate(engine, vocab, greedy(out), capacity, limit, output);
            output.finish();
            fprintf(stderr, "generated=%d stop=%s\n", reply.generated, reply.stop);
        }
    } else if (interactive) chat(engine, tokenizer.get(), capacity, limit, mode == "chat-sample");
    else if (mode == "bench" || mode == "bench-greedy") benchmark_prompts(engine, vocab, mode == "bench-greedy");
    else if (mode == "replay") {
        auto ids = sample(vocab);
        replay(engine, ids, llama_vocab_n_tokens(vocab));
        const char * kv = std::getenv("K3_KV8");
        if (kv && std::string_view(kv) == "compact") check_ring(engine, ids);
    }
    else if (mode == "profile") engine.profile(Input(sample(vocab)).first(5));
    else if (mode == "depth") engine.benchmark_depth(Input(sample(vocab)).first(5));
    else if (mode == "check" || mode == "check-cpu") {
        Reference ref(argv[2], capacity, backend);
        check(engine, ref, sample(vocab), capacity);
    } else throw runtime_error("unknown mode");
    fprintf(stderr, "device scratch=%zu bytes\n", engine.scratch_bytes());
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
