#include "sampling.h"
#include <cstdio>
#include <vector>

namespace {
void check(int n) {
    auto reference = sampling::make_chain(n), filtered = sampling::make_chain(n);
    std::vector<llama_token_data> full(n), sparse(n);
    std::vector<float> logits(n);
    uint32_t state = 17;
    auto random = [&] { return state = state * 1664525u + 1013904223u; };
    for (int trial = 0; trial < 16; ++trial) {
        for (size_t j = 0; j < sampling::window; ++j) {
            llama_token id = (trial < 2 ? j : random()) % n;
            llama_sampler_accept(reference.get(), id);
            llama_sampler_accept(filtered.get(), id);
        }
        for (int i = 0; i < n; ++i) {
            // All 64 leaders fall below the final token after the penalty.
            // A cutoff based on even one fewer repeated ID loses rank 50.
            if (trial == 0) logits[i] = i == n - 1 ? 0.99f : i < 64 ? 1.05f : i < 113 ? 1.f : -2.f;
            else if (trial == 1) logits[i] = -1.f;
            else if (trial % 2) logits[i] = int(random() % 131) - 65;
            else logits[i] = float(random()) / 1e8f - 20.f;
            full[i] = {i, logits[i], 0};
        }
        llama_token_data_array a{full.data(), full.size(), -1, false};
        llama_token_data_array b{sparse.data(), sampling::filter(logits, sparse.data()), -1, false};
        llama_sampler_apply(reference.get(), &a);
        llama_sampler_apply(filtered.get(), &b);
        if (a.size != b.size || a.selected != b.selected) throw std::runtime_error("draw mismatch");
        for (size_t i = 0; i < a.size; ++i) {
            const auto & x = a.data[i];
            const auto & y = b.data[i];
            if (x.id != y.id || x.logit != y.logit || x.p != y.p) {
                fprintf(stderr, "vocab=%d trial=%d rank=%zu expected=(%d,%a,%a) actual=(%d,%a,%a)\n",
                        n, trial, i, x.id, x.logit, x.p, y.id, y.logit, y.p);
                throw std::runtime_error("top-k mismatch");
            }
        }
    }
    for (int i : {0, 1023, 1024, n - 1}) {
        if (i >= n) continue;
        for (float value : {NAN, INFINITY, -INFINITY}) {
            logits[i] = value;
            try { sampling::filter(logits, sparse.data()); }
            catch (const std::runtime_error &) { logits[i] = 0; continue; }
            throw std::runtime_error("accepted non-finite logit");
        }
    }
}
} // namespace

int main() try {
    for (int n : {49, 50, 1023, 1024, 1025, 1039, 1056, 1057, 128000, 248320}) check(n);
    puts("sampling: SDK top-k scores, probabilities and draws exact; non-finite logits rejected");
} catch (const std::exception & e) {
    fprintf(stderr, "test-sampling: %s\n", e.what());
    return 1;
}
