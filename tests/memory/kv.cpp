#include "kv8.h"
#include <cassert>
#include <initializer_list>

// A partial final bucket must not cause a read past the allocation.
static_assert(kv8::attention_span(257, 513) == 512);
static_assert(kv8::attention_span(513, 513) == 513);
static_assert(kv8::cold_rows(127) == 0 && kv8::cold_rows(128) == 64);

int main() {
    for (int n = 128; n <= 65536; ++n) {
        const int live = n - kv8::cold_rows(n);
        assert(live >= 64 && live < 128);
        assert(live + 2 * 128 <= kv8::ring_rows);
    }
    for (bool dense : {false, true}) {
        for (int tile = 0; tile < 1024; ++tile) {
            const int start = kv8::offset<128, true>(tile, dense);
            const int next = kv8::offset<128, true>(tile + 1, dense);
            assert(start + kv8::packed_bytes(128, true) <= next);
            assert(next <= (tile + 1) * 64 * 128 * 2);
        }
    }
}
