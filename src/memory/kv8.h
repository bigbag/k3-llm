#pragma once

// Decode and host prefill share this layout. Split workers compact fixed
// groups independently: attention boundaries move as the context grows.
namespace kv8 {
constexpr int readers = 8;
// Keep the same split-KV reduction boundaries for static views and the ring.
constexpr int bucket = 256;
constexpr int attention_span(int tokens, int capacity) {
    const int rounded = (tokens + bucket - 1) / bucket * bucket;
    return rounded < capacity ? rounded : capacity;
}
// At most 127 retained rows, the previous batch and the incoming batch.
constexpr int ring_rows = 384;
// Keep the most recent complete tile and any partial tile in FP16.
constexpr int cold_rows(int tokens) { return tokens < 128 ? 0 : (tokens / 64 - 1) * 64; }
constexpr int descriptor_words = 2; // K and V, unlike the K-only FP16 frontier
constexpr bool dense(int heads) { return readers < 2 * heads; }
// Stagger the gaps between groups across power-of-two split ranges.
constexpr int group_tiles = 31;

constexpr int packed_bytes(int dim, bool keys) {
    return 64 * dim + (keys ? dim : 64) * sizeof(float);
}

template<int D, bool keys>
constexpr int tile_bytes(bool compact) {
    constexpr int packed = packed_bytes(D, keys);
    static_assert(packed <= 128 * D);
    return compact ? packed : 128 * D;
}

template<int D, bool keys>
constexpr int offset(int tile, bool dense) {
    int first = dense ? 0 : tile / group_tiles * group_tiles;
    return first * tile_bytes<D, keys>(false) + (tile - first) * tile_bytes<D, keys>(true);
}
} // namespace kv8
