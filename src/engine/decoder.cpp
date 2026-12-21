#include "decoder.h"
#include "guard.h"
#include "compact.h"
#include "gemv.h"
#include "kv8.h"
#include "narrow.h"
#include "panels.h"
#include "snapshot.h"
#include <ggml-cpp.h>
#include <ggml-cpu.h>
#include <mtmd.h>
#include <riscv_vector.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <map>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {
using Tensor = ggml_tensor *;
using std::runtime_error;
using std::string;
using std::string_view;
constexpr int batch = 128;
using kv8::bucket;
constexpr int key_groups = 16, state_dim = 128, key_width = key_groups * state_dim;
constexpr int graph_size = 4096;
enum class Mixer { Dense, ShortConv, DeltaNet };

struct Mapping {
    const char * data;
    size_t bytes;
    int fd;
    explicit Mapping(const char * path) : fd(open(path, O_RDONLY | O_CLOEXEC)) {
        if (fd < 0) throw runtime_error("cannot open GGUF");
        struct stat st{};
        if (fstat(fd, &st) || st.st_size < 24) {
            close(fd);
            throw runtime_error("invalid GGUF file");
        }
        bytes = st.st_size;
        data = static_cast<const char *>(mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0));
        if (data == MAP_FAILED) {
            close(fd);
            throw runtime_error("cannot map GGUF");
        }
    }
    // Drop fully consumed file pages as each weight is packed. The mapping
    // remains valid for later embedding lookups, without a second resident model.
    void release(const char * src, size_t size) const {
        static const size_t page = sysconf(_SC_PAGESIZE);
        const size_t offset = src - data;
        const size_t begin = (offset + page - 1) / page * page;
        const size_t end = (offset + size) / page * page;
        if (end > begin) madvise(const_cast<char *>(data) + begin, end - begin, MADV_DONTNEED);
    }
    Mapping(const Mapping &) = delete;
    ~Mapping() {
        if (fd >= 0) close(fd);
        munmap(const_cast<char *>(data), bytes);
    }
};

struct Memory {
    bool sliding = false;
    bool sandwich = false;
    Tensor k = nullptr, v = nullptr, conv = nullptr, delta = nullptr;
    // Number of rows stored as [tile, coordinate, 64 tokens]. Per layer:
    // the last layer may only write KV when no logits were requested.
    Tensor packed = nullptr;
    Tensor prefix = nullptr;

    int packed_rows() const { return packed ? *static_cast<const int32_t *>(packed->data) : 0; }
    bool compressed() const { return packed && packed->ne[0] == kv8::descriptor_words; }

    // On X100 gather the transposed bytes, not scatter the wider FP16
    // result. Only stage the source if expansion overlaps the same tile.
    template<int dim, bool keys>
    [[gnu::target("arch=+zvfh")]]
    static void restore(ggml_fp16_t * head, int tile, bool dense) {
        constexpr int elements = 64 * dim;
        constexpr int size = kv8::tile_bytes<dim, keys>(true);
        auto bytes = reinterpret_cast<const int8_t *>(head) + kv8::offset<dim, keys>(tile, dense);
        auto dst = head + tile * elements;
        alignas(128) int8_t tmp[size];
        if (bytes + size > reinterpret_cast<const int8_t *>(dst)) {
            std::memcpy(tmp, bytes, size);
            bytes = tmp;
        }
        auto scales = reinterpret_cast<const float *>(bytes + elements);
        for (int r = 0; r < 64; ++r) {
            for (int d = 0; d < dim; ) {
                size_t vl = __riscv_vsetvl_e8m1(dim - d);
                auto x = keys ? __riscv_vlse8_v_i8m1(bytes + d * 64 + r, 64, vl)
                              : __riscv_vle8_v_i8m1(bytes + r * dim + d, vl);
                auto f = __riscv_vfwcvt_f_x_v_f32m4(__riscv_vwcvt_x_x_v_i16m2(x, vl), vl);
                if constexpr (keys) f = __riscv_vfmul(f, __riscv_vle32_v_f32m4(scales + d, vl), vl);
                else f = __riscv_vfmul(f, scales[r], vl);
                auto y = __riscv_vfncvt_f_f_w_f16m2(f, vl);
                __riscv_vse16(dst + r * dim + d, __riscv_vreinterpret_v_f16m2_u16m2(y), vl);
                d += vl;
            }
        }
    }

    template<int dim>
    void unpack(int rows) const {
        GGML_ASSERT(k->ne[0] == dim && rows > 0 && rows <= k->ne[1] && rows % 64 == 0);
        const int tiles = rows / 64;
        const size_t pitch = k->nb[2] / sizeof(ggml_fp16_t);
        if (compressed()) {
            // Expand each independent region backwards: a decoded tile
            // may cover later tiles in that region, never earlier ones.
            const bool dense = kv8::dense(k->ne[2]);
            const int group = dense ? tiles : kv8::group_tiles;
            const int jobs = (tiles + group - 1) / group;
            #pragma omp for schedule(static) nowait
            for (int i = 0; i < jobs * k->ne[2]; ++i) {
                const size_t offset = (i / jobs) * pitch;
                const int first = (i % jobs) * group;
                for (int t = std::min(tiles, first + group) - 1; t >= first; --t) {
                    restore<dim, true>(static_cast<ggml_fp16_t *>(k->data) + offset, t, dense);
                    restore<dim, false>(static_cast<ggml_fp16_t *>(v->data) + offset, t, dense);
                }
            }
            return;
        }
        #pragma omp for schedule(static) nowait
        for (int i = 0; i < tiles * k->ne[2]; ++i) {
            auto * tile = static_cast<ggml_fp16_t *>(k->data) + (i / tiles) * pitch + i % tiles * 64 * dim;
            alignas(128) ggml_fp16_t tmp[64 * dim];
            for (int d = 0; d < dim; d += 64) {
                for (int r = 0; r < 64; ++r) {
                    auto v = __riscv_vlse16_v_u16m4(tile + d * 64 + r, 64 * sizeof(ggml_fp16_t), 64);
                    __riscv_vse16(tmp + r * dim + d, v, 64);
                }
            }
            std::memcpy(tile, tmp, sizeof(tmp));
        }
    }
};

ggml_context_ptr arena(size_t count, size_t extra = 0) {
    ggml_context_ptr ctx(ggml_init({count * ggml_tensor_overhead() + extra, nullptr, true}));
    if (!ctx) throw runtime_error("cannot allocate graph metadata");
    return ctx;
}

bool compact_q6(Tensor t) {
    // The compact kernel consumes eight K256 blocks per row. The SDK
    // decides which matrices actually have that layout, not the vocabulary.
    if (t->type != GGML_TYPE_Q6_K || t->ne[0] != 2048 || t->ne[1] % 32) return false;
    auto buft = ggml_backend_buffer_get_type(t->buffer);
    return ggml_backend_buft_get_alloc_size(buft, t) == size_t(t->ne[1] / 32) * 8 * tile_bytes;
}

struct Upload {
    Tensor t;
    const char * src;
    int64_t first, rows;
    size_t pitch;
    bool split;
    Tensor residual;
    void run(const Mapping & file) const {
        if (!pitch) {
            ggml_backend_tensor_set(t, src, 0, ggml_nbytes(t));
        } else {
            auto dst = static_cast<uint8_t *>(t->data) + first * pitch;
            auto data = reinterpret_cast<const uint8_t *>(src);
            const int width = t->ne[0];
            if (t->type == GGML_TYPE_Q4_K && t->ne[2] > 1) {
                pack_affine<false, true>(dst, data, width, rows);
            } else if (t->type == GGML_TYPE_Q4_K) {
                auto delta = residual ? static_cast<_Float16 *>(residual->data) + first * (width / 32) : nullptr;
                pack_affine<false>(dst, data, width, rows, delta);
            } else if (t->type == GGML_TYPE_Q5_K) {
                pack_affine<true>(dst, data, width, rows);
            } else if (t->type == GGML_TYPE_Q5_0) {
                pack_q5_0(dst, data, width, rows);
            } else if (split && compact_q6(t)) {
                auto high = static_cast<uint8_t *>(t->data);
                auto low = high + t->ne[1] / 32 * 8 * compact_high;
                for (int64_t j = 0; j < rows; j += 32) {
                    for (int b = 0; b < 8; ++b) {
                        size_t i = (first + j) / 32 * 8 + b;
                        compact_tile<true>(high + i * compact_high, data + j * t->nb[1] + b * 210,
                                           t->nb[1], low + i * compact_low);
                    }
                }
            } else if (split) {
                const size_t blocks = width / 32, offset = first / 32 * blocks;
                auto high = static_cast<uint8_t *>(t->data);
                auto low = high + ((t->ne[1] + 31) / 32) * blocks * head_high;
                high += offset * head_high;
                low += offset * head_low;
                if (t->type == GGML_TYPE_Q8_0) pack_dense<true>(high, data, width, rows, low);
                else pack_q6<true>(high, data, width, rows, low);
            } else if (t->type == GGML_TYPE_Q8_0) {
                pack_dense(dst, data, width, rows);
            } else if (!t->view_src && !compact_q6(t)) {
                pack_q6(dst, data, width, rows);
            } else {
                const int blocks = width / 256;
                for (int64_t j = 0; j < rows; j += 32) {
                    for (int b = 0; b < blocks; ++b) {
                        const auto i = j / 32 * blocks + b;
                        auto q = data + j * t->nb[1] + b * 210;
                        if (t->view_src) compact_tile<false, false>(dst + i * direct_bytes, q, t->nb[1]);
                        else compact_tile(dst + i * tile_bytes, q, t->nb[1]);
                    }
                }
            }
        }
        file.release(src, rows * t->nb[1]);
    }
};

// Validate the pinned SDK's actual allocation before writing any private
// layout. Q6 uses padded N32 panels; partial Q4 uses a different SDK layout.
// SDK 0.2.7 addresses complete IME2 expert banks as a single stream
// of N32 panels. A K32 row is 16 payload bytes, an FP16 scale and a zero.
constexpr int expert_q4_bytes = 19;
bool flat_experts(Tensor t) {
    return t->type == GGML_TYPE_Q4_K && t->ne[2] > 1 && t->ne[3] == 1 &&
           t->ne[1] % 32 == 0 && t->ne[0] % 256 == 0 && ggml_is_contiguous(t);
}

size_t panel_pitch(Tensor t) {
    if ((t->type == GGML_TYPE_Q5_0 || t->type == GGML_TYPE_Q6_K) && t->view_src) {
        auto buft = ggml_backend_buffer_get_type(t->buffer);
        if (!t->extra || ggml_backend_buft_get_alloc_size(buft, t->view_src) != ggml_nbytes(t))
            throw runtime_error("unexpected flat panel layout");
        return t->nb[1];
    }
    if (flat_experts(t)) {
        auto buft = ggml_backend_buffer_get_type(t->buffer);
        const size_t groups = ggml_nelements(t) / 32;
        // Never fall back to the SDK uploader: it reserves 20 bytes per group.
        if (!t->extra || !t->view_src || ggml_backend_buft_get_alloc_size(buft, t) != groups * 20 ||
            ggml_backend_buft_get_alloc_size(buft, t->view_src) != groups * expert_q4_bytes)
            throw runtime_error("unexpected Q4_K expert layout");
        return t->ne[0] / 32 * expert_q4_bytes;
    }
    if (!t->extra) return 0;
    if (!ggml_is_matrix(t)) {
        if (t->ne[2] <= 1 || t->ne[3] != 1 || t->ne[1] % 32 || t->ne[0] % 256 ||
            !ggml_is_contiguous(t) || t->type != GGML_TYPE_Q6_K) return 0;
        auto buft = ggml_backend_buffer_get_type(t->buffer);
        if (ggml_backend_buft_get_alloc_size(buft, t) != size_t(ggml_nelements(t) / 32) * 34) return 0;
        return t->ne[0] / 32 * 34;
    }
    if (t->type != GGML_TYPE_Q6_K && t->ne[1] % 32 != 0) return 0;
    size_t pitch = t->ne[0] / 32;
    switch (t->type) {
        case GGML_TYPE_Q4_K: pitch *= 19; break;
        case GGML_TYPE_Q5_K: pitch *= 23; break;
        case GGML_TYPE_Q6_K: pitch = compact_q6(t) ? 8 * tile_bytes / 32 : pitch * 34; break;
        case GGML_TYPE_Q8_0: pitch *= 34; break;
        default: return 0;
    }
    auto buft = ggml_backend_buffer_get_type(t->buffer);
    if (!ggml_is_contiguous(t) || ggml_backend_buft_get_alloc_size(buft, t) != GGML_PAD(t->ne[1], 32) * pitch)
        throw runtime_error("unexpected SDK panel layout");
    return pitch;
}

// Head stride in token rows. On A100, power-of-two strides can put the
// concurrent K/V streams in lockstep. Choose the first measured offset
// that fits; only a single reader can use the small 8 KiB separation.
constexpr int64_t kv_pitch(int capacity, int dim, int readers) {
    const int64_t kib = 1024 / (dim * sizeof(ggml_fp16_t));
    const int64_t period = 128 * kib;
    int64_t base = capacity / period * period;
    if (capacity > base + 96 * kib) base += period;
    if (readers == 1 && capacity <= base + 8 * kib) return base + 8 * kib;
    if (capacity <= base + 72 * kib) return base + 72 * kib;
    return base + 96 * kib;
}

struct Model {
    Mapping file;
    ggml_backend_ptr device, cpu;
    std::array<int, 4> sections;
    ggml_context_ptr weights, state;
    ggml_backend_buffer_ptr packed, ime1, cache;
    std::unique_ptr<BufferGuard> guard;
    Mixer mixer = Mixer::Dense;
    int rope = GGML_ROPE_TYPE_NORMAL;
    std::vector<Memory> mem;
    int width, ffn, capacity, window, layers, physical, heads, dim;
    int groups = 0, inner = 0, channels = 0, history = 0;
    int experts = 0, active = 0, expert_width = 0, dense_lead = 0;
    int shared_width = 0;
    float expert_scale = 1.f;
    bool separate_gate = false;
    bool loop_norm = false;
    bool sdk_tiles = false;
    bool host_recurrent = false;
    int initialized_kv = 0;
    int checked_kv = 0, probe_rows = 0;
    enum class ImageOrder { None, TYXZ, ZYXT };
    ImageOrder image_order = ImageOrder::None;
    float eps, base;
    int sliding_window = 0;
    int sliding_rows = 0;
    float sliding_base = 0;
    Tensor output = nullptr;
    const char * label_source = nullptr;
    ggml_type label_type = GGML_TYPE_COUNT;
    int label_vocab = 0;
    bool split_head = false;
    bool lookahead = false;
    bool nextn = false;
    Memory prediction;
    bool mixed_kv = false;
    bool ring_kv = false;
    std::vector<Tensor> paired;
    std::map<Tensor, Tensor> residuals;
    int head_layers = 0, head_ffn = 0;
    float head_eps = 0;
    std::vector<int> encoder_kv;
    Tensor zero = nullptr;
    Tensor residual(Tensor weight) const {
        auto it = residuals.find(weight);
        return it == residuals.end() ? nullptr : it->second;
    }
    const char * embeddings;
    size_t embedding_stride;
    ggml_to_float_t unpack;

    void layout_state(const std::vector<int> & kv, int readers, bool accel, bool encoder, bool classifier, int reply_limit) {
        if (sliding_window)
            sliding_rows = std::getenv("K3_SWA_RING") ? std::min(capacity, GGML_PAD(sliding_window + batch, bucket)) : capacity;
        const bool pack_keys = accel && !sliding_window && (mixed_kv || readers == 1 || capacity >= 8192);
        state = arena((ring_kv ? 4 : pack_keys ? 3 : 2) * layers + (nextn ? 2 : 0));
        if (nextn) {
            prediction.k = ggml_new_tensor_2d(state.get(), GGML_TYPE_F16, kv.back() * dim, bucket);
            prediction.v = ggml_dup_tensor(state.get(), prediction.k);
        }
        // Padding belongs to the allocation, never to the attention span.
        if (encoder) {
            if (!std::all_of(kv.end() - head_layers, kv.end(), [&](int k){ return k == heads; }))
                throw runtime_error("expected full decision head attention");
            zero = classifier ? ggml_new_tensor_1d(state.get(), GGML_TYPE_F32, width)
                              : ggml_new_tensor_2d(state.get(), GGML_TYPE_F32, history, width);
        }
        const int64_t pitch = kv_pitch(capacity, dim, readers);
        for (int i = 0; !encoder && i < layers; ++i) {
            auto & m = mem[i];
            m.packed = nullptr;
            if (kv[i]) {
                const bool pack = pack_keys && decode_gqa(dim, heads, kv[i], mixer == Mixer::DeltaNet);
                if (ring_kv) {
                    const bool g16 = (dim == 64 || dim == 128) && heads == 16 * kv[i];
                    if (readers != kv8::readers || (!pack && !g16) || kv[i] < 2)
                        throw runtime_error("compact KV8 requires eight A100s and G2/G4/G8/G16 with at least two KV heads throughout");
                    m.k = ggml_new_tensor_3d(state.get(), GGML_TYPE_F16, dim, kv8::ring_rows, kv[i]);
                    m.v = ggml_dup_tensor(state.get(), m.k);
                    m.packed = ggml_new_tensor_1d(state.get(), GGML_TYPE_I32, 1);
                    // Each head holds contiguous K then V. Both planes are
                    // 256-byte aligned; the newest full tile stays in the ring.
                    const int tiles = std::max(1, kv8::cold_rows(capacity) / 64);
                    const int bytes = tiles * (kv8::packed_bytes(dim, true) + kv8::packed_bytes(dim, false));
                    m.prefix = ggml_new_tensor_2d(state.get(), GGML_TYPE_I8, bytes, kv[i]);
                    continue;
                }
                m.k = (!m.sliding || sliding_rows == capacity) && accel && (pack || capacity >= 8192) && kv[i] > 1
                    ? ggml_new_tensor_3d(state.get(), GGML_TYPE_F16, dim, pitch, kv[i])
                    : ggml_new_tensor_2d(state.get(), GGML_TYPE_F16, kv[i] * dim, m.sliding ? sliding_rows : capacity);
                m.v = ggml_dup_tensor(state.get(), m.k);
                // In-place formats need whole tiles in every split, including
                // the last (possibly truncated) view of the actual allocation.
                const int chunks = std::max(1, readers / kv[i]);
                const bool aligned = chunks == 1 || (bucket % (64 * chunks) == 0 && capacity % (64 * chunks) == 0);
                // Eight A100s can stream G2 and unsplit G4 directly. Wide
                // G4 heads also sustain this rate with split KV. Avoid a
                // full prefix rewrite on the first decode in these cases.
                const bool saturated = readers == 8 && (heads == 2 * kv[i] ||
                    (heads == 4 * kv[i] && (kv[i] >= readers || dim == 256)));
                // With four readers per KV head the small decode saving
                // cannot repay packing and restoring K for a short turn.
                const bool short_turn = chunks == 4 && reply_limit > 0 && reply_limit <= 16;
                // A two-word descriptor marks in-place INT8 K and V rather
                // than just transposed K. Only single-row decode consumes it.
                if (mixed_kv && readers == kv8::readers && aligned && pack && kv[i] > 1 && heads <= 4 * kv[i])
                    m.packed = ggml_new_tensor_1d(state.get(), GGML_TYPE_I32, kv8::descriptor_words);
                else if (pack && kv[i] > 1 && aligned && !saturated && !short_turn)
                    m.packed = ggml_new_tensor_1d(state.get(), GGML_TYPE_I32, 1);
            } else {
                m.conv = ggml_new_tensor_2d(state.get(), GGML_TYPE_F32, history, channels);
                if (mixer == Mixer::DeltaNet) {
                    m.delta = ggml_new_tensor_3d(state.get(), GGML_TYPE_F32, state_dim, state_dim, groups);
                }
            }
        }
    }

    enum class Use { Standard, Chat, Plan, Encoder };

    Model(const char * path, int capacity, int vocab, Decoder::Backend backend, int reply_limit, Use use)
        : file(path), capacity(capacity) {
        const bool planning = use == Use::Plan;
        const char * setting = std::getenv("K3_KV8");
        const string_view kv_mode = setting ? setting : "";
        const bool force_kv8 = kv_mode == "compact" || kv_mode == "1";
        const bool accel = backend == Decoder::Backend::Spacemit;
        device.reset(ggml_backend_init_by_name(accel ? "SPACEMIT0" : "CPU", nullptr));
        if (accel) cpu.reset(ggml_backend_cpu_init());
        if (!device || (accel && !cpu)) throw runtime_error("requested backend unavailable");
        if (!accel) ggml_backend_cpu_set_n_threads(device.get(), 1);
        ggml_context * raw = nullptr;
        gguf_context_ptr meta(gguf_init_from_file(path, {true, &raw}));
        ggml_context_ptr tensors(raw);
        if (!meta || !raw) throw runtime_error("invalid GGUF metadata");
        auto key = [&](const char * name, gguf_type type) {
            int64_t id = gguf_find_key(meta.get(), name);
            if (id < 0 || gguf_get_kv_type(meta.get(), id) != type) throw runtime_error(string("bad key: ") + name);
            return id;
        };
        string family = gguf_get_val_str(meta.get(), key("general.architecture", GGUF_TYPE_STRING));
        if (family == "qwen35") {
            mixer = Mixer::DeltaNet;
            rope = GGML_ROPE_TYPE_IMROPE;
        } else if (family == "minicpm5_moe") {
            separate_gate = true;
            rope = GGML_ROPE_TYPE_NEOX;
        } else if (family == "lfm2" || family == "lfm2moe" || family == "lfm3" || family == "qwen3") {
            if (family != "qwen3") mixer = Mixer::ShortConv;
            rope = GGML_ROPE_TYPE_NEOX;
        } else if (family != "llama" && family != "nanbeige") {
            throw runtime_error("unsupported architecture: " + family);
        }
        auto field = [&](const char * name, gguf_type type) { return key((family + "." + name).c_str(), type); };
        auto has = [&](const char * name) { return gguf_find_key(meta.get(), (family + "." + name).c_str()) >= 0; };
        auto number = [&](const char * name) { return int(gguf_get_val_u32(meta.get(), field(name, GGUF_TYPE_UINT32))); };
        auto real = [&](const char * name) { return gguf_get_val_f32(meta.get(), field(name, GGUF_TYPE_FLOAT32)); };
        bool causal = !has("attention.causal") || gguf_get_val_bool(meta.get(), field("attention.causal", GGUF_TYPE_BOOL));
        const bool encoder = planning ? !causal : use == Use::Encoder;
        if (gguf_find_key(meta.get(), "prism.hadamard.version") >= 0 || has("rope.scaling.type") ||
            has("rope.scale_linear") || has("rope.scaling.factor") || has("rope.scaling.attn_factor") ||
            (family != "lfm3" && has("attention.sliding_window")) ||
            (family != "lfm2moe" && !separate_gate && has("expert_count")) ||
            has("attention.scale") || has("logit_scale") ||
            (encoder ? causal || (family != "lfm2" && family != "lfm3") : !causal))
            throw runtime_error("incompatible attention mode, weight rotation or RoPE");
        width = number("embedding_length");
        const bool classifier = encoder && family == "lfm2";
        if (!classifier) ffn = number("feed_forward_length");
        heads = number("attention.head_count");
        window = number("context_length");
#ifdef K3_SCREENED
        const int requested = capacity;
        const int ceiling = std::min(window, encoder ? 16384 : 262144);
        if (planning) this->capacity = capacity = std::min(requested, ceiling);
#endif
        eps = real("attention.layer_norm_rms_epsilon");
        base = has("rope.freq_base") ? real("rope.freq_base") : 10000.f;
        int mtp = has("nextn_predict_layers") ? number("nextn_predict_layers") : 0;
        physical = number("block_count");
        if (classifier) {
            head_layers = number("decision.block_count");
            head_eps = real("attention.layer_norm_epsilon");
            auto sizes = field("feed_forward_length", GGUF_TYPE_ARRAY);
            if (head_layers < 1 || head_layers >= physical || physical > 48 || !(head_eps > 0) ||
                gguf_get_arr_type(meta.get(), sizes) != GGUF_TYPE_INT32 ||
                gguf_get_arr_n(meta.get(), sizes) != size_t(physical) || force_kv8)
                throw runtime_error("invalid decision head or incompatible KV8 mode");
            auto widths = static_cast<const int32_t *>(gguf_get_arr_data(meta.get(), sizes));
            ffn = widths[0];
            head_ffn = widths[physical-1];
            for (int i = 0; i < physical; ++i)
                if (widths[i] != (i < physical - head_layers ? ffn : head_ffn) || widths[i] < 1 || widths[i] > 16384)
                    throw runtime_error("unsupported decision FFN widths");
        }
        if (mtp < 0 || mtp >= physical || (mtp && mixer != Mixer::DeltaNet))
            throw runtime_error("invalid prediction layer count");
        physical -= mtp;
        if (capacity < 1 || capacity > window || physical < 1 || physical > 48 || heads < 1 || heads > 64 ||
            width < 1 || width > 4096 || ffn < 1 || ffn > 16384)
            throw runtime_error("unsupported model geometry or context outside native window");
        layers = physical;
        if (family == "lfm2moe" || separate_gate) {
            experts = number("expert_count");
            active = number("expert_used_count");
            expert_width = number("expert_feed_forward_length");
            dense_lead = number("leading_dense_block_count");
            if (experts < 2 || experts > 256 || active < 1 || active > std::min(experts, 16) ||
                expert_width < 1 || expert_width > 16384 || dense_lead < 0 || dense_lead >= layers ||
                (has("expert_gating_func") && number("expert_gating_func") != 2))
                throw runtime_error("unsupported MoE router or expert geometry");
            if (separate_gate) {
                int shared = number("expert_shared_count");
                expert_scale = real("expert_weights_scale");
                if (shared < 0 || shared > 16384 / expert_width || !std::isfinite(expert_scale) ||
                    expert_scale <= 0 || !gguf_get_val_bool(meta.get(), field("expert_weights_norm", GGUF_TYPE_BOOL)))
                    throw runtime_error("unsupported MiniCPM5 MoE routing");
                shared_width = shared * expert_width;
            } else if (!has("expert_gating_func") || has("expert_shared_count") ||
                       (has("expert_weights_scale") && real("expert_weights_scale") != 1.f)) {
                throw runtime_error("unsupported LFM2 MoE routing");
            }
        }
        if (family == "nanbeige") {
            int loops = has("num_loops") ? number("num_loops") : 1;
            if (loops < 1 || loops > 48 / physical) throw runtime_error("unsupported logical layer count");
            layers *= loops;
            loop_norm = !has("skip_loop_final_norm") ||
                !gguf_get_val_bool(meta.get(), field("skip_loop_final_norm", GGUF_TYPE_BOOL));
        }
        std::vector<int> kv(layers);
        mem.resize(layers);
        if (mixer == Mixer::ShortConv) {
            auto id = field("attention.head_count_kv", GGUF_TYPE_ARRAY);
            if (gguf_get_arr_type(meta.get(), id) != GGUF_TYPE_INT32 || gguf_get_arr_n(meta.get(), id) != kv.size() ||
                width % heads != 0)
                throw runtime_error("invalid short-conv head geometry");
            std::memcpy(kv.data(), gguf_get_arr_data(meta.get(), id), kv.size() * sizeof(int));
            channels = width;
            dim = width / heads;
            if (family == "lfm3") {
                sliding_window = number("attention.sliding_window");
                sliding_base = real("rope.freq_base_swa");
                auto pattern = field("attention.sliding_window_pattern", GGUF_TYPE_ARRAY);
                if (number("shortconv.l_cache") != 7 || dim != 128 || number("attention.key_length") != dim ||
                    number("attention.value_length") != dim || sliding_window < 1 || !(sliding_base > 0) ||
                    gguf_get_arr_type(meta.get(), pattern) != GGUF_TYPE_BOOL || gguf_get_arr_n(meta.get(), pattern) != kv.size())
                    throw runtime_error("unsupported LFM3 geometry");
                auto flags = static_cast<const uint8_t *>(gguf_get_arr_data(meta.get(), pattern));
                for (int i = 0; i < layers; ++i) {
                    if (flags[i] && !kv[i]) throw runtime_error("sliding window on convolution layer");
                    mem[i].sliding = flags[i];
                    const auto prefix = "blk." + std::to_string(i) + ".";
                    auto present = [&](const char * name) { return ggml_get_tensor(raw, (prefix + name).c_str()) != nullptr; };
                    mem[i].sandwich = present("post_attention_norm.weight");
                    if (mem[i].sandwich != present("post_ffw_norm.weight"))
                        throw runtime_error("incomplete LFM3 post norms: " + prefix);
                }
                // Match llama's per-sequence SWA ring. SET_ROWS writes the entire
                // incoming batch before the first query consumes its history.
                if (sliding_window > window || sliding_window > 262144 ||
                    std::none_of(mem.begin(), mem.end(), [](const Memory & m) { return m.sliding; }))
                    throw runtime_error("invalid LFM3 sliding window");
                history = 6;
                if (force_kv8) throw runtime_error("KV8 does not support sliding attention");
            } else {
                if (number("shortconv.l_cache") != 3 || dim != 64)
                    throw runtime_error("expected 64-wide heads and three-tap causal convolution");
                // A zero oldest tap enables the SDK's fused four-tap convolution.
                history = encoder ? 0 : accel ? 3 : 2;
            }
        } else {
            // GGUF defaults both head lengths independently to embedding / heads.
            dim = has("attention.key_length") ? number("attention.key_length") : width / heads;
            int value = has("attention.value_length") ? number("attention.value_length") : width / heads;
            std::fill(kv.begin(), kv.end(), has("attention.head_count_kv") ? number("attention.head_count_kv") : heads);
            if (value != dim || kv.front() <= 0 || (dim != 64 && dim != 128 && dim != 256))
                throw runtime_error("invalid or unsupported KV geometry");
        }
        if (mixer == Mixer::DeltaNet) {
            auto parts = field("rope.dimension_sections", GGUF_TYPE_ARRAY);
            if (gguf_get_arr_type(meta.get(), parts) != GGUF_TYPE_INT32 || gguf_get_arr_n(meta.get(), parts) != sections.size())
                throw runtime_error("invalid RoPE sections");
            std::memcpy(sections.data(), gguf_get_arr_data(meta.get(), parts), sizeof(sections));
            if (sections != std::array<int, 4>{11, 11, 10, 0}) throw runtime_error("unsupported RoPE sections");
            if (width == 1024) {
                if (!has("rope.section_order")) image_order = ImageOrder::TYXZ;
                else if (string_view(gguf_get_val_str(meta.get(), field("rope.section_order", GGUF_TYPE_STRING))) == "zyxt")
                    image_order = ImageOrder::ZYXT;
            }
            groups = number("ssm.time_step_rank");
            inner = number("ssm.inner_size");
            history = 3;
            if ((groups != 16 && groups != 32) ||
                dim != 256 || number("rope.dimension_count") != 64 || number("ssm.conv_kernel") != history + 1 ||
                inner != groups * state_dim || number("ssm.state_size") != state_dim ||
                number("ssm.group_count") != key_groups)
                throw runtime_error("unsupported gated delta or rotary dimensions");
            channels = 2 * key_width + inner;
            if (has("attention.recurrent_layers")) {
                auto id = field("attention.recurrent_layers", GGUF_TYPE_ARRAY);
                if (gguf_get_arr_type(meta.get(), id) != GGUF_TYPE_BOOL || gguf_get_arr_n(meta.get(), id) != size_t(layers + mtp))
                    throw runtime_error("invalid recurrent layer map");
                auto flags = static_cast<const uint8_t *>(gguf_get_arr_data(meta.get(), id));
                for (int i = 0; i < layers; ++i) if (flags[i]) kv[i] = 0;
            } else {
                int interval = has("full_attention_interval") ? number("full_attention_interval") : 4;
                if (interval < 1) throw runtime_error("invalid attention interval");
                for (int i = 0; i < layers; ++i) if ((i + 1) % interval) kv[i] = 0;
            }
        } else if (has("rope.dimension_count") && number("rope.dimension_count") != dim) {
            throw runtime_error("expected full-head RoPE");
        }
        if (std::none_of(kv.begin(), kv.end(), [](int k){ return k > 0; }))
            throw runtime_error("invalid attention geometry");
        for (int k : kv) if (k < 0 || (k && heads % k)) throw runtime_error("invalid KV head count");
        paired.resize(layers);

        // Flat storage keeps private panels at GGUF size instead of
        // reserving the SDK's Q8_0 repack. Leave vocabulary layouts intact.
        const bool direct = accel && std::getenv("K3_Q6_DIRECT");
        auto flat_panel = [&](Tensor t) {
            if (accel && flat_experts(t)) return true;
            return accel && ggml_is_matrix(t) && t->ne[1] % 32 == 0 &&
                   (t->type == GGML_TYPE_Q5_0 || (direct && t->type == GGML_TYPE_Q6_K &&
                    string_view(t->name).starts_with("blk.") && t->ne[0] / 32 * 288 <= (384 << 10)));
        };
        const bool correct = accel && std::getenv("K3_Q41_CORRECT");
        auto corrected = [&](Tensor t) {
            return correct && t->type == GGML_TYPE_Q4_K && ggml_is_matrix(t) &&
                   t->ne[1] % 32 == 0 && string_view(t->name).starts_with("blk.");
        };
        auto narrow = [&](Tensor t) {
            return accel && sliding_window && heads == 16 && t->type == GGML_TYPE_Q4_K &&
                   t->ne[0] == width && t->ne[1] == heads && ggml_is_matrix(t) &&
                   string_view(t->name).ends_with(".attn_gate.weight");
        };
        size_t count = gguf_get_n_tensors(meta.get());
        if (accel) {
            for (Tensor t = ggml_get_first_tensor(raw); t; t = ggml_get_next_tensor(raw, t))
                count += flat_panel(t) || corrected(t) || narrow(t);
        }
        // Verification requires matching M1/M4 reductions and a way to
        // commit just a prefix of each layer's state.
        const bool full_moe = experts && mixer == Mixer::Dense && dim == 128 &&
            std::all_of(kv.begin(), kv.end(), [&](int k) { return k >= 2 && heads == 16 * k; });
        lookahead = accel && !sliding_window && (full_moe || (!experts &&
            std::all_of(kv.begin(), kv.end(), [&](int k) {
                return k ? decode_gqa(dim, heads, k, mixer == Mixer::DeltaNet) : mixer != Mixer::Dense;
            })));
        const char * predict = std::getenv("K3_NEXTN");
        nextn = predict && string_view(predict) == "1" && (reply_limit > 0 || planning) &&
                mtp == 1 && lookahead && kv.back() && kv_mode != "1" && capacity >= bucket;
        weights = arena(count);
        const size_t start = gguf_get_data_offset(meta.get());
        auto source = [&](Tensor t) {
            auto id = gguf_find_tensor(meta.get(), t->name);
            size_t offset = gguf_get_tensor_offset(meta.get(), id);
            if (start > file.bytes || offset > file.bytes - start || ggml_nbytes(t) > file.bytes - start - offset)
                throw runtime_error(string("truncated weight: ") + t->name);
            return file.data + start + offset;
        };
        // Row lookup always uses the original GGUF, never a packed IME2 tensor.
        Tensor table = ggml_get_tensor(raw, "token_embd.weight");
        if (!table || !ggml_is_matrix(table) || table->ne[0] != width || table->ne[1] != vocab)
            throw runtime_error("bad weight: token_embd.weight");
        embeddings = source(table);
        embedding_stride = table->nb[1];
        unpack = ggml_get_type_traits(table->type)->to_float;
        if (!unpack) throw runtime_error("unsupported embedding type");

        // Only pack the table if it doubles as the vocabulary projection.
        Tensor head = ggml_get_tensor(raw, "output.weight");
        if (encoder && !classifier) {
            Tensor projection = head ? head : table;
            if (!ggml_is_matrix(projection) || projection->ne[0] != width || projection->ne[1] != vocab)
                throw runtime_error("bad decision projection");
            label_source = source(projection);
            label_type = projection->type;
            label_vocab = vocab;
        }
        if (accel && groups == 16) {
            for (int i = 0; i < layers; ++i) {
                if (kv[i]) continue;
                string prefix = "blk." + std::to_string(i) + ".ssm_";
                auto a = ggml_get_tensor(raw, (prefix + "alpha.weight").c_str());
                auto b = ggml_get_tensor(raw, (prefix + "beta.weight").c_str());
                if (a && b && a->type == GGML_TYPE_Q4_K && b->type == a->type &&
                    ggml_is_matrix(a) && a->ne[0] == width && a->ne[1] == groups && ggml_are_same_shape(a, b)) {
                    paired[i] = ggml_new_tensor_2d(weights.get(), a->type, width, 2 * groups);
                    ggml_set_name(paired[i], (prefix + "pair.weight").c_str());
                }
            }
        }
        for (Tensor t = ggml_get_first_tensor(raw); t; t = ggml_get_next_tensor(raw, t)) {
            if ((encoder || head) && t == table) continue;
            if (label_source && t == head) continue;
            int i;
            if (sscanf(t->name, "blk.%d.", &i) == 1) {
                if (i >= physical + int(nextn)) continue;
                if (i >= 0 && i < physical && paired[i] && (string_view(t->name).ends_with(".ssm_alpha.weight") ||
                                            string_view(t->name).ends_with(".ssm_beta.weight"))) continue;
            }
            const string_view name(t->name);
            if ((!classifier && name.ends_with(".bias") && !(mixer == Mixer::DeltaNet && name.ends_with(".ssm_dt.bias")) &&
                 !(experts && name.ends_with(".exp_probs_b.bias"))) ||
                (name.ends_with("rope_freqs.weight") && !(sliding_window && name == "rope_freqs.weight")) ||
                name.ends_with("rope_factors_long.weight") ||
                name.ends_with("rope_factors_short.weight") ||
                ((rope == GGML_ROPE_TYPE_NORMAL || separate_gate) &&
                 (name.ends_with(".attn_q_norm.weight") || name.ends_with(".attn_k_norm.weight"))))
                throw runtime_error("unsupported weight: " + string(name));
            if (narrow(t)) {
                narrow_gate(weights.get(), t);
                continue;
            }
            if (accel && mixer == Mixer::ShortConv && history == 3 && name.ends_with(".shortconv.conv.weight")) {
                if (t->type != GGML_TYPE_F32 || t->ne[0] != 3 || t->ne[1] != width || !ggml_is_matrix(t))
                    throw runtime_error("invalid short convolution weights");
                auto padded = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, 4, width);
                ggml_set_name(padded, t->name);
            } else {
                if (lookahead && ggml_is_matrix(t) && t->ne[1] > 1 && name.starts_with("blk.") &&
                    t->type != GGML_TYPE_Q4_K && t->type != GGML_TYPE_Q6_K && t->type != GGML_TYPE_Q8_0 &&
                    !(full_moe && t->type == GGML_TYPE_F32 && name.ends_with(".ffn_gate_inp.weight")) &&
                    !(mixer == Mixer::DeltaNet && (t->type == GGML_TYPE_Q5_K ||
                      (t->type == GGML_TYPE_F32 && (name.ends_with(".ssm_conv1d.weight") ||
                       name.ends_with(".ssm_alpha.weight") || name.ends_with(".ssm_beta.weight"))))))
                    lookahead = false;
                if (flat_panel(t) && t->type == GGML_TYPE_Q5_0) {
                    auto storage = ggml_new_tensor_1d(weights.get(), t->type, ggml_nelements(t));
                    ggml_set_name(ggml_reshape_2d(weights.get(), storage, t->ne[0], t->ne[1]), t->name);
                } else if (flat_panel(t)) {
                    // Raw backing avoids SDK padding on Q6_K matrices and
                    // the unused trailing reservation on Q4_K expert banks.
                    size_t bytes = flat_experts(t) ? ggml_nelements(t) / 32 * expert_q4_bytes : ggml_nbytes(t);
                    auto storage = ggml_new_tensor_1d(weights.get(), GGML_TYPE_I8, bytes);
                    auto matrix = ggml_dup_tensor(weights.get(), t);
                    matrix->view_src = storage;
                    ggml_set_name(matrix, t->name);
                } else {
                    auto weight = ggml_dup_tensor(weights.get(), t);
                    ggml_set_name(weight, t->name);
                    if (corrected(t))
                        residuals.emplace(weight, ggml_new_tensor_1d(weights.get(), GGML_TYPE_F16, ggml_nelements(t) / 32));
                }
            }
        }
        if (!encoder) output = weight(head ? head->name : table->name, width, vocab);
        if (backend == Decoder::Backend::Ime1) {
            if (!k3_x100_pack_panels) throw runtime_error("outdated X100 backend; run ./k3.sh build-x100");
            host_recurrent = true;
            // The SDK repacker only handles complete N16 panels. Allocate
            // these first; the ordinary CPU allocator skips assigned tensors.
            std::vector<Tensor> panels;
            for (Tensor t = ggml_get_first_tensor(weights.get()); t; t = ggml_get_next_tensor(weights.get(), t)) {
                if (ggml_is_matrix(t) && t->ne[1] % 16 == 0 &&
                    (t->type == GGML_TYPE_Q4_K || t->type == GGML_TYPE_Q8_0)) panels.push_back(t);
            }
            if (!panels.empty()) {
                ime1.reset(ggml_backend_buft_alloc_buffer_n(k3_x100_buft(), panels.data(), panels.size()));
                if (!ime1 || std::any_of(panels.begin(), panels.end(), [](Tensor t) { return !t->extra; }))
                    throw runtime_error("cannot allocate IME1 panels");
                ggml_backend_buffer_set_usage(ime1.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        const char * workers = std::getenv("GGML_SPACEMIT_WORKERS");
        const int readers = workers ? std::atoi(workers) : 8;
        sdk_tiles = accel && readers == 8;
        // Select once: max_context must describe the same layout as the request.
        const bool auto_compact = !setting && (planning || use == Use::Chat) && sdk_tiles &&
            !encoder && !sliding_window && full_moe && capacity >= 8192;
        ring_kv = auto_compact || (accel && kv_mode == "compact");
        mixed_kv = ring_kv || (accel && kv_mode == "1");
        const char * cache_mode = encoder ? "none" : ring_kv ? "compact" : mixed_kv ? "mixed" : "fp16";
        static_assert(2 * batch + 127 <= kv8::ring_rows);
        layout_state(kv, readers, accel, encoder, classifier, reply_limit);
        if (mixed_kv && std::none_of(mem.begin(), mem.end(), [](const Memory & m) { return m.compressed() || m.prefix; }))
            throw runtime_error("K3_KV8 requires eight A100s and aligned G2/G4 KV heads");
#ifdef K3_SCREENED
        if (!sdk_tiles) throw runtime_error("screening requires eight A100s");
        {
            ScreenPlan plan(device.get(), weights.get());
            auto measure = [&](int rows) {
                // Full-prompt attention keeps a dense F16 mask alongside the live
                // residual, projections and gated FFN. No persistent KV allocation.
                size_t scratch = 0;
                if (encoder) {
                    size_t n = std::min(rows, 16384);
                    size_t masks = classifier ? 2*n : 4*GGML_PAD(n, 256);
                    scratch = n * (masks + sizeof(float) * (4*width + 3*std::max(ffn, head_ffn)));
                } else if (ring_kv && experts) {
                    // Compact KV keeps the bulk and final prefill graphs alive
                    // together. Budget routed activations for both independently
                    // of the SDK's fixed allowance for ordinary decoder scratch.
                    scratch = 2 * sizeof(float) * batch * active * (width + 3 * expert_width);
                }
                plan.layout(state.get(), scratch);
            };
            measure(capacity);
            if (planning) {
                const size_t required = plan.required, state_bytes = plan.state;
                const bool fits = requested == capacity && plan.fits();
                // Only the metadata arena changes. Reuse the weight layout,
                // backend and budget snapshot across the entire search.
                int step = 1;
                if (mixed_kv && !ring_kv) {
                    step = bucket;
                    for (int i = 0; i < layers; ++i) if (mem[i].compressed()) {
                        int chunks = std::max(1, readers / kv[i]);
                        step = std::min(step, chunks == 1 ? 1 : 64 * chunks);
                    }
                }
                int lo = 0, hi = ceiling / step;
                while (lo < hi) {
                    const int mid = lo + (hi - lo + 1) / 2;
                    this->capacity = mid * step;
                    if (!encoder) layout_state(kv, readers, accel, encoder, classifier, reply_limit);
                    measure(this->capacity);
                    if (plan.fits()) lo = mid;
                    else hi = mid - 1;
                }
                std::printf("fits=%s context=%d max_context=%d sized_context=%d weights=%zu state=%zu "
                            "required_MiB=%zu budget_MiB=%zu available_MiB=%zu kv=%s\n",
                            fits ? "yes" : "no", requested, lo * step, capacity, plan.weights, state_bytes,
                            required >> 20, plan.budget >> 20, plan.available >> 20, cache_mode);
                return;
            }
            ScreenedMemory memory;
            auto pool = memory.reserve(device.get(), plan, file.fd);
            guard = std::make_unique<BufferGuard>(device.get());
            guard->screened = memory;
            guard->check("pool", pool.get());
            guard->check("workspace");
        }
#endif
        if (encoder) encoder_kv = std::move(kv);
        close(file.fd);
        file.fd = -1;
        packed.reset(ggml_backend_alloc_ctx_tensors(weights.get(), device.get()));
        if (!packed) throw runtime_error("cannot allocate weights");
        if (!guard && accel && std::getenv("K3_GUARD_BUFFERS"))
            guard = std::make_unique<BufferGuard>(device.get());
        if (guard) guard->check("weights", packed.get());
        ggml_backend_buffer_set_usage(packed.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<char> pair_data;
        std::vector<float> padded;
        std::vector<Upload> uploads;
        for (Tensor t = ggml_get_first_tensor(weights.get()); t; t = ggml_get_next_tensor(weights.get(), t)) {
            // Only the named matrix view receives the upload.
            if (!t->name[0] && (t->type == GGML_TYPE_Q5_0 || t->type == GGML_TYPE_I8 || t->type == GGML_TYPE_F16)) continue;
            if (narrow(t)) {
                auto src = source(t);
                pack_gate(t, src);
                file.release(src, ggml_nbytes(t));
                continue;
            }
            if (string_view(t->name).ends_with(".ssm_pair.weight")) {
                attach_narrow(t);
                string prefix(t->name, std::strlen(t->name) - std::strlen("pair.weight"));
                pair_data.resize(ggml_nbytes(t));
                const size_t half = pair_data.size() / 2;
                for (int j = 0; j < 2; ++j) {
                    auto part = ggml_get_tensor(raw, (prefix + (j ? "beta.weight" : "alpha.weight")).c_str());
                    auto src = source(part);
                    std::memcpy(pair_data.data() + j * half, src, half);
                    file.release(src, half);
                }
                ggml_backend_tensor_set(t, pair_data.data(), 0, pair_data.size());
                continue;
            }
            if (accel && mixer == Mixer::ShortConv && history == 3 && string_view(t->name).ends_with(".shortconv.conv.weight")) {
                auto original = ggml_get_tensor(raw, t->name);
                auto taps = source(original);
                padded.resize(4 * width);
                for (int j = 0; j < width; ++j)
                    std::memcpy(&padded[4*j+1], taps + j * original->nb[1], 3 * sizeof(float));
                ggml_backend_tensor_set(t, padded.data(), 0, ggml_nbytes(t));
                file.release(taps, ggml_nbytes(original));
                continue;
            }
            const char * src = source(t);
            if (backend == Decoder::Backend::Ime1 && ggml_is_matrix(t) && t->ne[1] >= 4 &&
                (t->type == GGML_TYPE_Q5_K || t->type == GGML_TYPE_Q6_K)) {
                k3_x100_pack_panels(t, src);
                file.release(src, ggml_nbytes(t));
                continue;
            }
            size_t pitch = accel ? panel_pitch(t) : 0;
            // One bound per N32 tile in private TCM, even with one worker.
            const bool split = pitch && t == output && reply_limit > 0 &&
                               vocab >= 128 && vocab <= (1 << 21) &&
                               (t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_Q6_K);
            if (t->ne[2] > 1) {
                if (pitch && sdk_tiles) attach_gemv(t, false);
            } else if (split) {
                attach_split_head(t, compact_q6(t));
                split_head = true;
            } else if (pitch && (t->type != GGML_TYPE_Q4_K || (t->ne[0] >= 1024 && t->ne[1] >= 1024))) {
                // Small Q4 projections don't amortize private activation packing.
                attach_gemv(t, compact_q6(t));
            }
            const int64_t rows = ggml_nrows(t);
            // Only our direct packers can split a tensor. Each chunk owns
            // complete panels and drops only its fully consumed source pages.
            const int64_t chunk = pitch ? 4096 : rows;
            Tensor delta = residual(t);
            if (delta && !pitch) throw runtime_error("expected Q41 layout for offset correction");
            for (int64_t first = 0; first < rows; first += chunk)
                uploads.push_back({t, src + first * t->nb[1], first, std::min(chunk, rows - first), pitch, split, delta});
        }
        #pragma omp parallel for schedule(dynamic) if(accel)
        for (size_t i = 0; i < uploads.size(); ++i) uploads[i].run(file);
        madvise(const_cast<char *>(file.data), file.bytes, MADV_DONTNEED);
        // G16 matches the single-step query groups only on the compact path.
        lookahead = lookahead && sdk_tiles && split_head && (ring_kv || (!mixed_kv && !experts));
        if (correct) fprintf(stderr, "Q41 offset correction: %zu matrices\n", residuals.size());

        cache.reset(ggml_backend_alloc_ctx_tensors(state.get(), device.get()));
        if (!cache) throw runtime_error("cannot allocate sequence state");
        if (guard) {
            // Reserve stable addresses for the native context, but only
            // fault in K/V as needed. Keep at least a preflight-sized
            // working set across all heads, rounded to whole graph buckets.
            const size_t row = 2 * sizeof(ggml_fp16_t) * dim * std::accumulate(kv.begin(), kv.end(), size_t(0));
            const size_t target = 32u << 20;
            probe_rows = row ? GGML_PAD((target + row - 1) / row, bucket) : capacity;
            if (ring_kv || capacity <= 2 * probe_rows) {
                guard->check("state", cache.get());
                checked_kv = capacity;
            } else {
                check_kv(probe_rows);
            }
        }
        if (nextn) {
            if (!lookahead) throw runtime_error("NextN requires a verified split head");
            for (auto t : {prediction.k, prediction.v}) ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
            fprintf(stderr, "NextN: verified drafts, %d KV rows\n", bucket);
        }
        if (encoder) ggml_backend_tensor_memset(zero, 0, 0, ggml_nbytes(zero));
        else clear_recurrent();
        size_t bytes = ggml_backend_buffer_get_size(packed.get());
        if (ime1) bytes += ggml_backend_buffer_get_size(ime1.get());
        fprintf(stderr, "%s weights=%zu state=%zu bytes kv=%s\n", ggml_backend_name(device.get()), bytes,
                ggml_backend_buffer_get_size(cache.get()), cache_mode);
    }

    void clear_recurrent() {
        // Discarded INT8 tiles can encode FP16 NaNs in the next masked tail.
        if (mixed_kv) initialized_kv = 0;
        for (auto & m : mem) {
            for (auto t : {m.delta, m.conv, m.packed}) if (t) ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
        }
    }

    // The SDK prefill kernel expects ordinary token rows. Restore all
    // layers with one X100 team, only on the first batch after decode.
    void unpack_keys() {
        if (std::none_of(mem.begin(), mem.end(), [](const Memory & m) { return m.packed_rows(); })) return;
        #pragma omp parallel num_threads(8)
        {
            for (const auto & m : mem) {
                const int rows = m.packed_rows();
                if (!rows) continue;
                if (dim == 64) m.unpack<64>(rows);
                else if (dim == 128) m.unpack<128>(rows);
                else m.unpack<256>(rows);
            }
        }
        // Every worker must observe the same frontier until the team joins.
        for (auto & m : mem) if (m.packed) *static_cast<int32_t *>(m.packed->data) = 0;
    }

    // The probe is destructive. Advance only on success and never rewind
    // on reset: earlier rows may still contain live or transposed keys.
    void check_kv(int span) {
        if (!guard || span <= checked_kv) return;
        int end = std::max(span, checked_kv + probe_rows);
        if (capacity - end < probe_rows) end = capacity;
        guard->check_state(cache.get(), state.get(), checked_kv, end, nextn ? bucket : sliding_rows);
        checked_kv = end;
    }

    void prepare_kv(int end, int span) {
        if (span <= initialized_kv) return;
        check_kv(span);
        // SET_ROWS writes through end before attention. Only the new masked
        // tail needs initialization: a masked NaN can still poison a dot product.
        if (end < span) {
            for (auto & m : mem) {
                if (!m.k) continue;
                const int limit = m.sliding ? std::min(span, sliding_rows) : span;
                if (end >= limit) continue;
                for (auto t : {m.k, m.v}) {
                    for (int h = 0; h < t->ne[2]; ++h)
                        ggml_backend_tensor_memset(t, 0, h * t->nb[2] + end * t->nb[1], (limit - end) * t->nb[1]);
                }
            }
        }
        initialized_kv = span;
    }

    Tensor weight(const string & name, int x, int y = 1) const {
        Tensor t = ggml_get_tensor(weights.get(), name.c_str());
        if (!t || t->ne[0] != x || t->ne[1] != y || !ggml_is_matrix(t)) throw runtime_error("bad weight: " + name);
        return t;
    }
};

// Reduce [channel, route, token] without materializing weighted experts.
// Match the graph's separately rounded products and left-to-right adds.
struct ExpertMix final : ggml::spacemit::tensor_traits_base {
    bool work_size(int, const ggml_tensor *, size_t & bytes) const override { bytes = 0; return true; }
    int repack(ggml_tensor *, const void *, size_t) const override { return -1; }

    bool compute_forward(ggml::spacemit::context & ctx, Tensor op) const override {
        auto input = static_cast<const float *>(op->src[1]->data);
        auto probs = static_cast<const float *>(op->src[3]->data);
        auto ids = op->src[4];
        auto output = static_cast<float *>(op->data);
        const int d = op->ne[0], routes = op->src[1]->ne[1];
        const bool split_rows = op->ne[1] >= ctx.nth;
        const int begin = split_rows ? 0 : d * ctx.ith / ctx.nth;
        const int end = split_rows ? d : d * (ctx.ith + 1) / ctx.nth;
        for (int t = split_rows ? ctx.ith : 0; t < op->ne[1]; t += split_rows ? ctx.nth : 1) {
            auto x = input + t * routes * d;
            // Top-k is a strided view into the full argsort. Gather unbiased
            // probabilities and match SDK SUM_ROWS on one zero-padded A100 vector.
            auto row = reinterpret_cast<const uint32_t *>(static_cast<const char *>(ids->data) + t * ids->nb[1]);
            auto offsets = __riscv_vsll(__riscv_vle32_v_u32m1(row, routes), 2, routes);
            auto zero = __riscv_vfmv_v_f_f32m1(0, 32);
            auto selected = __riscv_vluxei32_v_f32m1_tu(zero, probs + t * op->src[3]->ne[0], offsets, routes);
            float total = __riscv_vfmv_f(__riscv_vfredusum(selected, zero, 32));
            float w[16];
            auto normalized = __riscv_vfdiv(selected, std::max(total, 0x1p-14f), routes);
            float scale;
            std::memcpy(&scale, op->op_params, sizeof(scale));
            if (scale != 1.f) normalized = __riscv_vfmul(normalized, scale, routes);
            __riscv_vse32(w, normalized, routes);
            for (int i = begin; i < end;) {
                const size_t vl = __riscv_vsetvl_e32m4(end - i);
                auto sum = __riscv_vfmul(__riscv_vle32_v_f32m4(x + i, vl), w[0], vl);
                for (int r = 1; r < routes; ++r) {
                    auto v = __riscv_vle32_v_f32m4(x + r*d + i, vl);
                    sum = __riscv_vfadd(sum, __riscv_vfmul(v, w[r], vl), vl);
                }
                __riscv_vse32(output + t*d + i, sum, vl);
                i += vl;
            }
        }
        return true;
    }

    Tensor build(ggml_context * c, Tensor bias, Tensor down, Tensor probs, Tensor ids, float scale) {
        // Dispatch on a private view of a resident weight, not a graph temporary.
        auto matrix = ggml_view_tensor(c, bias);
        if (ggml_backend_view_init(matrix) != GGML_STATUS_SUCCESS) throw runtime_error("cannot bind expert mix");
        matrix->extra = this;
        auto op = ggml_new_tensor_2d(c, GGML_TYPE_F32, down->ne[0], down->ne[2]);
        op->op = GGML_OP_MUL_MAT;
        op->src[0] = matrix;
        op->src[1] = down;
        op->src[3] = probs;
        op->src[4] = ids;
        std::memcpy(op->op_params, &scale, sizeof(scale));
        return ggml_set_name(op, "expert_mix");
    }
} expert_mix;

// Stream B, C and X in token order, keeping the B*X window in registers.
struct ShortConv final : ggml::spacemit::tensor_traits_base {
    bool work_size(int, const ggml_tensor *, size_t & bytes) const override { bytes = 0; return true; }
    int repack(ggml_tensor *, const void *, size_t) const override { return -1; }

    bool compute_forward(ggml::spacemit::context & ctx, Tensor op) const override {
        const int d = op->ne[0], n = op->ne[1];
        auto weights = static_cast<const float *>(op->src[0]->data);
        auto input = static_cast<const float *>(op->src[1]->data);
        auto state = static_cast<float *>(op->src[3]->data);
        auto output = static_cast<float *>(op->data);
        const int end = d * (ctx.ith + 1) / ctx.nth;
        for (int j = d * ctx.ith / ctx.nth; j < end;) {
            const size_t vl = __riscv_vsetvl_e32m1(end - j);
            if (op->src[0]->ne[0] == 3) {
                // Bidirectional encoder: one lookahead, zero on both edges.
                // Keep the SDK's separate products and center, left, right sum.
                auto w = __riscv_vlseg3e32_v_f32m1x3(weights + 3*j, vl);
                auto zero = __riscv_vle32_v_f32m1(state + j, vl);
                auto left = zero, mid = zero;
                for (int t = 0; t <= n; ++t) {
                    auto right = zero;
                    if (t < n) {
                        auto row = input + 3*d*t + j;
                        right = __riscv_vfmul(__riscv_vle32_v_f32m1(row, vl), __riscv_vle32_v_f32m1(row + 2*d, vl), vl);
                    }
                    if (t) {
                        auto sum = __riscv_vfmul(mid, __riscv_vget_f32m1(w, 1), vl);
                        sum = __riscv_vfadd(sum, __riscv_vfmul(left, __riscv_vget_f32m1(w, 0), vl), vl);
                        sum = __riscv_vfadd(sum, __riscv_vfmul(right, __riscv_vget_f32m1(w, 2), vl), vl);
                        auto gate = __riscv_vle32_v_f32m1(input + (3*t - 2)*d + j, vl);
                        __riscv_vse32(output + (t - 1)*d + j, __riscv_vfmul(gate, sum, vl), vl);
                    }
                    left = mid;
                    mid = right;
                }
                j += vl;
                continue;
            }
            // SDK 0.2.7 falls back to a scalar loop for seven causal taps.
            auto w = __riscv_vlseg7e32_v_f32m1x7(weights + 7*j, vl);
            auto h = __riscv_vlseg6e32_v_f32m1x6(state + 6*j, vl);
            auto a = __riscv_vget_f32m1(h, 0), b = __riscv_vget_f32m1(h, 1);
            auto c = __riscv_vget_f32m1(h, 2), e = __riscv_vget_f32m1(h, 3);
            auto f = __riscv_vget_f32m1(h, 4), g = __riscv_vget_f32m1(h, 5);
            for (int t = 0; t < n; ++t) {
                auto row = input + 3*d*t + j;
                auto bx = __riscv_vfmul(__riscv_vle32_v_f32m1(row, vl), __riscv_vle32_v_f32m1(row + 2*d, vl), vl);
                // Match the SDK's scalar fmadd.s chain, including the initial +0.
                auto sum = __riscv_vfmv_v_f_f32m1(0, vl);
                sum = __riscv_vfmacc(sum, a, __riscv_vget_f32m1(w, 0), vl);
                sum = __riscv_vfmacc(sum, b, __riscv_vget_f32m1(w, 1), vl);
                sum = __riscv_vfmacc(sum, c, __riscv_vget_f32m1(w, 2), vl);
                sum = __riscv_vfmacc(sum, e, __riscv_vget_f32m1(w, 3), vl);
                sum = __riscv_vfmacc(sum, f, __riscv_vget_f32m1(w, 4), vl);
                sum = __riscv_vfmacc(sum, g, __riscv_vget_f32m1(w, 5), vl);
                sum = __riscv_vfmacc(sum, bx, __riscv_vget_f32m1(w, 6), vl);
                __riscv_vse32(output + t*d + j, __riscv_vfmul(__riscv_vle32_v_f32m1(row + d, vl), sum, vl), vl);
                a = b; b = c; c = e; e = f; f = g; g = bx;
            }
            if (op->op_params[0]) {
                h = __riscv_vset(h, 0, a);
                h = __riscv_vset(h, 1, b);
                h = __riscv_vset(h, 2, c);
                h = __riscv_vset(h, 3, e);
                h = __riscv_vset(h, 4, f);
                h = __riscv_vset(h, 5, g);
                __riscv_vsseg6e32(state + 6*j, h, vl);
            }
            j += vl;
        }
        return true;
    }

    Tensor build(ggml_context * ctx, Tensor bcx, Tensor kernel, Tensor state, bool commit) {
        if (kernel->type != GGML_TYPE_F32) throw runtime_error("expected FP32 short convolution");
        auto matrix = ggml_view_tensor(ctx, kernel);
        if (ggml_backend_view_init(matrix) != GGML_STATUS_SUCCESS) throw runtime_error("cannot bind convolution");
        matrix->extra = this;
        auto op = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kernel->ne[1], bcx->ne[1]);
        op->op = GGML_OP_MUL_MAT;
        op->src[0] = matrix;
        op->src[1] = bcx;
        op->src[3] = state; // SDK applies src[2] as a post-matmul scale.
        op->op_params[0] = commit;
        return ggml_set_name(op, "shortconv");
    }
} fused_conv;

// On X100, keep the last two or three samples in registers across tokens.
// The GGML RVV path multiplies first, then reduces in tap order (not FMA).
// Each layer owns its history, including across prefill/decode plan switches.
template<int taps>
void host_convolution(Tensor dst, int, int, void *) {
    auto input = dst->src[0], history = dst->src[1], kernel = dst->src[2];
    GGML_ASSERT(input->type == GGML_TYPE_F32 && kernel->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(input) && ggml_is_contiguous(kernel));
    const auto x = static_cast<const float *>(input->data);
    auto state = static_cast<float *>(history->data);
    const auto w = static_cast<const float *>(kernel->data);
    auto out = static_cast<float *>(dst->data);
    const int64_t channels = dst->ne[0], count = channels * dst->ne[1];
    for (int64_t c = 0; c < channels;) {
        const size_t vl = __riscv_vsetvl_e32m2(channels - c);
        auto history_row = state + (taps - 1) * c;
        auto h = [&] {
            if constexpr (taps == 4) return __riscv_vlseg3e32_v_f32m2x3(history_row, vl);
            else return __riscv_vlseg2e32_v_f32m2x2(history_row, vl);
        }();
        auto k = [&] {
            if constexpr (taps == 4) return __riscv_vlseg4e32_v_f32m2x4(w + 4 * c, vl);
            else return __riscv_vlseg3e32_v_f32m2x3(w + 3 * c, vl);
        }();
        auto a = __riscv_vget_f32m2(h, 0);
        auto b = __riscv_vget_f32m2(h, 1);
        vfloat32m2_t third;
        if constexpr (taps == 4) third = __riscv_vget_f32m2(h, 2);
        for (int64_t i = c; i < count; i += channels) {
            auto v = __riscv_vle32_v_f32m2(x + i, vl);
            auto sum = __riscv_vfadd(__riscv_vfmul(a, __riscv_vget_f32m2(k, 0), vl), 0.f, vl);
            sum = __riscv_vfadd(sum, __riscv_vfmul(b, __riscv_vget_f32m2(k, 1), vl), vl);
            a = b;
            if constexpr (taps == 4) {
                sum = __riscv_vfadd(sum, __riscv_vfmul(third, __riscv_vget_f32m2(k, 2), vl), vl);
                b = third;
                third = v;
            } else b = v;
            sum = __riscv_vfadd(sum, __riscv_vfmul(v, __riscv_vget_f32m2(k, taps - 1), vl), vl);
            __riscv_vse32_v_f32m2(out + i, sum, vl);
        }
        h = __riscv_vset(h, 0, a);
        h = __riscv_vset(h, 1, b);
        if constexpr (taps == 4) __riscv_vsseg3e32(history_row, __riscv_vset(h, 2, third), vl);
        else __riscv_vsseg2e32(history_row, h, vl);
        c += vl;
    }
}

// The X100 graph owns one sequence. Update its GDN state directly instead
// of copying a full matrix into and out of the GGML output at every layer.
// Each row evolves independently. Keep 64 rows (32 KiB) hot across tokens.
void host_delta(Tensor dst, int, int, void *) {
    constexpr int block = 64, vl = 32;
    static_assert(state_dim == 4 * vl && state_dim % block == 0);
    const auto q = dst->src[0], k = dst->src[1], v = dst->src[2];
    const auto gate = static_cast<const float *>(dst->src[3]->data);
    const auto beta = static_cast<const float *>(dst->src[4]->data);
    auto state = static_cast<float *>(dst->src[5]->data);
    auto out = static_cast<float *>(dst->data);
    const int groups = v->ne[1], n = v->ne[2];
    const float scale = 1.f / std::sqrt(float(state_dim));
    auto load = [](const float * p) { return __riscv_vle32_v_f32m4(p, vl); };
    const auto zero = __riscv_vfmv_v_f_f32m1(0, 1);
    for (int h = 0; h < groups; ++h) {
        float decay[batch];
        for (int t = 0; t < n; ++t) decay[t] = std::exp(gate[t * groups + h]);
        for (int base = 0; base < state_dim; base += block) {
            float * matrix = state + (h * state_dim + base) * state_dim;
            for (int t = 0; t < n; ++t) {
                auto head = [t](Tensor x, int index) {
                    return static_cast<const float *>(x->data) + t * (x->nb[2] / sizeof(float)) + index * state_dim;
                };
                const auto key = head(k, h % key_groups), query = head(q, h % key_groups);
                const auto values = head(v, h) + base;
                const int i = t * groups + h;
                auto scores = out + i * state_dim + base;
                auto k0 = load(key), k1 = load(key + vl), k2 = load(key + 2 * vl), k3 = load(key + 3 * vl);
                // Match the SDK's four successive m4 FMAs and its reduction
                // tree. Changing LMUL here changes the state on the next token.
                float delta[block];
                for (int j = 0; j < block; ++j) {
                    auto sum = __riscv_vfmv_v_f_f32m4(0, vl);
                    auto predict = [&](int offset, vfloat32m4_t keys) {
                        float * p = matrix + j * state_dim + offset;
                        auto x = __riscv_vfmul(load(p), decay[t], vl);
                        __riscv_vse32(p, x, vl);
                        sum = __riscv_vfmacc(sum, keys, x, vl);
                    };
                    predict(0, k0);
                    predict(vl, k1);
                    predict(2 * vl, k2);
                    predict(3 * vl, k3);
                    delta[j] = (values[j] - __riscv_vfmv_f(__riscv_vfredusum(sum, zero, vl))) * beta[i];
                }
                for (int j = 0; j < block; ++j) {
                    auto sum = __riscv_vfmv_v_f_f32m4(0, vl);
                    auto update = [&](int offset, vfloat32m4_t keys) {
                        float * p = matrix + j * state_dim + offset;
                        auto x = __riscv_vfmacc(load(p), delta[j], keys, vl);
                        __riscv_vse32(p, x, vl);
                        sum = __riscv_vfmacc(sum, load(query + offset), x, vl);
                    };
                    update(0, k0);
                    update(vl, k1);
                    update(2 * vl, k2);
                    update(3 * vl, k3);
                    scores[j] = __riscv_vfmv_f(__riscv_vfredusum(sum, zero, vl)) * scale;
                }
            }
        }
    }
}

// SDK 0.2.7 switches to a different FP32 reduction at 16 tokens. Below
// that boundary, keep a pair of state rows in registers across the entire
// batch. Heads are independent; each worker owns its rows until the store.
struct DeltaRows final : ggml::spacemit::tensor_traits_base {
    static constexpr int chunk = 16;

    // The first token is known. For each later token retain the rounded
    // rank-one update, not a snapshot or an approximate inverse of the state.
    struct Update {
        float factor[state_dim], decay;
    };
    static Update * journal(Tensor op) {
        auto v = op->src[4];
        return reinterpret_cast<Update *>(static_cast<float *>(op->data) + state_dim * v->ne[1] * v->ne[2]);
    }

    bool work_size(int, const ggml_tensor *, size_t & bytes) const override { bytes = 0; return true; }
    int repack(ggml_tensor *, const void *, size_t) const override { return -1; }

    bool compute_forward(ggml::spacemit::context & ctx, Tensor op) const override {
        return op->ne[1] == op->src[4]->ne[2] ? run<false>(ctx, op) : run<true>(ctx, op);
    }

    template<bool verify>
    static bool run(ggml::spacemit::context & ctx, Tensor op) {
        constexpr int d = state_dim;
        const auto v = op->src[4];
        const int heads = v->ne[1], n = v->ne[2];
        const float scale = 1.f / std::sqrt(float(d));
        auto data = [&](int i) { return static_cast<float *>(op->src[i]->data); };
        auto load = [](const float * p) { return __riscv_vle32_v_f32m4(p, d); };
        auto dot = [](vfloat32m4_t a, vfloat32m4_t b) {
            auto zero = __riscv_vfmv_v_f_f32m1(0, 1);
            return __riscv_vfredusum(__riscv_vfmul(a, b, d), zero, d);
        };
        struct Step {
            const float * q, * k, * v;
            float decay, beta, kq;
        };
        GGML_ASSERT(__riscv_vsetvlmax_e32m4() == d && ctx.shared.size >= n * sizeof(Step));
        auto steps = static_cast<Step *>(ctx.shared.data);
        for (int h = ctx.ith; h < heads; h += ctx.nth) {
            float * state = data(0) + h * d * d;
            for (int t = 0; t < n; ++t) {
                auto & s = steps[t];
                const int i = t * heads + h, j = (t * key_groups + h % key_groups) * d;
                s.q = data(7) + j;
                s.k = data(3) + j;
                // V is still a view into the convolved QKV tensor.
                s.v = data(4) + t * (v->nb[2] / sizeof(float)) + h * d;
                s.decay = std::exp(data(5)[i]);
                s.beta = data(6)[i];
                s.kq = __riscv_vfmv_f(dot(load(s.k), load(s.q)));
                if constexpr (verify) {
                    if (t) journal(op)[i - heads].decay = s.decay;
                }
            }
            for (int j = 0; j < d; j += 2) {
                float * p = state + j * d;
                auto x = load(p), y = load(p + d);
                for (int t = 0; t < n; ++t) {
                    const auto & s = steps[t];
                    auto k = load(s.k), q = load(s.q);
                    x = __riscv_vfmul(x, s.decay, d);
                    y = __riscv_vfmul(y, s.decay, d);
                    auto k0 = dot(x, k), k1 = dot(y, k);
                    // Finish K reductions before allocating two more m4 products.
                    asm volatile("" :: "vr"(k0), "vr"(k1));
                    auto q0 = dot(x, q), q1 = dot(y, q);
                    const float a = (s.v[j] - __riscv_vfmv_f(k0)) * s.beta;
                    const float b = (s.v[j + 1] - __riscv_vfmv_f(k1)) * s.beta;
                    x = __riscv_vfmacc(x, a, k, d);
                    y = __riscv_vfmacc(y, b, k, d);
                    auto out = static_cast<float *>(op->data) + (t * heads + h) * d + j;
                    out[0] = (__riscv_vfmv_f(q0) + a * s.kq) * scale;
                    out[1] = (__riscv_vfmv_f(q1) + b * s.kq) * scale;
                    if constexpr (verify) {
                        if (!t) {
                            __riscv_vse32(p, x, d);
                            __riscv_vse32(p + d, y, d);
                        } else {
                            auto & u = journal(op)[(t - 1) * heads + h];
                            u.factor[j] = a;
                            u.factor[j + 1] = b;
                        }
                    }
                }
                if constexpr (!verify) {
                    __riscv_vse32(p, x, d);
                    __riscv_vse32(p + d, y, d);
                }
            }
        }
        return true;
    }

    Tensor build(ggml_context * c, Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor state,
                 std::vector<Tensor> * pending) {
        const int heads = v->ne[1], n = v->ne[2];
        // MUL_MAT dispatches on a private 2D view, never on the persistent
        // state's SDK traits. One query per token sets the output shape;
        // retain the full Q tensor for the per-head reads.
        auto matrix = ggml_reshape_2d(c, state, state_dim, heads * state_dim);
        if (ggml_backend_view_init(matrix) != GGML_STATUS_SUCCESS)
            throw runtime_error("cannot bind GDN state");
        matrix->extra = this;
        const int width = heads * state_dim;
        Tensor op;
        if (pending) {
            GGML_ASSERT(n == Decoder::verify_rows);
            const size_t extra = (n - 1) * heads * sizeof(Update) / sizeof(float);
            op = ggml_new_tensor_1d(c, GGML_TYPE_F32, n * width + extra);
            op->op = GGML_OP_MUL_MAT;
            op->src[0] = matrix;
            op->src[1] = q;
            ggml_set_output(op);
            ggml_set_output(k);
            pending->push_back(op);
        } else {
            op = ggml_mul_mat(c, matrix, ggml_view_2d(c, q, state_dim, n, q->nb[2], 0));
        }
        op->src[3] = k;
        op->src[4] = v;
        op->src[5] = gate;
        op->src[6] = beta;
        op->src[7] = q;
        return ggml_view_2d(c, op, state_dim, heads * n, state_dim * sizeof(float), 0);
    }
} delta_rows;

// One final A100 operation for all layers. The journal and normalized keys
// are graph outputs so their storage cannot be recycled before this barrier.
struct DeltaCommit final : ggml::spacemit::tensor_traits_base {
    std::vector<Tensor> pending;

    bool work_size(int, const ggml_tensor *, size_t & bytes) const override { bytes = 0; return true; }
    int repack(ggml_tensor *, const void *, size_t) const override { return -1; }

    bool compute_forward(ggml::spacemit::context & ctx, Tensor op) const override {
        const auto candidates = static_cast<const float *>(op->src[1]->data);
        const auto draft = static_cast<const int32_t *>(op->src[3]->data);
        int count = 1;
        // Match SplitHead's first-maximum rule and never read after rejection.
        for (; count < Decoder::verify_rows; ++count) {
            auto row = candidates + (count - 1) * 2 * head_readers;
            auto lane = std::max_element(row, row + head_readers) - row;
            if (row[head_readers + lane] != draft[count]) break;
        }
        if (!ctx.ith) *static_cast<float *>(op->data) = count;
        if (count == 1) return true;
        constexpr int d = state_dim;
        for (auto layer : pending) {
            const int heads = layer->src[4]->ne[1];
            auto keys = static_cast<const float *>(layer->src[3]->data);
            auto state = static_cast<float *>(layer->src[0]->data);
            auto updates = DeltaRows::journal(layer);
            for (int h = ctx.ith; h < heads; h += ctx.nth) {
                for (int j = 0; j < d; ++j) {
                    auto p = state + (h * d + j) * d;
                    auto x = __riscv_vle32_v_f32m4(p, d);
                    for (int t = 1; t < count; ++t) {
                        const auto & u = updates[(t - 1) * heads + h];
                        auto k = __riscv_vle32_v_f32m4(keys + (t * key_groups + h % key_groups) * d, d);
                        x = __riscv_vfmul(x, u.decay, d);
                        x = __riscv_vfmacc(x, u.factor[j], k, d);
                    }
                    __riscv_vse32(p, x, d);
                }
            }
        }
        return true;
    }

    Tensor build(ggml_context * c, Tensor logits, Tensor draft) {
        auto matrix = ggml_reshape_2d(c, pending.front()->src[0], state_dim, pending.front()->src[0]->ne[1]);
        if (ggml_backend_view_init(matrix) != GGML_STATUS_SUCCESS) throw runtime_error("cannot bind GDN commit");
        matrix->extra = this;
        auto op = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1);
        op->op = GGML_OP_MUL_MAT;
        op->src[0] = matrix;
        op->src[1] = logits;
        op->src[3] = draft;
        ggml_set_output(op);
        return op;
    }
};

enum class Projection { None, Logits, Candidates, Verify };

// Each plan owns its graph and scratch. K/V, convolution history and GDN state
// belong to the sequence, not to the plan. No graph rebuild per decode token.
struct Plan {
    Model & model;
    int n, span;
    Projection projection;
    ggml_context_ptr ctx = arena(graph_size, ggml_graph_overhead_custom(graph_size, false));
    ggml_context * c = ctx.get();
    ggml_cgraph * graph = ggml_new_graph_custom(c, graph_size, false);
    ggml_backend_sched_ptr sched;
    Tensor input, pos, slots, mask = nullptr, logits = nullptr, draft = nullptr;
    Tensor ring_slots = nullptr;
    Tensor sliding_mask = nullptr, sliding_slots = nullptr;
    Tensor offset_sums = nullptr;
    std::vector<std::pair<Tensor, Tensor>> pending_conv;
    DeltaCommit delta_commit;
    Tensor committed = nullptr;
    int mask_start = -1;
    bool check_workspace = false;
    string prefix;

    Tensor w(const char * name, int x, int y = 1) { return model.weight(prefix + name, x, y); }
    Tensor project(Tensor x, const char * name, int out) {
        return project(x, w(name, x->ne[0], out));
    }
    Tensor project(Tensor x, Tensor weight) {
        const int out = weight->ne[1];
        // Upload already converted dense Q6_K to Q8_0 N32 x K32.
        // Only a Q8_0 descriptor selects the SDK's cooperative prefill plan.
        if (model.sdk_tiles && x->ne[1] % 64 == 0 && out % 32 == 0 && weight->extra &&
            weight->type == GGML_TYPE_Q6_K && !weight->view_src && !compact_q6(weight)) {
            Tensor panels = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, weight->ne[0], out);
            auto buft = ggml_backend_buffer_get_type(weight->buffer);
            if (ggml_backend_buft_get_alloc_size(buft, panels) != ggml_backend_buft_get_alloc_size(buft, weight) ||
                ggml_backend_tensor_alloc(weight->buffer, panels, weight->data) != GGML_STATUS_SUCCESS)
                throw runtime_error("unexpected SDK Q8_0 panel layout");
            ggml_set_name(panels, weight->name);
            weight = panels;
        }
        auto y = ggml_mul_mat(c, weight, x);
        if (auto delta = model.residual(weight)) return correct_q41(c, delta, x, y, offset_sums);
        return y;
    }
    Tensor moe(Tensor x) {
        const int d = model.width, k = model.active, e = model.experts, h = model.expert_width;
        const int rows = x->ne[1];
        if (projection == Projection::Verify && rows > 1) {
            // Batched expert kernels change the next state even on rejection.
            // Share attention and dense projections, but route each row as M1.
            Tensor result = nullptr;
            for (int r = 0; r < rows; ++r) {
                auto row = moe(ggml_view_2d(c, x, d, 1, x->nb[1], r * x->nb[1]));
                result = r ? ggml_concat(c, result, row, 0) : row;
            }
            return ggml_reshape_2d(c, result, d, rows);
        }
        // Load balancing bias affects selection only, not the mixture weights.
        auto probs = ggml_sigmoid(c, project(x, "ffn_gate_inp.weight", e));
        auto bias = w("exp_probs_b.bias", e);
        auto scores = ggml_add(c, probs, bias);
        auto ids = ggml_argsort_top_k(c, scores, k);
        auto apply = [&](const char * name, Tensor input, int out) {
            auto bank = ggml_get_tensor(model.weights.get(), (prefix + name).c_str());
            if (!bank || bank->ne[0] != input->ne[0] || bank->ne[1] != out ||
                bank->ne[2] != e || bank->ne[3] != 1)
                throw runtime_error("bad expert bank: " + prefix + name);
            return ggml_mul_mat_id(c, bank, input, ids);
        };
        auto input = ggml_reshape_3d(c, x, d, 1, rows);
        auto up = apply("ffn_up_exps.weight", input, h);
        auto gate = apply("ffn_gate_exps.weight", input, h);
        auto down = apply("ffn_down_exps.weight", ggml_swiglu_split(c, gate, up), d);
        if (model.cpu) return expert_mix.build(c, bias, down, probs, ids, model.expert_scale);
        auto selected = ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, e, rows), ids);
        auto weights = ggml_reshape_2d(c, selected, k, rows);
        auto sum = ggml_clamp(c, ggml_sum_rows(c, weights), 0x1p-14f, INFINITY);
        weights = ggml_reshape_3d(c, ggml_div(c, weights, sum), 1, k, rows);
        if (model.expert_scale != 1.f) weights = ggml_scale(c, weights, model.expert_scale);
        store(weights);
        auto weighted = ggml_mul(c, down, weights);
        store(weighted);
        std::array<Tensor, 16> parts{};
        for (int i = 0; i < k; ++i) {
            parts[i] = ggml_view_2d(c, weighted, d, rows, weighted->nb[2], i * weighted->nb[1]);
            store(parts[i]);
        }
        auto result = parts[0];
        for (int i = 1; i < k; ++i) result = ggml_add(c, result, parts[i]);
        return k == 1 ? ggml_cont(c, result) : result;
    }
    Tensor swiglu(Tensor x) {
        Tensor gate = w("ffn_gate.weight", model.width, model.ffn);
        Tensor up = w("ffn_up.weight", model.width, model.ffn);
        if (model.cpu && n == 1) {
            if (auto fused = project_swiglu(c, gate, up, x, model.residual(gate), model.residual(up))) return fused;
        }
        return ggml_swiglu_split(c, project(x, gate), project(x, up));
    }
    Tensor norm(Tensor x, const char * name) {
        Tensor rms = ggml_rms_norm(c, x, model.eps);
        // Match the reference's embedding boundary. The SDK's fused RMS+MUL
        // reduces in a different order, changing downstream quantization bins.
        if (x == input && model.cpu) ggml_set_output(rms);
        return ggml_mul(c, rms, w(name, x->ne[0]));
    }
    void store(Tensor t) { ggml_build_forward_expand(graph, t); }
    Tensor last(Tensor t) { return ggml_view_2d(c, t, t->ne[0], 1, t->nb[1], (n - 1) * t->nb[1]); }

    Tensor convolve(Tensor x, Memory & m, const char * kernel, bool state_only = false) {
        if (model.host_recurrent && model.history <= 3 && !state_only) {
            Tensor args[] = {x, m.conv, w(kernel, model.history + 1, model.channels)};
            auto fn = model.history == 3 ? host_convolution<4> : host_convolution<3>;
            auto conv = ggml_custom_4d(c, GGML_TYPE_F32, model.channels, n, 1, 1, args, 3, fn, 1, nullptr);
            return ggml_set_name(conv, "SSM_CONV");
        }
        Tensor conv = ggml_concat(c, m.conv, ggml_transpose(c, x), 0);
        if (projection == Projection::Verify) {
            // The fused SDK update would overwrite history with unverified
            // rows. Retain only the new inputs, not a copy of the old state.
            ggml_set_output(x);
            pending_conv.emplace_back(m.conv, x);
        } else {
            auto tail = ggml_view_2d(c, conv, model.history, model.channels, conv->nb[1], n * sizeof(float));
            store(ggml_cpy(c, tail, m.conv));
        }
        if (state_only) return nullptr;
        return ggml_ssm_conv(c, conv, w(kernel, model.history + 1, model.channels));
    }

    void commit(int count) {
        if (committed && *static_cast<const float *>(committed->data) != count)
            throw runtime_error("GDN draft prefix mismatch");
        for (auto [state, input] : pending_conv) {
            GGML_ASSERT(state->ne[0] == 3 && ggml_is_contiguous(input));
            const int channels = model.channels;
            auto dst = static_cast<float *>(state->data);
            auto last = static_cast<const float *>(input->data) + (count - 1) * channels;
            // State is channel-major, inputs are token-major. Read the
            // surviving old taps before overwriting them, even for count=1.
            for (int i = 0; i < channels; ++i, dst += 3) {
                dst[0] = count < 3 ? dst[count] : last[i - 2 * channels];
                dst[1] = count < 2 ? dst[2] : last[i - channels];
                dst[2] = last[i];
            }
        }
    }

    Tensor shortconv(Tensor x, Memory & m, bool final) {
        const int d = model.width;
        Tensor bcx = project(x, "shortconv.in_proj.weight", 3 * d);
        if (model.cpu && model.history == 6 && !(final && projection == Projection::None)) {
            auto y = fused_conv.build(c, bcx, w("shortconv.conv.weight", 7, d),
                                      model.zero ? model.zero : m.conv, !model.zero);
            return project(y, "shortconv.out_proj.weight", d);
        }
        auto part = [&](int i) { return ggml_view_2d(c, bcx, d, n, bcx->nb[1], i * d * sizeof(float)); };
        Tensor y = convolve(ggml_mul(c, part(0), part(2)), m, "shortconv.conv.weight", final && projection == Projection::None);
        if (!y) return nullptr;
        return project(ggml_mul(c, part(1), y), "shortconv.out_proj.weight", d);
    }

    Tensor recurrent(Tensor x, Memory & m, Tensor pair) {
        const int groups = model.groups, inner = model.inner;
        Tensor qkv = project(x, "attn_qkv.weight", model.channels);
        Tensor mix = ggml_silu(c, convolve(qkv, m, "ssm_conv1d.weight"));
        auto part = [&](int i) {
            return ggml_view_3d(c, mix, state_dim, i == 2 ? groups : key_groups, n,
                                state_dim * sizeof(float), mix->nb[1], i * key_width * sizeof(float));
        };
        auto unit = [&](Tensor a) {
            return ggml_scale(c, ggml_rms_norm(c, a, model.eps / state_dim), 1.f / std::sqrt(float(state_dim)));
        };
        Tensor ab = pair ? ggml_mul_mat(c, pair, x) : nullptr;
        Tensor a = ab ? ggml_view_2d(c, ab, groups, n, ab->nb[1], 0) : project(x, "ssm_alpha.weight", groups);
        // A strided sigmoid uses a different exponential in SDK 0.2.7.
        Tensor b = ab ? ggml_cont(c, ggml_view_2d(c, ab, groups, n, ab->nb[1], groups * sizeof(float)))
                      : project(x, "ssm_beta.weight", groups);
        Tensor alpha = ggml_add(c, a, w("ssm_dt.bias", groups));
        Tensor gate = ggml_mul(c, ggml_softplus(c, alpha), w("ssm_a", groups));
        Tensor beta = ggml_sigmoid(c, b);
        Tensor scores;
        if (model.host_recurrent) {
            Tensor args[] = {unit(part(0)), unit(part(1)), part(2), gate, beta, m.delta};
            scores = ggml_custom_4d(c, GGML_TYPE_F32, state_dim, groups * n, 1, 1, args, 6, host_delta, 1, nullptr);
            ggml_set_name(scores, "GATED_DELTA_NET");
        } else if (model.cpu && n < DeltaRows::chunk) {
            scores = delta_rows.build(c, unit(part(0)), unit(part(1)), part(2), gate, beta, m.delta,
                                      projection == Projection::Verify ? &delta_commit.pending : nullptr);
        } else {
            Tensor delta = ggml_gated_delta_net_ext(c, unit(part(0)), unit(part(1)), part(2),
                ggml_reshape_3d(c, gate, 1, groups, n), ggml_reshape_3d(c, beta, 1, groups, n), m.delta,
                nullptr, nullptr, nullptr, nullptr, false);
            const size_t score_bytes = n * inner * sizeof(float);
            Tensor next = ggml_view_1d(c, delta, ggml_nelements(m.delta), score_bytes);
            store(ggml_cpy(c, next, m.delta));
            scores = ggml_view_2d(c, delta, state_dim, groups * n, state_dim * sizeof(float), 0);
        }
        Tensor z = ggml_reshape_2d(c, project(x, "attn_gate.weight", inner), state_dim, groups * n);
        Tensor out = ggml_mul(c, norm(scores, "ssm_norm.weight"), ggml_silu(c, z));
        return project(ggml_reshape_2d(c, out, inner, n), "ssm_out.weight", model.width);
    }

    Tensor attention(Tensor x, Memory & m, bool final) {
        const int dim = model.dim, heads = model.heads;
        const int kv_width = m.k->ne[0] * m.k->ne[2], kv_heads = kv_width / dim;
        const bool gated = model.mixer == Mixer::DeltaNet;
        auto rotate = [&](Tensor t, const char * name) {
            if (model.rope != GGML_ROPE_TYPE_NORMAL && !model.separate_gate) t = norm(t, name);
            if (gated) return ggml_rope_multi(c, t, pos, nullptr, 64, model.sections.data(), model.rope,
                                               model.window, model.base, 1, 0, 1, 32, 1);
            auto factors = model.sliding_window && !m.sliding ? model.weight("rope_freqs.weight", dim / 2) : nullptr;
            return ggml_rope_ext(c, t, pos, factors, dim, model.rope, model.window,
                                 m.sliding ? model.sliding_base : model.base, 1, 0, 1, 32, 1);
        };
        const int rows = m.sliding ? std::min(span, model.sliding_rows) : span;
        if (m.sliding && model.sliding_rows < model.capacity && !sliding_slots)
            sliding_slots = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
        auto write_kv = [&](Tensor cache, Tensor values) {
            size_t head_stride = dim * sizeof(ggml_fp16_t);
            if (cache->ne[2] > 1) {
                // Scatter directly from [head_dim, token, head] without a transpose copy.
                values = ggml_view_3d(c, values, dim, n, kv_heads, values->nb[1], dim * sizeof(float), 0);
                head_stride = cache->nb[2];
            }
            auto indices = m.sliding && sliding_slots ? sliding_slots : ring_slots ? ring_slots : slots;
            auto update = ggml_set_rows(c, cache, values, indices);
            store(update);
            if (ring_slots) return update;
            return ggml_view_3d(c, update, dim, rows, kv_heads, cache->nb[1], head_stride, 0);
        };
        Tensor keys = ggml_reshape_3d(c, project(x, "attn_k.weight", kv_width), dim, kv_heads, n);
        keys = rotate(keys, "attn_k_norm.weight");
        Tensor k = write_kv(m.k, ggml_reshape_2d(c, keys, kv_width, n));
        Tensor values = project(x, "attn_v.weight", kv_width);
        Tensor v = write_kv(m.v, values);
        // For intermediate chunks the final layer only has to populate KV.
        if (final && projection == Projection::None) {
            // Retire the old rows before SET_ROWS wraps, without computing Q or PV.
            if (ring_slots) store(ring_attention(c, m.k, values, k, v, slots, nullptr, m.prefix, m.packed, span, true));
            return nullptr;
        }
        Tensor qg = project(x, "attn_q.weight", (gated ? 2 : 1) * heads * dim);
        auto split = [&](int offset) {
            return ggml_view_3d(c, qg, dim, heads, n, 2 * dim * sizeof(float), qg->nb[1], offset * sizeof(float));
        };
        Tensor q = rotate(gated ? split(0) : ggml_reshape_3d(c, qg, dim, heads, n), "attn_q_norm.weight");
        Tensor gate = gated ? ggml_sigmoid(c, ggml_cont_2d(c, split(dim), heads * dim, n)) : nullptr;
        if (model.separate_gate) gate = ggml_sigmoid(c, project(x, "attn_gate.weight", heads * dim));
        if (ring_slots) {
            Tensor pv = ring_attention(c, m.k, q, k, v, slots, gate, m.prefix, m.packed, span,
                                       false, projection == Projection::Verify);
            return project(pv, "attn_output.weight", model.width);
        }
        if (model.cpu && !model.sliding_window) {
            Tensor weight = w("attn_output.weight", heads * dim, model.width);
            Tensor frontier = n > 1 && m.compressed() ? nullptr : m.packed;
            if (auto fused = project_gqa(c, weight, q, k, v, slots, gate, frontier, model.residual(weight)))
                return fused;
        }
        auto & rows_mask = m.sliding ? sliding_mask : mask;
        if (!rows_mask) {
            rows_mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, rows, n);
            // Preserve the previous mask across calls, outside scratch reuse.
            ggml_set_output(rows_mask);
        }
        auto flash = [&](Tensor query, Tensor rows) {
            Tensor att = ggml_flash_attn_ext(c, ggml_permute(c, query, 0, 2, 1, 3), k, v, rows,
                                             1.f / std::sqrt(float(dim)), 0, 0);
            ggml_prec_set_acc(att, GGML_PREC_F32);
            return ggml_reshape_2d(c, att, heads * dim, query->ne[2]);
        };
        Tensor out = nullptr;
        if (gated && projection == Projection::Verify) {
            // Below the split-KV threshold the SDK groups queries differently
            // at M4. Reproduce M1 reductions without splitting the projections.
            for (int j = 0; j < n; ++j) {
                auto query = ggml_view_3d(c, q, dim, heads, 1, q->nb[1], q->nb[2], j * q->nb[2]);
                auto row = ggml_view_2d(c, mask, span, 1, mask->nb[1], j * mask->nb[1]);
                auto y = flash(query, row);
                out = j ? ggml_concat(c, out, y, 0) : y;
            }
            out = ggml_reshape_2d(c, out, heads * dim, n);
        } else out = flash(q, rows_mask);
        if (gate) out = ggml_mul(c, out, gate);
        return attention_output(x, out);
    }

    Tensor attention_output(Tensor x, Tensor out) {
        if (model.sliding_window) {
            const int dim = model.dim, heads = model.heads;
            auto scale = ggml_sigmoid(c, project(x, "attn_gate.weight", heads));
            out = ggml_mul(c, ggml_reshape_3d(c, out, dim, heads, n), ggml_reshape_3d(c, scale, 1, heads, n));
            out = ggml_reshape_2d(c, out, heads * dim, n);
        }
        return project(out, "attn_output.weight", model.width);
    }

    Tensor uncached(Tensor q, Tensor k, Tensor v, Tensor visibility) {
        auto transpose = [&](Tensor t) { return ggml_permute(c, t, 0, 2, 1, 3); };
        auto half = [&](Tensor t) {
            if (span > n) t = ggml_pad(c, t, 0, 0, span - n, 0);
            return ggml_cast(c, ggml_cont(c, transpose(t)), GGML_TYPE_F16);
        };
        auto a = ggml_flash_attn_ext(c, transpose(q), half(k), half(v), visibility,
                                     1.f / std::sqrt(float(model.dim)), 0, 0);
        ggml_prec_set_acc(a, GGML_PREC_F32);
        return ggml_reshape_2d(c, a, model.width, n);
    }

    Tensor centered(Tensor x) {
        const int d = model.width;
        auto bcx = project(x, "shortconv.in_proj.weight", 3*d);
        auto y = fused_conv.build(c, bcx, w("shortconv.conv.weight", 3, d), model.zero, false);
        return project(y, "shortconv.out_proj.weight", d);
    }

    void encode() {
        int d = model.width, dim = model.dim, layers = model.layers - model.head_layers;
        Tensor h = input;
        for (int i = 0; i < layers; ++i) {
            prefix = "blk." + std::to_string(i) + ".";
            auto x = norm(h, "attn_norm.weight");
            int kv = model.encoder_kv[i];
            auto & m = model.mem[i];
            if (kv) {
                auto heads = [&](const char * name, int count) {
                    return ggml_reshape_3d(c, project(x, name, dim*count), dim, count, n);
                };
                auto rotate = [&](Tensor t, const char * name) {
                    auto factors = sliding_mask && !m.sliding ? model.weight("rope_freqs.weight", dim / 2) : nullptr;
                    return ggml_rope_ext(c, norm(t, name), pos, factors, dim, model.rope, model.window,
                                         m.sliding ? model.sliding_base : model.base, 1, 0, 1, 32, 1);
                };
                auto q = rotate(heads("attn_q.weight", model.heads), "attn_q_norm.weight");
                auto k = rotate(heads("attn_k.weight", kv), "attn_k_norm.weight");
                auto a = uncached(q, k, heads("attn_v.weight", kv), m.sliding ? sliding_mask : mask);
                x = attention_output(x, a);
            } else x = sliding_mask ? shortconv(x, m, false) : centered(x);
            if (m.sandwich) x = norm(x, "post_attention_norm.weight");
            if (slots && i == layers - 1) {
                x = ggml_get_rows(c, x, slots);
                h = ggml_get_rows(c, h, slots);
            }
            h = ggml_add(c, x, h);
            auto down = project(swiglu(norm(h, "ffn_norm.weight")), "ffn_down.weight", d);
            h = ggml_add(c, m.sandwich ? norm(down, "post_ffw_norm.weight") : down, h);
        }
        prefix.clear();
        if (slots) {
            logits = ggml_mul_mat(c, model.output, norm(h, "output_norm.weight"));
            store(logits);
            return;
        }
        // The SDK evaluates all three heads. Only the type embedding differs.
        h = ggml_add(c, norm(h, "token_embd_norm.weight"), type_row);
        auto layer_norm = [&](Tensor t, string name) {
            auto x = ggml_norm(c, t, model.head_eps);
            return ggml_add(c, ggml_mul(c, x, w((name+".weight").c_str(), d)), w((name+".bias").c_str(), d));
        };
        auto linear = [&](Tensor t, string name, int out) {
            return ggml_add(c, project(t, (name+".weight").c_str(), out), w((name+".bias").c_str(), out));
        };
        for (int i = layers; i < model.layers; ++i) {
            prefix = "blk." + std::to_string(i) + ".";
            auto qkv = linear(layer_norm(h, "attn_norm"), "attn_qkv", 3*d);
            auto part = [&](int j) {
                return ggml_view_3d(c, qkv, dim, model.heads, n, dim*sizeof(float), qkv->nb[1], j*d*sizeof(float));
            };
            h = ggml_add(c, linear(uncached(part(0), part(1), part(2), mask), "attn_output", d), h);
            auto up = linear(layer_norm(h, "ffn_norm"), "ffn_up", model.head_ffn);
            h = ggml_add(c, linear(ggml_clamp(c, up, 0, INFINITY), "ffn_down", d), h);
        }
        prefix.clear();
        h = ggml_gelu_erf(c, linear(layer_norm(h, "cls.norm"), "cls", d));
        logits = linear(h, "cls.output", 1);
        store(logits);
    }

    Tensor type_row = nullptr;
    Tensor hidden = nullptr, prior = nullptr;

    // NextN sees the previous hidden state and the next token embedding.
    // Catch up all committed rows, then predict from only the last row.
    Plan(Model & model, int n) : model(model), n(n), span(bucket), projection(Projection::Candidates) {
        prefix = "blk." + std::to_string(model.layers) + ".";
        input = ggml_new_tensor_2d(c, GGML_TYPE_F32, model.width, n);
        prior = ggml_dup_tensor(c, input);
        slots = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
        pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * n);
        auto pair = ggml_concat(c, norm(input, "nextn.enorm.weight"), norm(prior, "nextn.hnorm.weight"), 0);
        auto h = project(pair, "nextn.eh_proj.weight", model.width);
        auto a = attention(norm(h, "attn_norm.weight"), model.prediction, false);
        h = ggml_add(c, last(a), last(h));
        auto f = swiglu(norm(h, "post_attention_norm.weight"));
        h = ggml_add(c, project(f, "ffn_down.weight", model.width), h);
        hidden = norm(h, "nextn.shared_head_norm.weight");
        ggml_set_output(hidden);
        logits = project_candidates(c, model.output, hidden, nullptr);
        ggml_set_output(logits);
        store(logits);
        allocate();
    }

    // Projection only. A grammar rejection must not replay recurrent or KV writes.
    explicit Plan(Model & model) : model(model), n(1), span(0), projection(Projection::Logits),
                                  pos(nullptr), slots(nullptr) {
        input = ggml_new_tensor_2d(c, GGML_TYPE_F32, model.width, 1);
        logits = ggml_mul_mat(c, model.output, input);
        ggml_set_output(logits);
        store(logits);
        allocate();
    }

    Plan(Model & model, int n, int span, Projection projection, int outputs = 0)
        : model(model), n(n), span(span), projection(projection) {
        const bool emit = projection != Projection::None;
        input = ggml_new_tensor_2d(c, GGML_TYPE_F32, model.width, n);
        pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, model.mixer == Mixer::DeltaNet ? 4 * n : n);
        if (!model.encoder_kv.empty()) {
            slots = outputs ? ggml_new_tensor_1d(c, GGML_TYPE_I32, outputs) : nullptr;
            // Omitting the all-visible mask selects a different SDK reduction.
            mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, span, n);
            if (outputs) sliding_mask = ggml_dup_tensor(c, mask);
            else type_row = ggml_new_tensor_1d(c, GGML_TYPE_F32, model.width);
            encode();
        } else decode(emit);
        allocate();
    }

    void decode(bool emit) {
        slots = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
        if (model.ring_kv) ring_slots = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
        Tensor h = input;
        for (int i = 0; i < model.layers; ++i) {
            if (model.loop_norm && i && i % model.physical == 0) {
                prefix.clear();
                h = norm(h, "output_norm.weight");
            }
            prefix = "blk." + std::to_string(i % model.physical) + ".";
            bool final = i == model.layers - 1;
            Tensor x = norm(h, "attn_norm.weight");
            auto & m = model.mem[i];
            Tensor a = m.k ? attention(x, m, final) : model.mixer == Mixer::ShortConv ? shortconv(x, m, final)
                                                                                       : recurrent(x, m, model.paired[i]);
            if (final && !emit) break;
            if (m.sandwich) a = norm(a, "post_attention_norm.weight");
            h = final && projection != Projection::Verify ? ggml_add(c, last(a), last(h)) : ggml_add(c, a, h);
            x = norm(h, model.mixer == Mixer::DeltaNet ? "post_attention_norm.weight" : "ffn_norm.weight");
            const bool routed = model.experts && i >= model.dense_lead;
            auto down = routed ? moe(x) : project(swiglu(x), "ffn_down.weight", model.width);
            if (routed && model.shared_width) {
                auto gate = project(x, "ffn_gate_shexp.weight", model.shared_width);
                auto up = project(x, "ffn_up_shexp.weight", model.shared_width);
                auto shared = project(ggml_swiglu_split(c, gate, up), "ffn_down_shexp.weight", model.width);
                down = ggml_add(c, down, shared);
            }
            h = ggml_add(c, m.sandwich ? norm(down, "post_ffw_norm.weight") : down, h);
        }
        if (emit) {
            prefix.clear();
            auto x = norm(h, model.mixer == Mixer::ShortConv && !model.sliding_window ? "token_embd_norm.weight" : "output_norm.weight");
            // Qwen3.5 exports the normalized row for both NextN and head retries.
            const bool single = projection == Projection::Candidates && n == 1;
            if (model.nextn && (single || projection == Projection::Verify)) hidden = x;
            if (single || hidden) ggml_set_output(x);
            if (projection == Projection::Verify) draft = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
            logits = projection == Projection::Logits ? ggml_mul_mat(c, model.output, x)
                                                       : project_candidates(c, model.output, x, draft);
            ggml_set_output(logits);
            store(logits);
            if (!delta_commit.pending.empty()) {
                committed = delta_commit.build(c, logits, draft);
                store(committed);
            }
        }
    }

    void allocate() {
        // The scheduler supplies fusion lifetimes and graph IDs to the vendor
        // backend. Require a single device split; never silently run on X100.
        ggml_backend_t backends[] = {model.device.get(), model.cpu.get()};
        sched.reset(ggml_backend_sched_new(backends, nullptr, model.cpu ? 2 : 1, graph_size, false, true));
        for (auto t : {input, pos, slots, ring_slots, sliding_slots, mask, sliding_mask, draft, type_row, prior}) {
            if (!t) continue;
            ggml_set_input(t);
            ggml_backend_sched_set_tensor_backend(sched.get(), t, backends[0]);
        }
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            Tensor t = ggml_graph_node(graph, i);
            if (!ggml_backend_supports_op(backends[0], t)) throw runtime_error(string("unsupported op: ") + ggml_op_desc(t));
            ggml_backend_sched_set_tensor_backend(sched.get(), t, backends[0]);
        }
        if (!ggml_backend_sched_alloc_graph(sched.get(), graph) || ggml_backend_sched_get_n_splits(sched.get()) != 1)
            throw runtime_error("cannot allocate single-backend graph");
        if (model.guard) {
            // Only the fresh scheduler allocation may be overwritten, never
            // the weight or sequence buffers referenced by the graph.
            auto scratch = input->buffer;
            if (!scratch || scratch == model.packed.get() || scratch == model.cache.get() ||
                ggml_backend_buffer_get_size(scratch) != ggml_backend_sched_get_buffer_size(sched.get(), backends[0]))
                throw runtime_error("cannot isolate decoder scratch; refusing inference");
            model.guard->check("scratch", scratch);
            check_workspace = true;
        }
    }

    void update_mask(int start) {
        // The frontier can move backwards on reset, or jump if the other
        // plan advanced the sequence. Only write the interval that changed.
        const auto hidden = ggml_fp32_to_fp16(-INFINITY);
        for (int j = 0; j < n; ++j) {
            const int end = start + j + 1, old = mask_start + j + 1;
            if (sliding_mask) {
                const int rows = sliding_mask->ne[0];
                auto row = static_cast<ggml_fp16_t *>(sliding_mask->data) + size_t(j) * rows;
                auto paint = [&](int frontier, ggml_fp16_t value) {
                    const int count = std::min(frontier, model.sliding_window);
                    const int first = (frontier - count) % rows;
                    const int last = std::min(rows, first + count);
                    std::fill(row + first, row + last, value);
                    std::fill_n(row, first + count - last, value);
                };
                if (mask_start < 0) std::fill_n(row, rows, hidden);
                else paint(old, hidden);
                paint(end, 0);
            }
            if (!mask) continue;
            auto row = static_cast<ggml_fp16_t *>(mask->data) + size_t(j) * span;
            if (mask_start < 0) {
                std::fill(row, row + end, 0);
                std::fill(row + end, row + span, hidden);
            } else if (old < end) {
                std::fill(row + old, row + end, 0);
            } else {
                std::fill(row + end, row + old, hidden);
            }
        }
        mask_start = start;
    }

    void text(int first, std::span<const llama_token> tokens) {
        // Plain inputs live in shared DRAM on both supported backends.
        auto rows = static_cast<float *>(input->data);
        auto positions = static_cast<int32_t *>(pos->data);
        if (draft) std::memcpy(draft->data, tokens.data(), tokens.size_bytes());
        std::iota(positions, positions + n, first);
        if (model.mixer == Mixer::DeltaNet) {
            for (int axis = 1; axis < 3; ++axis) std::iota(positions + n * axis, positions + n * (axis + 1), first);
            std::fill_n(positions + 3 * n, n, 0);
        }
        for (int j = 0; j < n; ++j)
            model.unpack(model.embeddings + tokens[j] * model.embedding_stride, rows + j * model.width, model.width);
    }

    void image(const mtmd_image_tokens * image, int origin, int offset, const float * data) {
        ggml_backend_tensor_set(input, data + size_t(offset) * model.width, 0, ggml_nbytes(input));
        // MTMD supplies TYXZ. Only the 4.7 canvas swaps time and depth.
        const bool canvas = model.image_order == Model::ImageOrder::ZYXT;
        auto p = static_cast<int32_t *>(pos->data);
        for (int i = 0; i < n; ++i) {
            auto point = mtmd_image_tokens_get_decoder_pos(image, origin, offset + i);
            p[i] = canvas ? point.z : point.t;
            p[n + i] = point.y;
            p[2*n + i] = point.x;
            p[3*n + i] = canvas ? point.t : point.z;
        }
    }

    void run(int start) {
        auto indices = static_cast<int32_t *>(slots->data);
        std::iota(indices, indices + n, start);
        if (sliding_slots) {
            auto ring = static_cast<int32_t *>(sliding_slots->data);
            for (int j = 0; j < n; ++j) ring[j] = indices[j] % model.sliding_rows;
        }
        if (ring_slots) {
            auto ring = static_cast<int32_t *>(ring_slots->data);
            for (int j = 0; j < n; ++j) ring[j] = indices[j] % kv8::ring_rows;
        } else {
            // NextN has its own initialized FP16 cache. Never unpack the
            // main decoder's compact ring into the prediction window.
            if (!prior) {
                if (start && (mask || (model.mixed_kv && n > 1))) model.unpack_keys();
                model.prepare_kv(start + n, span);
            }
        }
        if (mask || sliding_mask) update_mask(start);
        compute();
    }

    void compute() {
        if (ggml_backend_sched_graph_compute(sched.get(), graph) != GGML_STATUS_SUCCESS) throw runtime_error("inference failed");
        // SDK 0.2.7 grows its separate, session-wide workspace on the first
        // execution of a graph. Check it before returning any result.
        if (check_workspace) {
            model.guard->check("workspace");
            check_workspace = false;
        }
    }
};
} // namespace

#ifdef K3_SCREENED
void plan_memory(const char * path, int capacity, int vocab) {
    Model(path, capacity, vocab, Decoder::Backend::Spacemit, 2048, Model::Use::Plan);
}
#endif

struct DecisionEncoder::Impl {
    Model model;
    ggml_context_ptr head;
    ggml_backend_buffer_ptr panels;
    std::vector<llama_token> cached;
    std::vector<char> rows;
    std::unique_ptr<Plan> plan;

    void select(std::span<const llama_token> labels) {
        if (labels.empty()) throw runtime_error("empty decision labels");
        if (std::equal(labels.begin(), labels.end(), cached.begin(), cached.end())) return;
        auto & m = model;
        for (auto id : labels)
            if (id < 0 || id >= m.label_vocab) throw runtime_error("invalid decision label");
        // Keep the same IME2 N32 layout and row quantization as the full head.
        // Reuse both the packed weights and graph when only the state changes.
        const int64_t n = GGML_PAD(labels.size(), 32);
        if (!m.output || m.output->ne[1] != n) {
            plan.reset();
            panels.reset();
            head = arena(1);
            m.output = ggml_new_tensor_2d(head.get(), m.label_type, m.width, n);
            ggml_set_name(m.output, "output.weight");
            panels.reset(ggml_backend_alloc_ctx_tensors(head.get(), m.device.get()));
            if (!panels) throw runtime_error("cannot allocate decision projection");
            if (m.guard) m.guard->check("decision projection", panels.get());
            ggml_backend_buffer_set_usage(panels.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        const size_t stride = m.output->nb[1];
        rows.resize(ggml_nbytes(m.output));
        for (size_t i = 0; i < labels.size(); ++i)
            std::memcpy(rows.data() + i * stride, m.label_source + labels[i] * stride, stride);
        std::memset(rows.data() + labels.size() * stride, 0, rows.size() - labels.size() * stride);
        ggml_backend_tensor_set(m.output, rows.data(), 0, rows.size());
        cached.assign(labels.begin(), labels.end());
    }
    Impl(const char * path, int capacity, int vocab)
        : model(path, capacity, vocab, Decoder::Backend::Spacemit, 0, Model::Use::Encoder) {}
};

DecisionEncoder::DecisionEncoder(const char * path, int capacity, int vocab)
    : impl(std::make_unique<Impl>(path, capacity, vocab)) {}
DecisionEncoder::~DecisionEncoder() = default;

std::span<const float> DecisionEncoder::score(std::span<const llama_token> tokens, int column) {
    auto & m = impl->model;
    if (!m.head_layers || column < 0 || column >= 3 || tokens.empty() || tokens.size() > size_t(std::min(m.capacity, 16384)))
        throw runtime_error("invalid decision input");
    auto & plan = impl->plan;
    if (!plan || plan->n != int(tokens.size())) {
        plan.reset();
        plan = std::make_unique<Plan>(m, tokens.size(), tokens.size(), Projection::Logits);
    }
    auto types = m.weight("token_types.weight", m.width, 3);
    if (types->type != GGML_TYPE_F32) throw runtime_error("expected F32 decision type embeddings");
    ggml_backend_tensor_get(types, plan->type_row->data, column * types->nb[1], types->nb[1]);
    plan->text(0, tokens);
    ggml_backend_tensor_memset(plan->mask, 0, 0, ggml_nbytes(plan->mask));
    plan->compute();
    return {static_cast<const float *>(plan->logits->data), tokens.size()};
}

std::span<const float> DecisionEncoder::classify(std::span<const llama_token> tokens,
                                                 std::span<const int32_t> scopes,
                                                 std::span<const int32_t> positions,
                                                 std::span<const llama_token> labels) {
    auto & m = impl->model;
    int n = tokens.size(), span = GGML_PAD(n, 256);
    if (!m.sliding_window || tokens.size() != scopes.size() || n > std::min(m.capacity, 16384) ||
        positions.empty() || positions.front() < 0 || positions.back() >= n || !std::is_sorted(positions.begin(), positions.end()))
        throw runtime_error("invalid packed decision input");
    impl->select(labels);
    auto & p = impl->plan;
    if (!p || p->n != n || p->slots->ne[0] != int64_t(positions.size())) {
        p.reset();
        p = std::make_unique<Plan>(m, n, span, Projection::Logits, positions.size());
    }
    p->text(0, tokens);
    ggml_backend_tensor_set(p->slots, positions.data(), 0, positions.size_bytes());
    // Only full attention isolates question scopes. SWA reads the preceding
    // window including other questions, as do the causal convolutions.
    const auto hidden = ggml_fp32_to_fp16(-INFINITY);
    for (int i = 0; i < n; ++i) {
        auto full = static_cast<ggml_fp16_t *>(p->mask->data) + size_t(i)*span;
        auto local = static_cast<ggml_fp16_t *>(p->sliding_mask->data) + size_t(i)*span;
        for (int j = 0; j < n; ++j) full[j] = scopes[i] && scopes[j] && scopes[i] != scopes[j] ? hidden : 0;
        std::fill(full+n, full+span, hidden);
        int first = std::max(0, i+1-m.sliding_window);
        std::fill(local, local+first, hidden);
        std::fill(local+first, local+i+1, 0);
        std::fill(local+i+1, local+span, hidden);
    }
    p->compute();
    return {static_cast<const float *>(p->logits->data), size_t(ggml_nelements(p->logits))};
}

struct Decoder::Impl {
    Model model;
    std::unique_ptr<Plan> prefill, decode, bulk, retry, spare;
    std::array<std::unique_ptr<Plan>, verify_rows> predictors;
    Tensor hidden = nullptr;
    int committed = 0;
    std::vector<llama_token> prefix;
    struct Checkpoint {
        std::unique_ptr<std::byte[]> data;
        size_t bytes = 0;
        size_t end = 0;
    } latest, previous;
    int vocab, used = 0, next_pos = 0;
    Impl(const char * path, int capacity, int vocab, Backend backend, int reply_limit, bool greedy_chat)
        : model(path, capacity, vocab, backend, reply_limit, greedy_chat ? Model::Use::Chat : Model::Use::Standard),
          vocab(vocab) {}

    std::span<const float> append(std::span<const llama_token> tokens, Projection projection);

    Plan & plan(int remaining, Projection projection) {
        int n = std::min(batch, remaining);
        // Ring tensors have fixed shapes. Decode derives its split boundaries
        // from the live slot, so crossing a bucket needs no new graph or scratch.
        const int span = model.ring_kv ? model.capacity : kv8::attention_span(used + n, model.capacity);
        if (n != remaining) projection = Projection::None;
        // In compact mode every long turn reuses the same state-only M128
        // graph. Keep its scratch separate from the variable final batch.
        const bool bulk_prompt = model.ring_kv && n == batch && projection == Projection::None;
        auto & p = n == 1 ? decode : bulk_prompt ? bulk : prefill;
        auto matches = [&](const auto & plan) {
            return plan && plan->n == n && plan->span == span && plan->projection == projection;
        };
        if (matches(p)) return *p;
        if (n > 1) {
            // Keep one more short greedy prompt. Only the graph and scratch
            // stay here. The sequence state belongs to the model.
            if (projection == Projection::Candidates && n <= 32 && span <= bucket && !model.experts) {
                if (matches(spare)) {
                    p.swap(spare);
                    return *p;
                }
                if (p && p->projection == projection && p->n <= 32 && p->span == span)
                    spare = std::move(p);
            } else spare.reset();
        }
        p.reset();
        p = std::make_unique<Plan>(model, n, span, projection);
        return *p;
    }
};

Decoder::Decoder(const char * path, int capacity, int vocab, Backend backend, int reply_limit, bool greedy_chat)
    : impl(std::make_unique<Impl>(path, capacity, vocab, backend, reply_limit, greedy_chat)) {}
Decoder::~Decoder() = default;
int Decoder::position() const { return impl->used; }
size_t Decoder::scratch_bytes() const {
    size_t bytes = 0;
    auto count = [&](const auto & p) {
        if (p) bytes += ggml_backend_sched_get_buffer_size(p->sched.get(), impl->model.device.get());
    };
    for (auto p : {impl->prefill.get(), impl->decode.get(), impl->bulk.get(), impl->retry.get(), impl->spare.get()}) count(p);
    for (auto & p : impl->predictors) count(p);
    return bytes;
}
// Diagnostic only: scheduler callbacks synchronize and split the graph, so
// these times include dispatch and can inhibit fusion. Use bench for throughput.
void Decoder::profile(std::span<const llama_token> tokens) {
    using Clock = std::chrono::steady_clock;
    struct Stats {
        Clock::time_point start;
        std::map<string, std::pair<int, double>> totals;
        static bool measure(Tensor t, bool ask, void * data) {
            auto & s = *static_cast<Stats *>(data);
            if (ask) {
                if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
                    t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_PERMUTE) return false;
                s.start = Clock::now();
                return true;
            }
            double us = std::chrono::duration<double, std::micro>(Clock::now() - s.start).count();
            string key = ggml_op_desc(t);
            if (t->op == GGML_OP_CUSTOM && t->name[0]) key += ":" + string(t->name);
            if (t->op == GGML_OP_MUL_MAT && t->src[0]->extra == &delta_rows) {
                key = "GATED_DELTA_NET";
            } else if (t->op == GGML_OP_MUL_MAT && t->src[0]->extra == &expert_mix) {
                key = "EXPERT_MIX";
            } else if (t->op == GGML_OP_MUL_MAT && t->src[0]->extra == &fused_conv) {
                key = "SHORTCONV";
            } else if (t->op == GGML_OP_MUL_MAT) {
                string name = t->src[0]->name;
                if (name.starts_with("blk.")) name.erase(0, name.find('.', 4) + 1);
                if (t->src[3]) key = t->src[4] ? "GQA+MUL_MAT" : "MUL_MAT+SWIGLU";
                key += ":" + name;
            }
            auto & [count, total] = s.totals[key];
            ++count;
            total += us;
            return true;
        }
    } stats;
    reset();
    if (tokens.size() < 2 || tokens.size() > size_t(std::min(bucket, impl->model.capacity)))
        throw std::invalid_argument("profile needs 2..256 tokens within one cache bucket");
    append(tokens.first(1));
    auto scheduler = impl->decode->sched.get();
    ggml_backend_sched_set_eval_callback(scheduler, Stats::measure, &stats);
    struct Detach {
        ggml_backend_sched_t scheduler;
        ~Detach() { ggml_backend_sched_set_eval_callback(scheduler, nullptr, nullptr); }
    } detach{scheduler};
    for (auto id : tokens.subspan(1)) append({&id, 1});
    for (auto & [key, entry] : stats.totals)
        printf("%s calls=%d us/token=%.2f (split graph)\n", key.c_str(), entry.first, entry.second / (tokens.size() - 1));
}
// Exercise the actual deep attention path without claiming that a synthetic
// all-zero KV prefix measures prompt ingestion or retrieval accuracy.
void Decoder::benchmark_depth(std::span<const llama_token> tokens) {
    using Clock = std::chrono::steady_clock;
    auto & s = *impl;
    if (tokens.size() < 2 || tokens.size() > size_t(s.model.capacity)) throw std::invalid_argument("invalid depth sample");
    s.model.check_kv(s.model.capacity);
    ggml_backend_buffer_clear(s.model.cache.get(), 0);
    s.model.initialized_kv = s.model.capacity;
    s.next_pos = s.used = s.model.capacity - int(tokens.size());
    const int prefix = s.used;
    if (s.model.ring_kv) {
        for (auto & m : s.model.mem) if (m.prefix)
            *static_cast<int32_t *>(m.packed->data) = kv8::cold_rows(prefix);
    }
    append(tokens.first(1));
    auto start = Clock::now();
    std::span<const float> result;
    for (auto id : tokens.subspan(1)) result = append({&id, 1});
    double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }))
        throw runtime_error("non-finite deep logits");
    printf("zero_kv=%d position=%d decode=%zu tok/s=%.2f\n", prefix, s.used, tokens.size() - 1, (tokens.size()-1) / seconds);
    reset();
}
void Decoder::reset() {
    // Old KV is masked until overwritten. Forget the packed prefix without
    // transposing discarded keys, and clear the recurrent state.
    impl->model.clear_recurrent();
    impl->prefix.clear();
    impl->latest.end = impl->previous.end = 0;
    impl->next_pos = impl->used = 0;
    impl->hidden = nullptr;
}

void Decoder::append_image(const mtmd_image_tokens * image, std::span<const float> embeddings) {
    auto & s = *impl;
    if (s.model.image_order == Model::ImageOrder::None || !image || !s.next_pos)
        throw runtime_error("expected a supported M-RoPE image after the prompt prefix");
    size_t count = mtmd_image_tokens_get_n_tokens(image);
    if (!count || count > size_t(s.model.capacity - s.used) || embeddings.size() != count * s.model.width)
        throw runtime_error("image shape mismatch or context full");
    for (int offset = 0; offset < int(count); ) {
        auto & p = s.plan(int(count) - offset, Projection::None);
        p.image(image, s.next_pos, offset, embeddings.data());
        p.run(s.used);
        offset += p.n;
        s.used += p.n;
    }
    s.next_pos += mtmd_image_tokens_get_n_pos(image);
}

std::span<const float> Decoder::Impl::append(std::span<const llama_token> tokens, Projection projection) {
    if (tokens.empty() || tokens.size() > size_t(model.capacity - used)) throw std::invalid_argument("empty input or context full");
    for (auto t : tokens) if (size_t(t) >= size_t(vocab)) throw std::invalid_argument("invalid token id");
    Tensor output = nullptr;
    while (!tokens.empty()) {
        auto & p = plan(int(tokens.size()), projection);
        p.text(next_pos, tokens.first(p.n));
        p.run(used);
        hidden = p.hidden;
        committed = hidden ? hidden->ne[1] : 0;
        output = p.logits;
        used += p.n;
        next_pos += p.n;
        tokens = tokens.subspan(p.n);
    }
    if (projection == Projection::None) return {};
    // Both CPU and SPACEMIT0 0.2.7 use directly addressable DRAM for
    // ordinary, unpacked F32 outputs. Graph compute is synchronous.
    GGML_ASSERT(output && !output->extra && ggml_is_contiguous(output));
    return {static_cast<const float *>(output->data), size_t(ggml_nelements(output))};
}

std::span<const float> Decoder::append(std::span<const llama_token> tokens, bool emit) {
    return impl->append(tokens, emit ? Projection::Logits : Projection::None);
}

std::span<const llama_token> Decoder::prepare_prompt(std::span<const llama_token> tokens, bool cache) {
    auto & s = *impl;
    auto & m = s.model;
    if (tokens.empty() || tokens.size() >= size_t(m.capacity)) throw std::invalid_argument("prompt exceeds context");
    // A final M128 can have a different projection. Always replay the final batch.
    const size_t boundary = (tokens.size() - 1) / batch * batch;
    if (!cache || !boundary || (m.mixed_kv && !m.ring_kv) || (m.sliding_window && m.sliding_rows < m.capacity)) {
        reset();
        return tokens;
    }
    // Compact prefill retires tiles at the first position of each M128.
    // The INT8 prefix stays immutable, but later turns can wrap the FP16 ring.
    auto frontier = [](int end) { return kv8::cold_rows(end - batch + 1); };
    auto live_ring = [&](const Memory & layer, int end, auto transfer) {
        const int first = frontier(end), rows = end - first;
        const int at = first % kv8::ring_rows;
        const int part = std::min(rows, kv8::ring_rows - at);
        for (auto t : {layer.k, layer.v}) {
            for (int h = 0; h < t->ne[2]; ++h) {
                transfer(t, h * t->nb[2] + at * t->nb[1], part * t->nb[1]);
                if (part < rows) transfer(t, h * t->nb[2], (rows - part) * t->nb[1]);
            }
        }
    };
    auto checkpoint = [&](bool save, int end) {
        auto & slot = s.latest;
        const int first = frontier(end), rows = end - first;
        if (save) {
            size_t size = 0;
            for (const auto & layer : m.mem) {
                for (auto t : {layer.conv, layer.delta}) if (t) size += ggml_nbytes(t);
                if (layer.prefix) size += 2 * rows * layer.k->nb[1] * layer.k->ne[2];
            }
            if (size > slot.bytes) {
                slot.data = std::make_unique_for_overwrite<std::byte[]>(size);
                slot.bytes = size;
            }
            slot.end = end;
        }
        size_t offset = 0;
        auto transfer = [&](Tensor t, size_t start, size_t bytes) {
            if (save) ggml_backend_tensor_get(t, slot.data.get() + offset, start, bytes);
            else ggml_backend_tensor_set(t, slot.data.get() + offset, start, bytes);
            offset += bytes;
        };
        for (const auto & layer : m.mem) {
            for (auto t : {layer.conv, layer.delta}) if (t) transfer(t, 0, ggml_nbytes(t));
            if (!layer.prefix) continue;
            if (save) {
                GGML_ASSERT(layer.packed_rows() == first);
            } else {
                ggml_backend_tensor_set(layer.packed, &first, 0, sizeof(first));
            }
            live_ring(layer, end, transfer);
        }
    };
    // Both snapshots share the same immutable KV prefix. Once we rewind,
    // the next append can overwrite the longer branch.
    const size_t limit = std::min(boundary, s.prefix.size());
    const auto common = std::mismatch(s.prefix.begin(), s.prefix.begin() + limit, tokens.begin());
    const size_t matched = common.first - s.prefix.begin();
    if (s.latest.end > matched) {
        std::swap(s.latest, s.previous);
        s.previous.end = 0;
    }
    if (s.latest.end && s.latest.end <= matched) {
        if (!m.ring_kv) m.unpack_keys();
        checkpoint(false, int(s.latest.end));
        s.used = s.next_pos = int(s.latest.end);
        fprintf(stderr, "prompt cached=%d\n", s.used);
    } else reset();
    if (boundary > s.latest.end) {
        const auto id = std::getenv("K3_PROMPT_ID");
        const auto dir = id ? std::getenv("K3_PROMPT_DIR") : nullptr;
        if (dir && boundary >= 1024 && !m.sliding_window && !s.latest.end) {
            // Only initialized data belongs on disk. Derive both plane offsets
            // and the live ring range from the model and the matched prefix.
            const int first = frontier(int(boundary));
            auto walk = [&](auto visit) {
                for (const auto & layer : m.mem) {
                    for (auto t : {layer.conv, layer.delta}) if (t) visit(t->data, ggml_nbytes(t));
                    if (auto prefix = layer.prefix) {
                        const size_t k = kv8::packed_bytes(m.dim, true);
                        const size_t v = kv8::packed_bytes(m.dim, false);
                        const size_t capacity_tiles = prefix->nb[1] / (k + v);
                        const size_t tiles = first / 64;
                        for (int h = 0; h < prefix->ne[1]; ++h) {
                            auto base = static_cast<char *>(prefix->data) + h * prefix->nb[1];
                            visit(base, tiles * k);
                            visit(base + capacity_tiles * k, tiles * v);
                        }
                        live_ring(layer, int(boundary), [&](Tensor t, size_t offset, size_t n) {
                            visit(static_cast<char *>(t->data) + offset, n);
                        });
                        continue;
                    }
                    for (auto t : {layer.k, layer.v}) if (t)
                        for (int h = 0; h < t->ne[2]; ++h)
                            visit(static_cast<char *>(t->data) + h * t->nb[2], boundary * t->nb[1]);
                }
            };
            size_t bytes = 0;
            walk([&](void *, size_t n) { bytes += n; });
            Snapshot snapshot(dir, id, tokens.first(boundary), bytes);
            m.check_kv(int(boundary));
            if (snapshot.restore(walk)) {
                for (const auto & layer : m.mem)
                    if (layer.prefix) ggml_backend_tensor_set(layer.packed, &first, 0, sizeof(first));
                s.used = s.next_pos = int(boundary);
                fprintf(stderr, "prompt restored=%zu\n", boundary);
            } else {
                append(tokens.first(boundary), false);
                if (!m.ring_kv) m.unpack_keys();
                snapshot.save(walk);
            }
        } else {
            append(tokens.subspan(s.latest.end, boundary - s.latest.end), false);
        }
        std::swap(s.latest, s.previous);
        checkpoint(true, int(boundary));
        s.prefix.assign(tokens.begin(), tokens.begin() + boundary);
    }
    return tokens.subspan(boundary);
}

static llama_token winner(std::span<const float> candidates, int vocab) {
    auto lane = greedy(candidates.first(head_readers));
    float id = candidates[head_readers + lane];
    if (!(id >= 0 && id < vocab && std::trunc(id) == id)) throw runtime_error("invalid greedy token");
    return llama_token(id);
}

llama_token Decoder::append_greedy(std::span<const llama_token> tokens) {
    if (!impl->model.split_head) return greedy(append(tokens));
    return winner(impl->append(tokens, Projection::Candidates), impl->vocab);
}

std::span<const float> Decoder::last_logits() {
    auto & s = *impl;
    auto output = s.decode->logits;
    if (s.model.split_head) {
        if (!s.retry) s.retry = std::make_unique<Plan>(s.model);
        auto & p = *s.retry;
        auto row = output->src[1];
        GGML_ASSERT(ggml_is_contiguous(row) && ggml_nelements(row) == s.model.width);
        std::memcpy(p.input->data, row->data, ggml_nbytes(row));
        p.compute();
        output = p.logits;
    }
    return {static_cast<const float *>(output->data), size_t(s.vocab)};
}

bool Decoder::predict(std::span<const llama_token> shifted, int & past,
                      std::span<llama_token, verify_rows - 1> predictions) {
    auto & s = *impl;
    if (!s.hidden) return false;
    if (shifted.empty() || shifted.size() > verify_rows || shifted.size() > size_t(s.committed) || past < 0)
        throw std::invalid_argument("invalid NextN history");
    for (auto id : shifted) if (size_t(id) >= size_t(s.vocab)) throw std::invalid_argument("invalid token id");
    const int n = int(shifted.size());
    // Reserve room for the whole chain. The next call overwrites both
    // speculative KV slots with rows from the verified model.
    if (past > bucket - n - (verify_rows - 2)) past = 0;
    auto rows = static_cast<const char *>(s.hidden->data) + (s.committed - n) * s.hidden->nb[1];
    int pos = s.next_pos - n, slot = past;
    const auto known = shifted.back();
    for (size_t step = 0; step < predictions.size(); ++step) {
        auto & id = predictions[step];
        const int count = int(shifted.size());
        auto & plan = s.predictors[count - 1];
        if (!plan) plan = std::make_unique<Plan>(s.model, count);
        plan->text(pos, shifted);
        std::memcpy(plan->prior->data, rows, ggml_nbytes(plan->prior));
        // The same one-row plan can start or extend a chain. Limit only
        // the draft head. The verifier always uses the whole vocabulary.
        plan->logits->op_params[0] = (step == 0 ? first_draft_vocab : 8192) / 32;
        plan->run(slot);
        auto scores = static_cast<const float *>(plan->logits->data);
        id = winner({scores, 2 * head_readers}, s.vocab);
        if (step == 1) {
            // Reader maxima give a cheap uncertainty signal, not a true
            // top-two gap. A known token keeps the four-row verifier valid.
            float best = -INFINITY, second = -INFINITY;
            for (int i = 0; i < head_readers; ++i) {
                second = std::max(second, std::min(best, scores[i]));
                best = std::max(best, scores[i]);
            }
            if (best - second < 2.f) {
                predictions.back() = known;
                break;
            }
        }
        shifted = {&id, 1};
        rows = static_cast<const char *>(plan->hidden->data);
        pos += count;
        slot += count;
    }
    past += n;
    return true;
}

bool Decoder::supports_drafts() const { return impl->model.lookahead; }

bool Decoder::can_verify() const {
    // A different split-KV span can change FP32 reduction order even
    // for the first row of a perfectly causal batch.
    return supports_drafts() && impl->used + verify_rows <= impl->model.capacity &&
           impl->used % bucket + verify_rows <= bucket &&
           (!impl->model.ring_kv ||
            kv8::cold_rows(impl->used + 1) == kv8::cold_rows(impl->used + verify_rows));
}

Decoder::Verified Decoder::verify(std::span<const llama_token, verify_rows> tokens) {
    if (!can_verify()) throw std::invalid_argument("cannot verify this draft");
    auto candidates = impl->append(tokens, Projection::Verify);
    int n = 0;
    llama_token next;
    do {
        next = winner(candidates.subspan(n * 2 * head_readers, 2 * head_readers), impl->vocab);
        ++n;
    } while (n < verify_rows && tokens[n] == next);
    // The compact frontier depends only on the first (committed) row.
    // Future SET_ROWS overwrites rejected rows before attention sees them.
    impl->prefill->commit(n);
    impl->committed = n;
    impl->used -= verify_rows - n;
    impl->next_pos -= verify_rows - n;
    return {n, next};
}

llama_token greedy(std::span<const float> values) {
    // Reduce across the vector lanes only once, then find the first
    // matching row (including ties and a non-vector-aligned vocabulary).
    const size_t width = __riscv_vsetvlmax_e32m8();
    auto peak = __riscv_vfmv_v_f_f32m8(-INFINITY, width);
    // vfmax ignores a lone NaN and a finite winner can hide -Inf.
    auto classes = __riscv_vmv_v_x_u32m8(0, width);
    for (size_t i = 0; i < values.size(); i += width) {
        size_t vl = std::min(values.size() - i, width);
        auto x = __riscv_vle32_v_f32m8(values.data() + i, vl);
        peak = __riscv_vfmax_vv_f32m8_tu(peak, peak, x, vl);
        classes = __riscv_vor_vv_u32m8_tu(classes, classes, __riscv_vfclass_v_u32m8(x, vl), vl);
    }
    auto init = __riscv_vfmv_s_f_f32m1(-INFINITY, 1);
    float best = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m8_f32m1(peak, init, width));
    auto flags = __riscv_vredor_vs_u32m8_u32m1(classes, __riscv_vmv_v_x_u32m1(0, 1), width);
    constexpr unsigned nonfinite = (1u << 0) | (1u << 7) | (1u << 8) | (1u << 9);
    if (__riscv_vmv_x(flags) & nonfinite) throw runtime_error("invalid logits");
    for (size_t i = 0; i < values.size(); i += width) {
        size_t vl = std::min(values.size() - i, width);
        auto x = __riscv_vle32_v_f32m8(values.data() + i, vl);
        auto first = __riscv_vfirst_m_b4(__riscv_vmfeq_vf_f32m8_b4(x, best, vl), vl);
        if (first >= 0) return i + first;
    }
    throw runtime_error("no valid token");
}
