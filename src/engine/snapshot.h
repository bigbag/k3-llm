#pragma once
#include <sha256/sha256.h>
#include <llama.h>
#include <stdexcept>
#include <array>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <span>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

namespace {
// One trusted worker per private directory. The key covers the build, model,
// settings and exact prefix. Nothing from the file determines a tensor size.
class Snapshot {
    using Digest = std::array<unsigned char, SHA256_DIGEST_SIZE>;
    static constexpr const char * name = "prefix.k3";
    static constexpr const char * temp = "prefix.k3.tmp";
    int dir = -1;
    Digest key{};
    size_t bytes = 0;
public:
    Snapshot(const char * path, std::string_view id, std::span<const llama_token> prefix, size_t size)
        : bytes(size) {
        if (bytes > (64u << 20) - 2 * sizeof(Digest)) return;
        dir = open(path, O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW);
        struct stat st{};
        if (dir < 0 || fstat(dir, &st) || st.st_uid != geteuid() || (st.st_mode & 077)) {
            if (dir >= 0) close(dir);
            throw std::runtime_error("K3_PROMPT_DIR must be a private directory owned by the worker user");
        }
        sha256_t hash;
        sha256_init(&hash);
        sha256_update(&hash, reinterpret_cast<const unsigned char *>(id.data()), id.size());
        sha256_update(&hash, reinterpret_cast<const unsigned char *>(prefix.data()), prefix.size_bytes());
        sha256_final(&hash, key.data());
    }
    Snapshot(const Snapshot &) = delete;
    ~Snapshot() { if (dir >= 0) close(dir); }

    template<class Walk>
    bool restore(Walk walk) const {
        if (dir < 0) return false;
        int fd = openat(dir, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        if (fd < 0) return false;
        struct stat st{};
        Digest saved, expected, actual;
        bool match = !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_uid == geteuid() && !(st.st_mode & 077) &&
                     size_t(st.st_size) == bytes + 2 * sizeof(Digest) &&
                     read(fd, saved.data(), saved.size()) == ssize_t(saved.size()) && saved == key;
        std::unique_ptr<unsigned char[]> data;
        if (match) {
            data = std::make_unique_for_overwrite<unsigned char[]>(bytes);
            match = read(fd, data.get(), bytes) == ssize_t(bytes) &&
                    read(fd, expected.data(), expected.size()) == ssize_t(expected.size());
        }
        close(fd);
        if (!match) return false;
        sha256_hash(actual.data(), data.get(), bytes);
        if (actual != expected) return false;
        size_t offset = 0;
        walk([&](void * dst, size_t size) {
            std::memcpy(dst, data.get() + offset, size);
            offset += size;
        });
        return true;
    }

    template<class Walk>
    void save(Walk walk) const {
        if (dir < 0) return;
        int fd = openat(dir, temp, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
        if (fd < 0) {
            std::fprintf(stderr, "cannot create prefix.k3.tmp; skipping snapshot\n");
            return;
        }
        sha256_t hash;
        sha256_init(&hash);
        bool ok = write(fd, key.data(), key.size()) == ssize_t(key.size());
        walk([&](const void * src, size_t size) {
            if (!ok) return;
            sha256_update(&hash, static_cast<const unsigned char *>(src), size);
            ok = write(fd, src, size) == ssize_t(size);
        });
        Digest digest;
        sha256_final(&hash, digest.data());
        ok = ok && write(fd, digest.data(), digest.size()) == ssize_t(digest.size());
        if (close(fd) || !ok || renameat(dir, temp, dir, name)) {
            unlinkat(dir, temp, 0);
            std::fprintf(stderr, "could not save prompt snapshot\n");
        }
    }
};
} // namespace
