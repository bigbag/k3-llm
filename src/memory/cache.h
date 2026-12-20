#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <sys/syscall.h>
#include <unistd.h>
#if __has_include(<asm/hwprobe.h>)
#include <asm/hwprobe.h>
#endif

namespace k3_cache {
inline constexpr std::size_t line = 64;

inline void require_flush() {
#if defined(SYS_riscv_hwprobe) && defined(RISCV_HWPROBE_KEY_ZICBOM_BLOCK_SIZE) && defined(RISCV_HWPROBE_EXT_ZICBOM)
    riscv_hwprobe props[] = {{RISCV_HWPROBE_KEY_IMA_EXT_0, 0}, {RISCV_HWPROBE_KEY_ZICBOM_BLOCK_SIZE, 0}};
    if (syscall(SYS_riscv_hwprobe, props, 2, 0, nullptr, 0) || !(props[0].value & RISCV_HWPROBE_EXT_ZICBOM)
        || props[1].value != line)
        throw std::runtime_error("memory probe requires userspace Zicbom with 64-byte blocks");
#else
    throw std::runtime_error("memory probe requires Linux hwprobe headers with Zicbom support");
#endif
}

inline void flush_line(const void * p) {
    asm volatile(".option push\n.option arch,+zicbom\ncbo.flush 0(%0)\n.option pop" :: "r"(p) : "memory");
}

// SDK realloc can leave partial lines at both ends. Issue each operation
// from inside the range, including the last byte's line but not its successor.
inline void flush(const void * data, std::size_t bytes) {
    const auto start = reinterpret_cast<std::uintptr_t>(data);
    for (auto p = start; p < start + bytes; p = (p | (line - 1)) + 1)
        flush_line(reinterpret_cast<const void *>(p));
    asm volatile("fence rw,rw" ::: "memory");
}
} // namespace k3_cache
