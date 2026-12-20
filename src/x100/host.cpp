#include "spacemit/ime.h"
#include "spacemit/ime_env.h"
#include "spacemit/spacemit_spert_adapter.h"
#include <omp.h>
#include <riscv_vector.h>
#include <sched.h>

// The SDK's C stream API treats core IDs as preferences and may silently
// substitute A100 workers. IME1 assembly requires exactly 256-bit registers.
extern "C" __attribute__((visibility("default"))) ggml_backend_buffer_type_t k3_x100_buft() {
    if (!ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime1 ||
        __riscv_vlenb() != 32 || unsigned(sched_getcpu()) >= 8) return nullptr;
    return ggml_backend_cpu_riscv64_spacemit_buffer_type();
}

int spacemit_spert_launch_graph_kernel(void (*kernel)(int, int, void *), void * data, int workers) {
    int failed = 0;
    #pragma omp parallel num_threads(workers)
    {
        if (omp_get_num_threads() != workers || !k3_x100_buft()) {
            #pragma omp atomic write
            failed = 1;
        }
        // All workers must agree before entering the first graph barrier.
        #pragma omp barrier
        if (!failed) kernel(omp_get_thread_num(), workers, data);
    }
    return failed;
}

void spacemit_spert_grid_sync() {
    #pragma omp barrier
}

// X100 has no A100 TCM. Let the kernels use their DRAM workspace directly.
void * spacemit_spert_shared_buffer(long * bytes) {
    *bytes = 0;
    return nullptr;
}
