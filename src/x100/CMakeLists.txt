cmake_minimum_required(VERSION 3.18)
project(k3-x100 LANGUAGES C CXX)

# Use the same GGML revision as the binary SDK, but only its IME1 CPU kernels.
# The stock CPU graph adapter dispatches to the default SPERT backend (A100).
set(BUILD_SHARED_LIBS ON)
set(GGML_CPU_RISCV64_SPACEMIT ON)
set(SPACEMIT_RISCV_COMPILER_SUPPORT_VMADOT_S4 OFF)
set(SPERT_LIB "${SPERT_DIR}/lib/libspert.so")
set(GGML_RVV ON)
set(GGML_RV_ZFH ON)
set(GGML_RV_ZVFH ON)
set(GGML_RV_ZBA ON)
set(GGML_RV_ZICBOP ON)
set(GGML_NATIVE OFF)
set(GGML_LLAMAFILE OFF)
set(GGML_OPENMP ON)
set(GGML_ALL_WARNINGS OFF)
set(ggml "${CMAKE_BINARY_DIR}/source/ggml")
add_subdirectory("${ggml}" ggml)
if(NOT SPACEMIT_RISCV_COMPILER_SUPPORT_IME1 OR NOT GGML_OPENMP_ENABLED)
    message(FATAL_ERROR "X100 requires IME1 and OpenMP")
endif()
set_source_files_properties("${ggml}/src/ggml-cpu/spacemit/spacemit_spert_adapter.cpp"
    TARGET_DIRECTORY ggml-cpu PROPERTIES HEADER_FILE_ONLY ON)
# Route the graph planner and executor through our K-quant and plain-Q8 paths.
# traits.cpp retains the original entry points for all other operations.
set_property(SOURCE "${ggml}/src/ggml-cpu/ggml-cpu.c" TARGET_DIRECTORY ggml-cpu
    APPEND PROPERTY COMPILE_DEFINITIONS
    ggml_cpu_extra_work_size=x100_extra_work_size
    ggml_cpu_extra_compute_forward=x100_extra_compute_forward)
target_sources(ggml-cpu PRIVATE host.cpp matmul.cpp)
set_target_properties(ggml-cpu PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
