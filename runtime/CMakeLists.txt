# libpte_runtime: the ExecuTorch runtime (.pte + .ptd) as one shared library for the JVM.
# ExecuTorch is built from source as a subproject and linked in statically, so the library has no
# dependency on Python, libtorch or an ExecuTorch install. Build with ./build.sh.
cmake_minimum_required(VERSION 3.24)
project(pte_runtime LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# ExecuTorch's static libraries end up inside a shared library.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(EXECUTORCH_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/executorch"
    CACHE PATH "ExecuTorch source tree (fetched by build.sh)")
option(PTE_WITH_XNNPACK "Link the XNNPACK backend, for programs lowered to XNNPACK" ON)

if(NOT EXISTS "${EXECUTORCH_SOURCE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "No ExecuTorch source at ${EXECUTORCH_SOURCE_DIR}; run ./build.sh, which fetches it")
endif()

file(READ "${EXECUTORCH_SOURCE_DIR}/version.txt" _et_version)
string(STRIP "${_et_version}" _et_version)
set(PTE_EXECUTORCH_VERSION "${_et_version}" CACHE STRING "ExecuTorch version reported by the runtime")

# What ExecuTorch builds: the Module API, file and mmap loaders, .ptd (flat tensor) support, tensor helpers and
# the optimized CPU kernels. Everything else (pybind, devtools, LLM, Apple backends, tests) stays off.
macro(et_force_option name value)
  set(${name} ${value} CACHE BOOL "" FORCE)
endmacro()
et_force_option(EXECUTORCH_BUILD_EXTENSION_MODULE ON)
et_force_option(EXECUTORCH_BUILD_EXTENSION_DATA_LOADER ON)
et_force_option(EXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR ON)
et_force_option(EXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP ON)
et_force_option(EXECUTORCH_BUILD_EXTENSION_TENSOR ON)
et_force_option(EXECUTORCH_BUILD_KERNELS_OPTIMIZED ON)
et_force_option(EXECUTORCH_BUILD_XNNPACK ${PTE_WITH_XNNPACK})
et_force_option(EXECUTORCH_BUILD_PYBIND OFF)
et_force_option(EXECUTORCH_BUILD_DEVTOOLS OFF)
et_force_option(EXECUTORCH_BUILD_EXECUTOR_RUNNER OFF)
et_force_option(EXECUTORCH_BUILD_TESTS OFF)
et_force_option(EXECUTORCH_BUILD_COREML OFF)
et_force_option(EXECUTORCH_BUILD_MPS OFF)
et_force_option(EXECUTORCH_BUILD_EXTENSION_LLM OFF)
et_force_option(EXECUTORCH_BUILD_EXTENSION_LLM_RUNNER OFF)
et_force_option(EXECUTORCH_BUILD_KERNELS_LLM OFF)
et_force_option(EXECUTORCH_BUILD_KERNELS_QUANTIZED OFF)
et_force_option(EXECUTORCH_BUILD_KERNELS_TORCHAO OFF)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

add_subdirectory("${EXECUTORCH_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/executorch" EXCLUDE_FROM_ALL)

# Kernels and backends register themselves from static constructors, which the linker drops unless the
# whole archive is loaded.
executorch_target_link_options_shared_lib(optimized_native_cpu_ops_lib)

add_library(pte_runtime SHARED src/pte_runtime.cpp)
target_include_directories(pte_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_definitions(pte_runtime PRIVATE PTE_EXECUTORCH_VERSION="${PTE_EXECUTORCH_VERSION}")
target_link_libraries(
  pte_runtime
  PRIVATE executorch
          extension_module_static
          extension_data_loader
          extension_flat_tensor
          extension_named_data_map
          extension_tensor
          extension_threadpool
          optimized_native_cpu_ops_lib
)
if(PTE_WITH_XNNPACK)
  executorch_target_link_options_shared_lib(xnnpack_backend)
  target_link_libraries(pte_runtime PRIVATE xnnpack_backend)
endif()
# Only the pte_* functions are exported; ExecuTorch, XNNPACK and flatbuffers symbols stay private, so they
# cannot clash with other native libraries loaded into the same JVM.
set_target_properties(pte_runtime PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(APPLE)
  target_link_options(pte_runtime PRIVATE "LINKER:-exported_symbol,_pte_*")
elseif(UNIX)
  target_link_options(pte_runtime PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
endif()

add_executable(pte_run tools/pte_run.c)
target_link_libraries(pte_run PRIVATE pte_runtime)

install(TARGETS pte_runtime pte_run)
install(FILES include/pte_runtime.h DESTINATION include)
