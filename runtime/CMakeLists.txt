# libamie_runtime: the ExecuTorch runtime (.pte + .ptd) as one shared library for the JVM.
# ExecuTorch is built from source as a subproject and linked in statically, so the library has no
# dependency on Python, libtorch or an ExecuTorch install. Build with ./build.sh.
cmake_minimum_required(VERSION 3.24)
project(amie_runtime LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# ExecuTorch's static libraries end up inside a shared library.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(EXECUTORCH_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/executorch"
    CACHE PATH "ExecuTorch source tree (fetched by build.sh)")
option(AMIE_WITH_XNNPACK "Link the XNNPACK backend, for programs lowered to XNNPACK" ON)

if(NOT EXISTS "${EXECUTORCH_SOURCE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "No ExecuTorch source at ${EXECUTORCH_SOURCE_DIR}; run ./build.sh, which fetches it")
endif()

file(READ "${EXECUTORCH_SOURCE_DIR}/version.txt" _et_version)
string(STRIP "${_et_version}" _et_version)
set(AMIE_EXECUTORCH_VERSION "${_et_version}" CACHE STRING "ExecuTorch version reported by the runtime")

# What ExecuTorch builds: the Module API, file and mmap loaders, .ptd (flat tensor) support, tensor helpers and
# the optimized CPU kernels. Everything else (pybind, devtools, LLM, Apple backends, tests) stays off.
macro(amie_et_option name value)
  set(${name} ${value} CACHE BOOL "" FORCE)
endmacro()
amie_et_option(EXECUTORCH_BUILD_EXTENSION_MODULE ON)
amie_et_option(EXECUTORCH_BUILD_EXTENSION_DATA_LOADER ON)
amie_et_option(EXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR ON)
amie_et_option(EXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP ON)
amie_et_option(EXECUTORCH_BUILD_EXTENSION_TENSOR ON)
amie_et_option(EXECUTORCH_BUILD_KERNELS_OPTIMIZED ON)
amie_et_option(EXECUTORCH_BUILD_XNNPACK ${AMIE_WITH_XNNPACK})
amie_et_option(EXECUTORCH_BUILD_PYBIND OFF)
amie_et_option(EXECUTORCH_BUILD_DEVTOOLS OFF)
amie_et_option(EXECUTORCH_BUILD_EXECUTOR_RUNNER OFF)
amie_et_option(EXECUTORCH_BUILD_TESTS OFF)
amie_et_option(EXECUTORCH_BUILD_COREML OFF)
amie_et_option(EXECUTORCH_BUILD_MPS OFF)
amie_et_option(EXECUTORCH_BUILD_EXTENSION_LLM OFF)
amie_et_option(EXECUTORCH_BUILD_EXTENSION_LLM_RUNNER OFF)
amie_et_option(EXECUTORCH_BUILD_KERNELS_LLM OFF)
amie_et_option(EXECUTORCH_BUILD_KERNELS_QUANTIZED OFF)
amie_et_option(EXECUTORCH_BUILD_KERNELS_TORCHAO OFF)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

add_subdirectory("${EXECUTORCH_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/executorch" EXCLUDE_FROM_ALL)

# Kernels and backends register themselves from static constructors, which the linker drops unless the
# whole archive is loaded.
executorch_target_link_options_shared_lib(optimized_native_cpu_ops_lib)

add_library(amie_runtime SHARED src/amie_runtime.cpp)
target_include_directories(amie_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_definitions(amie_runtime PRIVATE AMIE_EXECUTORCH_VERSION="${AMIE_EXECUTORCH_VERSION}")
target_link_libraries(
  amie_runtime
  PRIVATE executorch
          extension_module_static
          extension_data_loader
          extension_flat_tensor
          extension_named_data_map
          extension_tensor
          extension_threadpool
          optimized_native_cpu_ops_lib
)
if(AMIE_WITH_XNNPACK)
  executorch_target_link_options_shared_lib(xnnpack_backend)
  target_link_libraries(amie_runtime PRIVATE xnnpack_backend)
endif()
# Only the amie_* functions are exported; ExecuTorch, XNNPACK and flatbuffers symbols stay private, so they
# cannot clash with other native libraries loaded into the same JVM.
set_target_properties(amie_runtime PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(APPLE)
  target_link_options(amie_runtime PRIVATE "LINKER:-exported_symbol,_amie_*")
elseif(UNIX)
  target_link_options(amie_runtime PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
endif()

add_executable(amie_run tools/amie_run.c)
target_link_libraries(amie_run PRIVATE amie_runtime)

install(TARGETS amie_runtime amie_run)
install(FILES include/amie_runtime.h DESTINATION include)
