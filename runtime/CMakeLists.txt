# libpte_runtime: the ExecuTorch runtime (.pte + .ptd), and on Apple platforms CoreML (.mlpackage), as one shared
# library for the JVM; libaoti_runtime: AOTInductor packages on libtorch, when AOTI_TORCH_DIR names one.
# ExecuTorch is built from source as a subproject and linked in statically, so the library has no
# dependency on Python, libtorch or an ExecuTorch install. Build with ./build.sh.
cmake_minimum_required(VERSION 3.24)
# The oldest macOS the library loads on, ONNX Runtime's own; without it only the one it was built on
set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Oldest macOS the library runs on")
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

# What ExecuTorch builds: the Module API, file and mmap loaders, .ptd (flat tensor) support, tensor helpers, the
# optimized CPU kernels, and for language models (llm2pte) the LLM kernels (custom_sdpa, update_cache: attention over
# the KV cache in place) and the quantized ones (int8 embeddings). Everything else (pybind, devtools, the LLM runner
# and tokenizers, Apple backends, tests) stays off.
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
et_force_option(EXECUTORCH_BUILD_KERNELS_LLM ON)
et_force_option(EXECUTORCH_BUILD_KERNELS_LLM_AOT OFF)
et_force_option(EXECUTORCH_BUILD_KERNELS_QUANTIZED ON)
et_force_option(EXECUTORCH_BUILD_KERNELS_QUANTIZED_AOT OFF)
et_force_option(EXECUTORCH_BUILD_KERNELS_TORCHAO OFF)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

add_subdirectory("${EXECUTORCH_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/executorch" EXCLUDE_FROM_ALL)

# Attention's matrices by Apple's Accelerate and not by Eigen: ExecuTorch's code has it, its CMake build no option for it. A
# language model answers faster. It rounds otherwise, so a text can go on in other words; it predicts one as well.
if(APPLE)
  target_compile_definitions(cpublas PRIVATE ET_BUILD_FOR_APPLE)
  target_link_libraries(cpublas PUBLIC "-framework Accelerate")
endif()

# Kernels and backends register themselves from static constructors, which the linker drops unless the
# whole archive is loaded.
executorch_target_link_options_shared_lib(optimized_native_cpu_ops_lib)
executorch_target_link_options_shared_lib(custom_ops)
executorch_target_link_options_shared_lib(quantized_ops_lib)

add_library(pte_runtime SHARED src/pte_runtime.cpp)
# CoreML (.mlpackage) in the same library on Apple platforms: a system framework, so it adds no dependency
if(APPLE)
  enable_language(OBJCXX)
  target_sources(pte_runtime PRIVATE src/coreml_runtime.mm)
  set_source_files_properties(src/coreml_runtime.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
  target_link_libraries(pte_runtime PRIVATE "-framework CoreML" "-framework Foundation")
endif()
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
          custom_ops
          quantized_ops_lib
)
if(PTE_WITH_XNNPACK)
  executorch_target_link_options_shared_lib(xnnpack_backend)
  target_link_libraries(pte_runtime PRIVATE xnnpack_backend)
  target_compile_definitions(pte_runtime PRIVATE PTE_WITH_XNNPACK=1)
endif()
# Only the pte_* functions are exported; ExecuTorch, XNNPACK and flatbuffers symbols stay private, so they
# cannot clash with other native libraries loaded into the same JVM.
set_target_properties(pte_runtime PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(APPLE)
  target_link_options(pte_runtime PRIVATE "LINKER:-exported_symbol,_pte_*" "LINKER:-exported_symbol,_coreml_*")
elseif(UNIX)
  target_link_options(pte_runtime PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
endif()

add_executable(pte_run tools/pte_run.c)
target_link_libraries(pte_run PRIVATE pte_runtime)

install(TARGETS pte_runtime pte_run)
install(FILES include/pte_runtime.h DESTINATION include)
if(APPLE)
  install(FILES include/coreml_runtime.h DESTINATION include)
endif()

# libaoti_runtime: AOTInductor packages on libtorch, a library of its own since it links libtorch dynamically.
# AOTI_TORCH_DIR is the torch package that compiled the packages (build.sh takes AOTI4onnx's); empty: not built.
set(AOTI_TORCH_DIR "" CACHE PATH "torch package directory (site-packages/torch) to build libaoti_runtime against")
if(AOTI_TORCH_DIR)
  if(NOT EXISTS "${AOTI_TORCH_DIR}/include/torch/csrc/inductor/aoti_package/model_package_loader.h")
    message(FATAL_ERROR "No libtorch with AOTInductor at ${AOTI_TORCH_DIR}")
  endif()
  add_library(aoti_runtime SHARED src/aoti_runtime.cpp)
  target_include_directories(aoti_runtime
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${AOTI_TORCH_DIR}/include" "${AOTI_TORCH_DIR}/include/torch/csrc/api/include")
  # libtorch reports its errors as exceptions, whatever flags the ExecuTorch build set
  target_compile_options(aoti_runtime PRIVATE -fexceptions -frtti)
  foreach(lib torch torch_cpu c10)
    target_link_libraries(aoti_runtime PRIVATE
      "${AOTI_TORCH_DIR}/lib/${CMAKE_SHARED_LIBRARY_PREFIX}${lib}${CMAKE_SHARED_LIBRARY_SUFFIX}")
  endforeach()
  set_target_properties(aoti_runtime PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    BUILD_RPATH "${AOTI_TORCH_DIR}/lib" INSTALL_RPATH "${AOTI_TORCH_DIR}/lib")
  if(APPLE)
    target_link_options(aoti_runtime PRIVATE "LINKER:-exported_symbol,_aotirt_*")
  elseif(UNIX)
    target_link_options(aoti_runtime PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports_aoti.map")
  endif()
  install(TARGETS aoti_runtime)
  install(FILES include/aoti_runtime.h DESTINATION include)
endif()
