# libpte_mlx_runtime: the functions of pte_runtime.h on ExecuTorch's MLX backend, for the GPU of a Mac with Apple silicon.
# Build it with build.sh. Only the backend is compiled, from ExecuTorch's source; ExecuTorch's and MLX's libraries are those of
# the llm2mlx environment, whose folders are linked beside this library where it is used (modelrt's MlxRuntime).
#
# ExecuTorch's wheel has the backend built, with an MLX in it, but of the macOS 15 SDK: an M5's neural accelerators, which read
# a prompt two to three times faster, are left out. MLX's own package for macOS 26 has them, and Xcode isn't needed.
cmake_minimum_required(VERSION 3.24)
set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Oldest macOS the library runs on, as MLX's own")
project(pte_mlx_runtime LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin" OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
  message(FATAL_ERROR "MLX runs on a Mac with Apple silicon, not on ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}")
endif()
set(EXECUTORCH_SOURCE_DIR "" CACHE PATH "ExecuTorch's source")
set(PTE_PACKAGES "" CACHE PATH "The site-packages of the llm2mlx environment")

# The backend, its headers and its libraries must be of one version
set(executorch_version 1.7.0)
set(mlx_version 0.32.5)
file(READ "${EXECUTORCH_SOURCE_DIR}/version.txt" _source)
string(STRIP "${_source}" _source)
if(NOT _source STREQUAL executorch_version)
  message(FATAL_ERROR "ExecuTorch's source is ${_source}, not ${executorch_version}")
endif()
foreach(_package "executorch-${executorch_version}" "mlx_metal-${mlx_version}")
  if(NOT EXISTS "${PTE_PACKAGES}/${_package}.dist-info")
    message(FATAL_ERROR "no ${_package} in ${PTE_PACKAGES}: ../../setupEnvs.sh llm2mlx installs it")
  endif()
endforeach()
set(_et "${PTE_PACKAGES}/executorch")
set(_mlx "${PTE_PACKAGES}/mlx")

# What of the source is included by its whole name, and nothing else of it: the rest of the headers are the libraries' own
set(_headers "${CMAKE_CURRENT_BINARY_DIR}/headers/executorch")
file(MAKE_DIRECTORY "${_headers}/extension/llm" "${_headers}/backends")
file(CREATE_LINK "${EXECUTORCH_SOURCE_DIR}/extension/llm/cache" "${_headers}/extension/llm/cache" SYMBOLIC)
file(CREATE_LINK "${EXECUTORCH_SOURCE_DIR}/backends/mlx" "${_headers}/backends/mlx" SYMBOLIC)

set(_backend "${EXECUTORCH_SOURCE_DIR}/backends/mlx/runtime")
set(_cache "${EXECUTORCH_SOURCE_DIR}/extension/llm/cache")
add_library(pte_mlx_runtime SHARED
  ../src/pte_runtime.cpp
  "${_backend}/MLXLoader.cpp" "${_backend}/MLXBackend.cpp" "${_backend}/mlx_mutable_state.cpp"
  "${_cache}/cache_registry.cpp" "${_cache}/cell_cache.cpp")
target_compile_features(pte_mlx_runtime PRIVATE cxx_std_20)
target_compile_definitions(pte_mlx_runtime PRIVATE
  PTE_WITH_MLX=1 PTE_EXECUTORCH_VERSION="${executorch_version}" C10_USING_CUSTOM_GENERATED_MACROS)
target_include_directories(pte_mlx_runtime PRIVATE ../include)
target_include_directories(pte_mlx_runtime SYSTEM PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}/headers" "${_backend}" "${EXECUTORCH_SOURCE_DIR}/third-party/flatbuffers/include"
  "${_et}/include" "${_et}/include/executorch/runtime/core/portable_type/c10" "${_mlx}/include" "${_mlx}/include/metal_cpp")
target_link_libraries(pte_mlx_runtime PRIVATE
  "${_et}/lib/libexecutorch.dylib" "${_mlx}/lib/libmlx.dylib" "-framework Metal" "-framework Foundation")
set_target_properties(pte_mlx_runtime PROPERTIES
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
  # It finds the two beside itself, and MLX its kernels: no variable of the environment is needed
  BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "@loader_path" INSTALL_NAME_DIR "@rpath")
target_link_options(pte_mlx_runtime PRIVATE "LINKER:-exported_symbol,_pte_*")
