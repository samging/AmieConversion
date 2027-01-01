#!/usr/bin/env bash
# Builds libpte_mlx_runtime, which runs a .pte on the GPU of a Mac with Apple silicon: ExecuTorch's MLX backend, compiled from
# its source, and the functions of pte_runtime.h. ExecuTorch and MLX themselves are linked from the llm2mlx environment (run
# ../../setupEnvs.sh llm2mlx first): MLX's Metal kernels take the whole Xcode to compile, and MLX's own package has them.
# ../build.sh runs it too, where it can.
#
# Output: ../dist/macos-aarch64/libpte_mlx_runtime.dylib
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/../.." && pwd)"
[[ "$(uname -s)" == Darwin && "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" == 1 ]] || { echo "MLX runs on a Mac with Apple silicon: nothing to build here" >&2; exit 1; }
# CMake builds for the shell's architecture, which under Rosetta is Intel's
[[ "$(uname -m)" == arm64 ]] || exec arch -arm64 /bin/bash "${BASH_SOURCE[0]}" "$@"

env="${PTE_MLX_ENV:-$root/llm2mlx/.venv}"
et_dir="${EXECUTORCH_SOURCE_DIR:-$root/runtime/third_party/executorch}"
build_dir="$root/runtime/build/mlx"
dist="$root/runtime/dist/macos-aarch64"
[[ -x "$env/bin/python" ]] || { echo "no environment at $env; run $root/setupEnvs.sh llm2mlx first (or set PTE_MLX_ENV)" >&2; exit 1; }
packages="$("$env/bin/python" -E -s -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
if [[ ! -f "$et_dir/CMakeLists.txt" ]]; then
    echo "fetching ExecuTorch v1.7.0" >&2
    git clone --depth 1 --branch v1.7.0 https://github.com/pytorch/executorch.git "$et_dir"
fi
[[ -f "$et_dir/third-party/flatbuffers/CMakeLists.txt" ]] || git -C "$et_dir" submodule update --init --depth 1 third-party/flatbuffers

# The reader of the programs is written from their schema
(cd "$et_dir" && "$env/bin/python" -E -s backends/mlx/serialization/generate.py --flatc "$env/bin/flatc" >/dev/null)
cmake -S "$here" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release -DEXECUTORCH_SOURCE_DIR="$et_dir" -DPTE_PACKAGES="$packages"
cmake --build "$build_dir" --parallel "$(getconf _NPROCESSORS_ONLN)"
mkdir -p "$dist"
cp "$build_dir/libpte_mlx_runtime.dylib" "$dist/"
echo "$dist/libpte_mlx_runtime.dylib"
