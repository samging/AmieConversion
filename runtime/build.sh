#!/usr/bin/env bash
# Builds libpte_runtime (ExecuTorch, statically linked; CoreML on macOS) and the pte_run smoke tool, then
# libaoti_runtime (AOTInductor packages) against the libtorch of AOTI4onnx's environment, when it has one.
#
# ExecuTorch is fetched into third_party/executorch at ET_VERSION, which must not be older than the executorch package
# pinned in pt2Topte/requirements.txt and llm2pte/requirements.txt: ExecuTorch reads the .pte files of earlier versions.
# 1.7.0 keeps XNNPACK's packed weights in a file (pte_model_load_with), which 1.2.0 can't.
# ExecuTorch's build generates its kernel registrations with Python; it uses pt2Topte's environment
# (run ../setupEnvs.sh pt2Topte first), so no package is installed anywhere else.
#
# Output: dist/<os>-<arch>/libpte_runtime.{dylib,so}, dist/<os>-<arch>/pte_run and dist/<os>-<arch>/libaoti_runtime.{dylib,so}
# and dist/licenses, the licenses of what libpte_runtime has linked in
# libaoti_runtime finds libtorch where it was built against (AOTI_TORCH_DIR, default AOTI4onnx/.venv's torch)
# Usage: build.sh [--clean]
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname -- "$here")"
et_version="${ET_VERSION:-v1.7.0}"
et_dir="$here/third_party/executorch"
# On a Mac, a newer pthreadpool than ExecuTorch's. Its workers wait for the next piece of work spinning, then asleep; the
# one of ExecuTorch 1.7.0 spins holding the lock the others need, so they sleep between any two operators of a model. Let go
# of it once ExecuTorch has this commit itself, but keep the longer spinning (below).
pthreadpool_commit="9d51f1e8a0dfe61fa3def14b11a06f0073c8a803"
build_dir="$here/build"
python="${PTE_BUILD_PYTHON:-$root/pt2Topte/.venv/bin/python}"

# Only the submodules the runtime build needs: flatbuffers for the program format, gflags (always configured), the optimized kernels'
# dependencies, XNNPACK with its own, and torchao, whose CPU kernels the LLM attention (custom_sdpa) is built on.
et_submodules=(
    third-party/flatbuffers
    third-party/flatcc
    third-party/gflags
    third-party/json
    third-party/pocketfft
    kernels/optimized/third-party/eigen
    backends/xnnpack/third-party/XNNPACK
    backends/xnnpack/third-party/FP16
    backends/xnnpack/third-party/FXdiv
    backends/xnnpack/third-party/cpuinfo
    backends/xnnpack/third-party/pthreadpool
    third-party/ao
)

case "$(uname -s)" in
    Darwin) os=macos; lib=libpte_runtime.dylib; aoti_lib=libaoti_runtime.dylib ;;
    Linux) os=linux; lib=libpte_runtime.so; aoti_lib=libaoti_runtime.so ;;
    *) echo "unsupported OS: $(uname -s)" >&2; exit 1 ;;
esac
case "$(uname -m)" in
    arm64|aarch64) arch=aarch64 ;;
    x86_64|amd64) arch=x86_64 ;;
    *) echo "unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac
dist="$here/dist/$os-$arch"

if [[ "${1:-}" == "--clean" ]]; then
    rm -rf "$build_dir" "$here/dist"
fi

if [[ ! -x "$python" ]]; then
    echo "no Python at $python; run $root/setupEnvs.sh pt2Topte first (or set PTE_BUILD_PYTHON)" >&2
    exit 1
fi

# One of another version becomes this one in its place
if [[ -f "$et_dir/CMakeLists.txt" && "$(git -C "$et_dir" rev-parse HEAD)" != "$(git -C "$et_dir" rev-parse --quiet --verify "refs/tags/$et_version^{commit}")" ]]; then
    echo "fetching ExecuTorch $et_version in place of the version that is here" >&2
    git -C "$et_dir" fetch --depth 1 origin tag "$et_version" 2>/dev/null || git -C "$et_dir" fetch --depth 1 origin "$et_version"
    git -C "$et_dir" checkout --force FETCH_HEAD
fi
if [[ ! -f "$et_dir/CMakeLists.txt" ]]; then
    echo "fetching ExecuTorch $et_version" >&2
    mkdir -p "$(dirname -- "$et_dir")"
    git clone --depth 1 --branch "$et_version" https://github.com/pytorch/executorch.git "$et_dir"
fi
# --force: pthreadpool is at another commit, and changed, after an earlier build
git -C "$et_dir" submodule update --init --force --depth 1 --jobs 8 "${et_submodules[@]}"
if [[ "$os" == macos ]]; then
    pool="$et_dir/backends/xnnpack/third-party/pthreadpool"
    git -C "$pool" fetch --quiet --depth 1 origin "$pthreadpool_commit"
    git -C "$pool" checkout --quiet --force "$pthreadpool_commit"
    # It spins as long as it does on Android, a hundred times longer than elsewhere: an operator of a model takes less time
    # than waking a thread. No option of its build says it. A small language model answers a fifth faster
    spinning="$pool/src/threadpool-common.h"
    sed 's/^#if defined(__ANDROID__)$/#if defined(__ANDROID__) || defined(__APPLE__)/' "$spinning" > "$spinning.new" && mv "$spinning.new" "$spinning"
    [[ "$(grep -c '^#if defined(__ANDROID__) || defined(__APPLE__)$' "$spinning")" == 1 ]] || { echo "pthreadpool $pthreadpool_commit sets its spinning elsewhere than in $spinning" >&2; exit 1; }
fi

generator=()
command -v ninja >/dev/null && generator=(-G Ninja)

# The torch that compiles AOTInductor packages (AOTI4onnx's) is the one libaoti_runtime must run them with
aoti_python="$root/AOTI4onnx/.venv/bin/python"
torch_dir="${AOTI_TORCH_DIR:-}"
if [[ -z "$torch_dir" && -x "$aoti_python" ]]; then
    torch_dir="$("$aoti_python" -E -s -c 'import os, torch; print(os.path.dirname(torch.__file__))' 2>/dev/null || true)"
fi
[[ -n "$torch_dir" ]] || echo "no torch in $aoti_python: libaoti_runtime is not built (run $root/setupEnvs.sh AOTI4onnx, or set AOTI_TORCH_DIR)" >&2

cmake -S "$here" -B "$build_dir" ${generator[@]+"${generator[@]}"} \
    -DCMAKE_BUILD_TYPE=Release \
    -DPYTHON_EXECUTABLE="$python" \
    -DEXECUTORCH_SOURCE_DIR="$et_dir" \
    -DAOTI_TORCH_DIR="$torch_dir"
targets=(pte_runtime pte_run)
[[ -n "$torch_dir" ]] && targets+=(aoti_runtime)
cmake --build "$build_dir" --target "${targets[@]}" --parallel "$(getconf _NPROCESSORS_ONLN)"

mkdir -p "$dist"
cp "$build_dir/$lib" "$dist/$lib"
cp "$build_dir/pte_run" "$dist/pte_run"
if [[ "$os" == macos ]]; then
    # pte_run finds the library next to itself.
    install_name_tool -change "@rpath/$lib" "@executable_path/$lib" "$dist/pte_run" 2>/dev/null || true
    install_name_tool -id "@rpath/$lib" "$dist/$lib"
fi
# What is linked in asks that its license goes along: licenses/<path in ExecuTorch>, the same on every system
licenses="$here/dist/licenses"
rm -rf "$licenses"
for part in . "${et_submodules[@]}"; do
    find "$et_dir/$part" -maxdepth 1 -type f \( -iname 'LICENSE*' -o -iname 'COPYING*' -o -iname 'NOTICE*' \) | while IFS= read -r file; do
        mkdir -p "$licenses/$part"
        cp "$file" "$licenses/$part/"
    done
done
echo "$dist/$lib"
if [[ -n "$torch_dir" ]]; then
    cp "$build_dir/$aoti_lib" "$dist/$aoti_lib"
    [[ "$os" == macos ]] && install_name_tool -id "@rpath/$aoti_lib" "$dist/$aoti_lib"
    echo "$dist/$aoti_lib"
fi
# The GPU of a Mac with Apple silicon, when its environment is there
if [[ "$os-$arch" == macos-aarch64 ]]; then
    if [[ -x "$root/llm2mlx/.venv/bin/python" ]]; then "$here/mlx/build.sh"
    else echo "no environment at $root/llm2mlx/.venv: libpte_mlx_runtime is not built (run $root/setupEnvs.sh llm2mlx)" >&2; fi
fi
