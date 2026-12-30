#!/usr/bin/env bash
# Builds libpte_runtime (ExecuTorch, statically linked; CoreML on macOS) and the pte_run smoke tool, then
# libaoti_runtime (AOTInductor packages) against the libtorch of AOTI4onnx's environment, when it has one.
#
# ExecuTorch is fetched into third_party/executorch at ET_VERSION, which must match the executorch package
# pinned in pt2Topte/requirements.txt: the .pte files that converter writes are read by this runtime.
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
et_version="${ET_VERSION:-v1.2.0}"
et_dir="$here/third_party/executorch"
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

if [[ ! -f "$et_dir/CMakeLists.txt" ]]; then
    echo "fetching ExecuTorch $et_version" >&2
    mkdir -p "$(dirname -- "$et_dir")"
    git clone --depth 1 --branch "$et_version" https://github.com/pytorch/executorch.git "$et_dir"
fi
git -C "$et_dir" submodule update --init --depth 1 --jobs 8 "${et_submodules[@]}"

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
