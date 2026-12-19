#!/usr/bin/env bash
# Builds libamie_runtime (ExecuTorch, statically linked) and the amie_run smoke tool.
#
# ExecuTorch is fetched into third_party/executorch at ET_VERSION, which must match the executorch package
# pinned in pt2Topte/requirements.txt: the .pte files that converter writes are read by this runtime.
# ExecuTorch's build generates its kernel registrations with Python; it uses pt2Topte's environment
# (run ../setupEnvs.sh pt2Topte first), so no package is installed anywhere else.
#
# Output: dist/<os>-<arch>/libamie_runtime.{dylib,so} and dist/<os>-<arch>/amie_run
# Usage: build.sh [--clean]
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname -- "$here")"
et_version="${ET_VERSION:-v1.2.0}"
et_dir="$here/third_party/executorch"
build_dir="$here/build"
python="${AMIE_BUILD_PYTHON:-$root/pt2Topte/.venv/bin/python}"

# Only the submodules the runtime build needs: flatbuffers for the program format, gflags (always configured), the optimized kernels'
# dependencies, and XNNPACK with its own.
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
)

case "$(uname -s)" in
    Darwin) os=macos; lib=libamie_runtime.dylib ;;
    Linux) os=linux; lib=libamie_runtime.so ;;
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
    echo "no Python at $python; run $root/setupEnvs.sh pt2Topte first (or set AMIE_BUILD_PYTHON)" >&2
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

cmake -S "$here" -B "$build_dir" ${generator[@]+"${generator[@]}"} \
    -DCMAKE_BUILD_TYPE=Release \
    -DPYTHON_EXECUTABLE="$python" \
    -DEXECUTORCH_SOURCE_DIR="$et_dir"
cmake --build "$build_dir" --target amie_runtime amie_run --parallel "$(getconf _NPROCESSORS_ONLN)"

mkdir -p "$dist"
cp "$build_dir/$lib" "$dist/$lib"
cp "$build_dir/amie_run" "$dist/amie_run"
if [[ "$os" == macos ]]; then
    # amie_run finds the library next to itself.
    install_name_tool -change "@rpath/$lib" "@executable_path/$lib" "$dist/amie_run" 2>/dev/null || true
    install_name_tool -id "@rpath/$lib" "$dist/$lib"
fi
echo "$dist/$lib"
