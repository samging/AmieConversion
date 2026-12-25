#!/usr/bin/env bash
# Creates one isolated Python environment per converter, with uv. Nothing is installed into the system Python,
# and no converter sees another's packages.
#
#   AOTI4onnx/.venv     ONNX -> ExportedProgram (.pt2)            AOTI4onnx/requirements.txt
#   pt2Topte/.venv      ExportedProgram -> ExecuTorch .pte + .ptd  pt2Topte/requirements.txt
#   llm2pte/.venv       Hugging Face LLM weights -> ExecuTorch .pte llm2pte/requirements.txt (optimum-executorch)
#   pt2ToMlmodel/venv   ExportedProgram -> CoreML .mlpackage       the packages of pt2ToMlmodel/downloadNCONV_C.sh
#
# Each environment also gets pytest and pytest-cov, for ./testConverters.sh.
#
# pt2ToMlmodel keeps its venv/ name, which seqPipeline.sh uses. Its requirements.txt is not used: it pins
# tensorflow==1.14.0, which has no wheel for Python 3.12.
#
# initModOptim needs the first two (about 1.3 GB). Once both are there, a small model is converted from ONNX to a .pte
# as initModOptim does it (selfTest.py), so a converter that is incomplete is said here and not at the first model.
#
# Usage: setupEnvs.sh [AOTI4onnx] [pt2Topte] [pt2ToMlmodel] [llm2pte]   (no argument: all four)
#        setupEnvs.sh --check                                          makes nothing, runs the small conversion
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_version="${MODELRT_PYTHON_VERSION:-3.12}"
torch_version="2.11.0"

# What each converter must hold for amieconv to call it: a submodule without it (emptied, or at a commit of before
# amieconv) would make an environment that converts nothing
whole() {
    local file="$root/$1" needs="$2"
    [[ -f "$file" ]] || { echo "setupEnvs: $file is missing; fetch the submodules: git -C \"$root\" submodule update --init --recursive" >&2; return 1; }
    grep -q "$needs" "$file" || { echo "setupEnvs: $file has no \"$needs\", which amieconv calls: its submodule is at an older commit" >&2; return 1; }
}

selfTest() {
    whole AOTI4onnx/onnx_aoti/onnx_aoti.py "def load_onnx_as_torch" && whole pt2Topte/main.py "def convert(" || return 1
    local work status=0
    for dir in AOTI4onnx pt2Topte; do
        [[ -x "$root/$dir/.venv/bin/python" ]] || { echo "setupEnvs: $dir has no environment; run $root/setupEnvs.sh $dir" >&2; return 1; }
    done
    work="$(mktemp -d)"
    echo "== a small model, onnx -> pt2 -> pte" >&2
    PATH="$root/AOTI4onnx/.venv/bin:$PATH" "$root/AOTI4onnx/.venv/bin/python" -E -s "$root/selfTest.py" export "$work" >&2 &&
        PATH="$root/pt2Topte/.venv/bin:$PATH" "$root/pt2Topte/.venv/bin/python" -E -s "$root/selfTest.py" lower "$work" >&2 || status=1
    rm -rf "$work"
    [[ $status -eq 0 ]] && echo "The converters work." >&2 || echo "setupEnvs: the small conversion failed (above)" >&2
    if ! compgen -G "$root/runtime/dist/*/libpte_runtime.*" >/dev/null; then
        echo "setupEnvs: $root/runtime/dist has no libpte_runtime, which runs a .pte; runtime/build.sh builds it" >&2
    fi
    return $status
}

[[ "${1:-}" == "--check" ]] && { selfTest; exit; }

command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/" >&2; exit 1; }

# The packages of [dir]: its requirements.txt, else the ones it is known to work with (a commit without the file)
packages() {
    local dir="$1"
    shift
    if [[ -f "$root/$dir/requirements.txt" ]] && grep -q "==" "$root/$dir/requirements.txt"; then
        printf '%s\n' -r "$root/$dir/requirements.txt"
    else
        echo "setupEnvs: $dir pins no versions in a requirements.txt; using $*" >&2
        printf '%s\n' "$@"
    fi
}

make_env() {
    local dir="$1" env="$2"
    shift 2
    echo "== $dir ($env)" >&2
    uv venv --allow-existing --python "$python_version" "$root/$dir/$env" >&2
    uv pip install --python "$root/$dir/$env/bin/python" "$@" >&2
    uv pip install --python "$root/$dir/$env/bin/python" pytest pytest-cov >&2
}

targets=("$@")
[[ ${#targets[@]} -eq 0 ]] && targets=(AOTI4onnx pt2Topte pt2ToMlmodel llm2pte)

for target in "${targets[@]}"; do
    case "$target" in
        AOTI4onnx)
            whole AOTI4onnx/onnx_aoti/onnx_aoti.py "def load_onnx_as_torch"
            # onnx2pytorch: 0.6.1 calls convert_operations with an argument more, which breaks onnx_op_handler
            args=(); while IFS= read -r line; do args+=("$line"); done < <(packages AOTI4onnx "torch==$torch_version" numpy onnx "onnx2pytorch==0.6.0" onnxslim onnxruntime)
            make_env AOTI4onnx .venv "${args[@]}" ;;
        pt2Topte)
            whole pt2Topte/main.py "def convert("
            args=(); while IFS= read -r line; do args+=("$line"); done < <(packages pt2Topte "torch==$torch_version" "executorch==1.2.0")
            make_env pt2Topte .venv "${args[@]}" ;;
        llm2pte) make_env llm2pte .venv -r "$root/llm2pte/requirements.txt" ;;
        pt2ToMlmodel) make_env pt2ToMlmodel venv "torch==$torch_version" torchvision coremltools ;;
        *) echo "unknown converter: $target" >&2; exit 2 ;;
    esac
done

if [[ -x "$root/AOTI4onnx/.venv/bin/python" && -x "$root/pt2Topte/.venv/bin/python" ]]; then selfTest; fi
