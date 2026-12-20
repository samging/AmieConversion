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
# Usage: setupEnvs.sh [AOTI4onnx] [pt2Topte] [pt2ToMlmodel] [llm2pte]   (no argument: all four)
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_version="${MODELRT_PYTHON_VERSION:-3.12}"
torch_version="2.11.0"

command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/" >&2; exit 1; }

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
        AOTI4onnx) make_env AOTI4onnx .venv -r "$root/AOTI4onnx/requirements.txt" ;;
        pt2Topte) make_env pt2Topte .venv -r "$root/pt2Topte/requirements.txt" ;;
        llm2pte) make_env llm2pte .venv -r "$root/llm2pte/requirements.txt" ;;
        pt2ToMlmodel) make_env pt2ToMlmodel venv "torch==$torch_version" torchvision coremltools ;;
        *) echo "unknown converter: $target" >&2; exit 2 ;;
    esac
done
