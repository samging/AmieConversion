#!/usr/bin/env bash
# Converts a model from one format to another, choosing the converter (and its own Python environment)
# from the two file extensions. See CONVERSIONS.md.
#
#   convert.sh model.onnx program.pt2      ONNX -> ExportedProgram                         (AOTI4onnx)
#   convert.sh model.onnx model.pte        ONNX -> ExportedProgram -> ExecuTorch + .ptd   (AOTI4onnx, pt2Topte)
#   convert.sh model.onnx model.mlpackage  ONNX -> ExportedProgram -> CoreML              (AOTI4onnx, pt2ToMlmodel)
#   convert.sh program.pt2 model.pte       ExportedProgram -> ExecuTorch + .ptd           (pt2Topte)
#   convert.sh program.pt2 model.mlpackage ExportedProgram -> CoreML                      (pt2ToMlmodel)
#
# Options:
#   --shape 1,3,224,224          static input shape, for ONNX input (default: from the model, dynamic dims = 1)
#   --backend xnnpack|portable   .pte kernels (default xnnpack)
#   --weights external|embedded  .pte weights in a .ptd next to it (default) or inside the .pte
#   --verify                     .pte: run it in ExecuTorch's Python runtime and compare with the program
#   --aoti                       with a .pt2 output: compile an AOTInductor package (libtorch) instead
#
# Environments come from ./setupEnvs.sh. Converter output goes to stderr; the last line on stdout is the result.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

usage() { sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }

positional=()
shape="" backend="xnnpack" weights="external" verify="" aoti=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --shape) shape="${2:?--shape needs a value}"; shift 2 ;;
        --backend) backend="${2:?--backend needs a value}"; shift 2 ;;
        --weights) weights="${2:?--weights needs a value}"; shift 2 ;;
        --verify) verify="--verify"; shift ;;
        --aoti) aoti=1; shift ;;
        -h|--help) usage ;;
        *) positional+=("$1"); shift ;;
    esac
done
[[ ${#positional[@]} -eq 2 ]] || usage

absolute() { (cd -- "$(dirname -- "$1")" && echo "$(pwd)/$(basename -- "$1")"); }
input="$(absolute "${positional[0]}")"
mkdir -p -- "$(dirname -- "${positional[1]}")"
output="$(absolute "${positional[1]}")"
[[ -f "$input" ]] || { echo "no input at $input" >&2; exit 2; }

# Runs a converter's Python in its own environment: its interpreter, its bin/ first on PATH, nothing from outside.
run_in() {
    local dir="$1" venv=""
    shift
    for candidate in .venv venv; do
        [[ -x "$root/$dir/$candidate/bin/python" ]] && { venv="$root/$dir/$candidate"; break; }
    done
    [[ -n "$venv" ]] || { echo "no environment for $dir; run $root/setupEnvs.sh $dir" >&2; exit 1; }
    (cd "$root/$dir" && env -u PYTHONPATH -u PYTHONHOME VIRTUAL_ENV="$venv" PATH="$venv/bin:$PATH" \
        "$venv/bin/python" -E -s "$@")
}

onnx_to_program() {
    if [[ -n "$aoti" ]]; then
        run_in AOTI4onnx onnx_aoti/onnx_aoti.py --input "$1" --output "$2" ${shape:+--input-shape "$shape"} >&2
        return
    fi
    # The export amie makes (amieconv): no compiler is needed for a program
    run_in AOTI4onnx -c '
import sys
root, source, output, shape = sys.argv[1:]
sys.path[:0] = [root, root + "/AOTI4onnx/onnx_aoti"]
import onnx
from amieconv.export import onnx_to_program
graph = onnx.load(source, load_external_data=False).graph
weights = {t.name for t in graph.initializer}
inputs = []
for i in graph.input:
    if i.name in weights:
        continue
    t = i.type.tensor_type
    kind = onnx.TensorProto.DataType.Name(t.elem_type).lower()
    kind = {"float": "float32", "double": "float64"}.get(kind, kind)
    dims = [int(d) for d in shape.split(",") if d.strip()] if shape and not inputs else [d.dim_value if d.dim_value > 0 else 1 for d in t.shape.dim]
    inputs.append({"name": i.name, "dtype": "float32" if kind == "float16" else kind, "shape": dims})
onnx_to_program(source, output, inputs)
' "$root" "$1" "$2" "$shape" >&2
}

program_to_pte() {
    run_in pt2Topte main.py --input "$1" --output "$2" --backend "$backend" --weights "$weights" $verify >&2
    echo "$2"
    local ptd="${2%.*}.ptd"
    [[ "$weights" == external && -f "$ptd" ]] && echo "$ptd"
    return 0
}

program_to_coreml() {
    run_in pt2ToMlmodel main.py --input "$1" --output "$2" >&2
    echo "$2"
}

# An ONNX input goes through an ExportedProgram first; it is kept next to the output.
program="$input"
case "$input" in
    *.onnx)
        case "$output" in
            *.pt2) onnx_to_program "$input" "$output"; echo "$output"; exit 0 ;;
            *.pte|*.mlpackage)
                [[ -n "$aoti" ]] && { echo "--aoti only applies to a .pt2 output" >&2; exit 2; }
                program="${output%.*}.program.pt2"
                onnx_to_program "$input" "$program" ;;
            *) echo "cannot convert .onnx to ${output##*/}" >&2; usage ;;
        esac ;;
    *.pt2) ;;
    *) echo "unsupported input ${input##*/}: give an .onnx or an ExportedProgram .pt2" >&2; usage ;;
esac

case "$output" in
    *.pte) program_to_pte "$program" "$output" ;;
    *.mlpackage) program_to_coreml "$program" "$output" ;;
    *) echo "cannot convert .pt2 to ${output##*/}: outputs are .pte or .mlpackage" >&2; usage ;;
esac
