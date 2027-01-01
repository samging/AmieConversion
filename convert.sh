#!/usr/bin/env bash
# Converts a model from one format to another, choosing the converter (and its own Python environment)
# from the two file extensions. See CONVERSIONS.md.
#
#   convert.sh model.onnx program.pt2      ONNX -> ExportedProgram                         (AOTI4onnx)
#   convert.sh model.onnx model.pte        ONNX -> ExportedProgram -> ExecuTorch + .ptd   (AOTI4onnx, pt2Topte)
#   convert.sh model.onnx model.mlpackage  ONNX -> ExportedProgram -> CoreML              (AOTI4onnx, pt2ToMlmodel)
#   convert.sh program.pt2 model.pte       ExportedProgram -> ExecuTorch + .ptd           (pt2Topte)
#   convert.sh program.pt2 model.mlpackage ExportedProgram -> CoreML                      (pt2ToMlmodel)
#   convert.sh model.pt program.pt2        TorchScript -> ExportedProgram, and as above to .pte or .mlpackage
#   convert.sh model.gguf model.pte        a language model -> ExecuTorch                 (llm2pte)
#   convert.sh model.gguf model.mlpackage  a language model -> CoreML                     (llm2pte, pt2ToMlmodel)
#   convert.sh <any of them> out.pt2 --aoti  an AOTInductor package                       (AOTI4onnx)
#
# Options:
#   --shape 1,3,224,224          static shape of the first input, for ONNX and TorchScript (default: from the model, dynamic dims = 1)
#   --tokens 512                 a language model's text with its answer; a TorchScript or ONNX text model's sequence
#   --backend xnnpack|portable   .pte kernels (default xnnpack)
#   --weights external|embedded  .pte weights in a .ptd next to it (default) or inside the .pte
#   --verify                     .pte: run it in ExecuTorch's Python runtime and compare with the program
#   --aoti                       with a .pt2 output: compile an AOTInductor package (libtorch) instead
#
# Environments come from ./setupEnvs.sh. Converter output goes to stderr; the last line on stdout is the result.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

usage() { sed -n '2,25p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }

positional=()
shape="" tokens="" backend="xnnpack" weights="external" verify="" aoti=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --shape) shape="${2:?--shape needs a value}"; shift 2 ;;
        --tokens) tokens="${2:?--tokens needs a value}"; shift 2 ;;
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
    # The export Vektor makes (amieconv): no compiler is needed for a program
    run_in AOTI4onnx -c '
import sys
root, source, output, shape, tokens = sys.argv[1:]
sys.path[:0] = [root, root + "/AOTI4onnx/onnx_aoti"]
import onnx
from amieconv.digest import cache_of
from amieconv.export import onnx_to_program
graph = onnx.load(source, load_external_data=False).graph
cache = {i.name for i in cache_of(graph)[0]}
weights = {t.name for t in graph.initializer} | cache
inputs = []
for i in graph.input:
    if i.name in weights:
        continue
    t = i.type.tensor_type
    kind = onnx.TensorProto.DataType.Name(t.elem_type).lower()
    kind = {"float": "float32", "double": "float64"}.get(kind, kind)
    dims = [int(d) for d in shape.split(",") if d.strip()] if shape and not inputs else [d.dim_value if d.dim_value > 0 else 1 for d in t.shape.dim]
    if cache and not shape:  # a text generator: its ids, mask and positions are one text long
        dims = [1, int(tokens or 512)]
    inputs.append({"name": i.name, "dtype": "float32" if kind == "float16" else kind, "shape": dims})
onnx_to_program(source, output, inputs)
' "$root" "$1" "$2" "$shape" "$tokens" >&2
}

torchscript_to_program() {
    run_in AOTI4onnx -c '
import sys
root, source, output, shape, tokens = sys.argv[1:]
sys.path[:0] = [root]
from amieconv.digest import any_file
from amieconv.export import torchscript_to_program
said = any_file(source)
inputs = []
for i in said["inputs"]:
    if shape and not inputs:
        dims = [int(d) for d in shape.split(",") if d.strip()]
    elif i["shape"] is None:
        sys.exit("the model does not say the shape of " + i["name"] + "; give it with --shape")
    else:
        dims = [d if isinstance(d, int) else int(tokens or 128) if d == "sequence" else 1 for d in i["shape"]]
    ids = i["name"] in said["index_bounds"]
    fill = "ids" if ids else "ones" if i["dtype"].startswith("int") else "pattern"
    inputs.append({"name": i["name"], "dtype": i["dtype"], "shape": dims, "fill": fill, "high": said["index_bounds"].get(i["name"])})
torchscript_to_program(source, output, inputs)
' "$root" "$1" "$2" "$shape" "$tokens" >&2
}

program_to_aoti() {
    run_in AOTI4onnx -c '
import sys
sys.path[:0] = [sys.argv[1]]
from amieconv.lower import program_to_aoti
program_to_aoti(sys.argv[2], sys.argv[3])
' "$root" "$1" "$2" >&2
    echo "$2"
}

# plain: standard operators in float, for CoreML and AOTInductor; else what ExecuTorch takes (.pt2 or .pte)
gguf_to() {
    run_in llm2pte -c '
import sys, tempfile
root, how, source, output, tokens = sys.argv[1:]
sys.path[:0] = [root]
from pathlib import Path
from amieconv import llm
with tempfile.TemporaryDirectory(dir=Path(output).parent) as work:
    unpacked = llm.unpack(source, work + "/source")["path"]
    if how == "plain":
        llm.export_plain(unpacked, output, int(tokens or 512))
    else:
        llm.export(unpacked, output, int(tokens or 1024), "8da8w")
' "$root" "$1" "$2" "$3" "$tokens" >&2
}

program_to_pte() {
    run_in pt2Topte main.py --input "$1" --output "$2" --backend "$backend" --weights "$weights" $verify >&2
    echo "$2"
    local ptd="${2%.*}.ptd"
    [[ "$weights" == external && -f "$ptd" ]] && echo "$ptd"
    return 0
}

program_to_coreml() {
    # Through amieconv, which rewrites the operators coremltools doesn't know
    run_in pt2ToMlmodel -c '
import sys
sys.path[:0] = [sys.argv[1]]
from amieconv.lower import program_to_mlpackage
program_to_mlpackage(sys.argv[2], sys.argv[3])
' "$root" "$1" "$2" >&2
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
    *.pt|*.pth|*.torchscript)
        if [[ "$output" == *.pt2 && -z "$aoti" ]]; then torchscript_to_program "$input" "$output"; echo "$output"; exit 0; fi
        program="${output%.*}.program.pt2"
        torchscript_to_program "$input" "$program" ;;
    *.gguf)
        if [[ "$output" == *.pt2 && -z "$aoti" || "$output" == *.pte ]]; then
            gguf_to executorch "$input" "$output"
            echo "$output"
            for ptd in "${output%.*}".ptd "${output%.*}".[0-9]*.ptd; do [[ "$output" == *.pte && -f "$ptd" ]] && echo "$ptd"; done
            exit 0
        fi
        program="${output%.*}.program.pt2"
        gguf_to plain "$input" "$program" ;;
    *.pt2) ;;
    *) echo "unsupported input ${input##*/}: give an .onnx, an ExportedProgram .pt2, a TorchScript .pt or a .gguf" >&2; usage ;;
esac

case "$output" in
    *.pte) program_to_pte "$program" "$output" ;;
    *.mlpackage) program_to_coreml "$program" "$output" ;;
    *.pt2) [[ -n "$aoti" ]] || { echo "${input##*/} is an ExportedProgram already; --aoti compiles it" >&2; exit 2; }
        program_to_aoti "$program" "$output" ;;
    *) echo "cannot convert .pt2 to ${output##*/}: outputs are .pte, .mlpackage or, with --aoti, .pt2" >&2; usage ;;
esac
