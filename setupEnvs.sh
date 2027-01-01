#!/usr/bin/env bash
# Installs the converters, side by side: each one's installer.txt names the script that installs it, in lines of the
# form script<NAME.sh>, and that script makes an isolated Python environment (uv) from the converter's requirements.txt.
# Nothing is installed into the system Python, and no converter sees another's packages.
#
#   AOTI4onnx/.venv     ONNX -> ExportedProgram (.pt2)              downloadNCONV_A.sh
#   pt2Topte/.venv      ExportedProgram -> ExecuTorch .pte + .ptd   downloadNCONV_B.sh
#   pt2ToMlmodel/venv   ExportedProgram -> CoreML .mlpackage        downloadNCONV_C.sh (venv/ is what seqPipeline.sh uses)
#   llm2pte/.venv       Hugging Face LLM weights -> ExecuTorch .pte downloadNCONV_D.sh (optimum-executorch)
#   llm2mlx/.venv       the same for a Mac's GPU, on MLX            downloadNCONV_E.sh (Apple silicon only)
#
# Each environment also gets pytest and pytest-cov, for ./testConverters.sh. What a converter's script prints is in
# installLogs/<converter>.log; the end of it is shown when the script failed, and the exit code is then 1.
#
# initModelOptimized needs the first two (about 1.3 GB). Once they are installed, a small model is converted from ONNX to a .pte
# as initModelOptimized does it (selfTest.py), so a converter that is incomplete is said here and not at the first model.
#
# Usage: setupEnvs.sh [AOTI4onnx] [pt2Topte] [pt2ToMlmodel] [llm2pte] [llm2mlx]   (no argument: all, llm2mlx on Apple silicon)
#        setupEnvs.sh --check                                          makes nothing, runs the small conversion
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
logs="$root/installLogs"

# What each converter must hold for amieconv to call it: a submodule without it (emptied, or at a commit of before
# amieconv) would make an environment that converts nothing
whole() {
    local file="$root/$1" needs="$2"
    [[ -f "$file" ]] || { echo "setupEnvs: $file is missing; fetch the submodules: git -C \"$root\" submodule update --init --recursive" >&2; return 1; }
    grep -q "$needs" "$file" || { echo "setupEnvs: $file has no \"$needs\", which amieconv calls: its submodule is at an older commit" >&2; return 1; }
}

wholeConverter() {
    case "$1" in
        AOTI4onnx) whole AOTI4onnx/onnx_aoti/onnx_aoti.py "def load_onnx_as_torch" ;;
        pt2Topte) whole pt2Topte/main.py "def convert(" ;;
        pt2ToMlmodel) whole pt2ToMlmodel/main.py "def convert_exported" ;;
    esac
}

selfTest() {
    wholeConverter AOTI4onnx && wholeConverter pt2Topte || return 1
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

# The scripts the installer.txt of [converter] names, one a line; 1 when it names none that can run. Only a file directly in
# the converter's own folder is run: a name with a / in it, or a link, could lead out of there. A line of another
# form (installer<package>, hardLinked<library>) is said and left alone.
scriptsOf() {
    local name="$1" dir="$root/$1" line script found=0
    local form='^script[[:space:]]*<([^<>]*)>$'
    [[ -f "$dir/installer.txt" ]] || { echo "$name: no $dir/installer.txt, which names its install script" >&2; return 1; }
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%$'\r'}"
        line="${line#"${line%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"
        [[ -z "$line" || "$line" == \#* ]] && continue
        if ! [[ "$line" =~ $form ]]; then
            echo "$name: installer.txt has a line that isn't script<NAME.sh>, left alone: $line" >&2
            continue
        fi
        script="${BASH_REMATCH[1]}"
        if ! [[ "$script" =~ ^[A-Za-z0-9_][A-Za-z0-9._-]*$ ]]; then
            echo "$name: installer.txt names '$script', which isn't a file of $dir: refused" >&2
            return 1
        fi
        [[ ! -e "$dir/$script" && -e "$dir/$script.sh" ]] && script="$script.sh"
        if [[ ! -f "$dir/$script" || -L "$dir/$script" ]]; then
            echo "$name: installer.txt names $script, but $dir has no such script" >&2
            return 1
        fi
        printf '%s\n' "$script"
        found=1
    done < "$dir/installer.txt"
    [[ $found -eq 1 ]] || { echo "$name: installer.txt names no script" >&2; return 1; }
}

# One converter, with everything it prints in its log
installOne() {
    local name="$1" scripts script
    exec >"$logs/$name.log" 2>&1 </dev/null
    wholeConverter "$name" || return 1
    scripts="$(scriptsOf "$name")" || return 1
    for script in $scripts; do
        echo "== $name/$script"
        (cd -- "$root/$name" && env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV bash "./$script") || return 1
    done
}

[[ "${1:-}" == "--check" ]] && { selfTest; exit; }

targets=("$@")
if [[ ${#targets[@]} -eq 0 ]]; then
    targets=(AOTI4onnx pt2Topte pt2ToMlmodel llm2pte)
    # Not uname -m, which says x86_64 under Rosetta
    [[ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" == 1 ]] && targets+=(llm2mlx)
fi
for target in "${targets[@]}"; do
    case "$target" in
        AOTI4onnx|pt2Topte|pt2ToMlmodel|llm2pte|llm2mlx) ;;
        *) echo "unknown converter: $target" >&2; exit 2 ;;
    esac
done
command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/" >&2; exit 1; }

mkdir -p "$logs"
echo "Installing ${targets[*]}, side by side; logs in $logs" >&2
pids=()
# Stopped halfway, nothing goes on in the background, where a Ctrl-C isn't heard
endTree() {
    local child
    for child in $(pgrep -P "$1"); do endTree "$child"; done
    kill "$1" 2>/dev/null || true
}
trap 'for pid in ${pids[@]+"${pids[@]}"}; do endTree "$pid"; done; echo "setupEnvs: stopped" >&2; exit 130' INT TERM
for target in "${targets[@]}"; do
    (
        begun=$SECONDS
        if (installOne "$target"); then
            echo "  $target installed in $((SECONDS - begun)) s" >&2
        else
            echo "  $target FAILED after $((SECONDS - begun)) s" >&2
            exit 1
        fi
    ) &
    pids+=($!)
done
failed=()
for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || failed+=("${targets[$i]}")
done
trap - INT TERM

for target in "${targets[@]}"; do
    sed -n -e "s/^note: /  $target: /p" -e '/left alone: /s/^/  /p' "$logs/$target.log" >&2
done

# installerGlobal.json, by which modelrt and vektor find the converters, says what is there now
for python in "$root"/{AOTI4onnx/.venv,pt2Topte/.venv,llm2pte/.venv,llm2mlx/.venv,pt2ToMlmodel/venv}/bin/python; do
    if [[ -x "$python" ]]; then "$python" -E -s "$root/updateGlobalPaths.py" --sync >&2; break; fi
done

if [[ ${#failed[@]} -gt 0 ]]; then
    for target in "${failed[@]}"; do
        echo "-- the end of $logs/$target.log" >&2
        tail -n 20 "$logs/$target.log" | sed 's/^/   /' >&2
    done
    echo "setupEnvs: not installed: ${failed[*]}. Run $root/setupEnvs.sh ${failed[*]} once that is put right" >&2
    exit 1
fi

# The small conversion uses these two
if [[ " ${targets[*]} " == *" AOTI4onnx "* || " ${targets[*]} " == *" pt2Topte "* ]]; then
    if [[ -x "$root/AOTI4onnx/.venv/bin/python" && -x "$root/pt2Topte/.venv/bin/python" ]]; then selfTest; fi
fi
