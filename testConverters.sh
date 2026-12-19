#!/usr/bin/env bash
# Runs each converter's pytest suite in that converter's own environment, with line coverage of the converter's
# code (tests excluded). Fails when a suite fails or a converter's coverage is below COVERAGE_MIN (default 50).
#
#   AOTI4onnx      onnx_aoti/tests     covers onnx_aoti.py, onnx_op_handler.py
#   pt2Topte       tests               covers main.py, runtime.py, helper/
#   pt2ToMlmodel   tests               covers main.py (CoreML tests need macOS)
#
# Environments come from ./setupEnvs.sh, which also installs pytest and pytest-cov.
# Usage: testConverters.sh [AOTI4onnx] [pt2Topte] [pt2ToMlmodel] [-- extra pytest args]   (no name: all three)
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
coverage_min="${COVERAGE_MIN:-50}"

targets=()
while [[ $# -gt 0 && "$1" != "--" ]]; do targets+=("$1"); shift; done
[[ "${1:-}" == "--" ]] && shift
[[ ${#targets[@]} -eq 0 ]] && targets=(AOTI4onnx pt2Topte pt2ToMlmodel)

# Coverage data and pytest's cache stay out of the converters' checkouts.
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

run_suite() {
    local name="$1" dir="$2" tests="$3"
    shift 3
    local venv=""
    for candidate in .venv venv; do
        [[ -x "$root/$name/$candidate/bin/python" ]] && { venv="$root/$name/$candidate"; break; }
    done
    [[ -n "$venv" ]] || { echo "no environment for $name; run $root/setupEnvs.sh $name" >&2; return 1; }

    local cov_args=()
    for module in "$@"; do cov_args+=(--cov="$module"); done
    echo "== $name" >&2
    (cd "$root/$dir" && env -u PYTHONPATH -u PYTHONHOME VIRTUAL_ENV="$venv" PATH="$venv/bin:$PATH" \
        COVERAGE_FILE="$work/coverage.$name" \
        "$venv/bin/python" -E -s -B -m pytest "$tests" -p no:cacheprovider -q \
        -W ignore::UserWarning -W ignore::DeprecationWarning -W ignore::FutureWarning \
        "${cov_args[@]}" --cov-report=term-missing --cov-fail-under="$coverage_min" ${extra[@]+"${extra[@]}"})
}

extra=("$@")
failed=()
for target in "${targets[@]}"; do
    case "$target" in
        AOTI4onnx) run_suite AOTI4onnx AOTI4onnx/onnx_aoti tests onnx_aoti onnx_op_handler || failed+=("$target") ;;
        pt2Topte) run_suite pt2Topte pt2Topte tests main runtime helper || failed+=("$target") ;;
        pt2ToMlmodel) run_suite pt2ToMlmodel pt2ToMlmodel tests main || failed+=("$target") ;;
        *) echo "unknown converter: $target" >&2; exit 2 ;;
    esac
done

if [[ ${#failed[@]} -gt 0 ]]; then
    echo "failed: ${failed[*]}" >&2
    exit 1
fi
echo "all converter suites passed with coverage >= ${coverage_min}%" >&2
