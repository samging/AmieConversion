#!/usr/bin/env bash
set -euo pipefail

LOG_FILE="/tmp/samuel/logzz/logzz.txt"

if [[ -t 2 && -z "${NO_COLOR:-}" ]]; then
    C_RESET=$'\033[0m'
    C_BLUE=$'\033[1;34m'
    C_GREEN=$'\033[0;32m'
    C_YELLOW=$'\033[0;33m'
    C_RED=$'\033[0;31m'
else
    C_RESET='' C_BLUE='' C_GREEN='' C_YELLOW='' C_RED=''
fi

writeLog() {
    local level="$1"
    shift
    local ts project color=""
    ts="$(date '+%Y-%m-%d %H:%M:%S')"
    project="${PROJECT:-${PWD##*/}}"

    case "$level" in
        OK)    color="$C_GREEN" ;;
        INFO)  color="$C_BLUE" ;;
        WARN)  color="$C_YELLOW" ;;
        ERROR) color="$C_RED" ;;
    esac

    # Colored output in terminal (stderr)
    if [[ "$level" == "ERROR" ]]; then
        printf '%s%-7s%s [%s] %s (dir: %s)\n' "$color" "[$level]" "$C_RESET" "$project" "$*" "$PWD" >&2
        printf '%s %-7s [%s] %s (dir: %s)\n' "$ts" "[$level]" "$project" "$*" "$PWD" >> "$LOG_FILE"
    else
        printf '%s%-7s%s [%s] %s\n' "$color" "[$level]" "$C_RESET" "$project" "$*" >&2
        printf '%s %-7s [%s] %s\n' "$ts" "[$level]" "$project" "$*" >> "$LOG_FILE"
    fi
}

consoleLog() {
    if [[ "${1:-}" == "-S" ]]; then
        local val="${2:-}"
        local label="${3:-Target}"
        if [[ -n "$val" ]]; then
            writeLog "OK" "$label: $val"
            return 0
        else
            writeLog "ERROR" "$label not found"
            return 1
        fi
    fi

    local cmd="$*"
    local output rc=0
    output=$("$@" 2>&1) || rc=$?

    if (( rc == 0 )); then
        [[ -n "$output" ]] && printf '%s\n' "$output" >> "$LOG_FILE"
        writeLog "OK" "$cmd"
    else
        if [[ -n "$output" ]]; then
            printf '%s\n' "$output" >&2
            printf '%s\n' "$output" >> "$LOG_FILE"
        fi
        writeLog "ERROR" "$cmd (exit code: $rc)"
        return "$rc"
    fi
}

