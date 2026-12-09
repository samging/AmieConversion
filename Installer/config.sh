#!/usr/bin/env bash
set -euo pipefail

BASE_PATH="$(cd $(dirname $"{BASH_SOURCE[0]}") && pwd)"
BINARY_PATH="${XDG_DATA_HOME:-$HOME/.local/share}"

source "$BASE_PATH/fsMoves.sh"
source "$BASE_PATH/platform.sh"

$(getPlatformAndArchitecture)

setupSHELL_PATH() {
  local dirPath="${XDG_DATA_HOME:-$HOME/.local/share}/amie/scripts"
  makeDirIfNot "$dirPath"
  echo "$dirPath"
}

SHELL_PATH=$(setupSHELL_PATH)
#source "$BASE_PATH/setupModules.sh"