#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd $(dirname $"{BASH_SOURCE[0]}") && pwd)"
source "$SCRIPT_DIR/log.sh"
#source "$SCRIPT_DIR/parseRequireFiles.sh"
source "$SCRIPT_DIR/config.sh"
source "$SCRIPT_DIR/platform.sh"
source "$SCRIPT_DIR/tryInstallDependencies.sh"

getPlatformAndArchitecture