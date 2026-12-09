#!/usr/bin/env bash

set -euo pipefail

dirExist() {
  local binPath=$2

  # formats the path, gets you binary name to be installed
  case "$os" in
    linux|macos) binary="${binPath##*/}" ;;
    windows)     binary="${binPath##*\\}" ;;
  esac

  if [[ -d binPath ]]; then handlePlatform binary
  else
    mkdir $binPath
  fi
}

makeDirIfNot() {
  local dirPath=$1
  if [[ ! -d "$dirPath" ]]; then
      mkdir -p "$dirPath"
  fi
}