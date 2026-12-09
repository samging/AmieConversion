#!/usr/bin/env bash
set -euo pipefail



getPlatformAndArchitecture() {
  case "$(uname -s)" in
      Darwin) os=macos; lib=libaoti_ffi.dylib ;;
      Linux)  os=linux; lib=libaoti_ffi.so ;;
      MINGW64*) os=windows; lib=libaoti_ffi.dll ;;
      *) consoleLog -S "ERROR" "Unsupported OS (check issues on github)"; exit 1 ;;
  esac

  case "$(uname -m)" in
      arm64|aarch64) arch=aarch64 ;;
      x86_64|amd64)  arch=x86_64 ;;
      *) consoleLog -S "ERROR" "Unsupported architecture ${uname -m}"; exit 1 ;;
  esac
}


checkForBinary() {
  local binaries=("$@")
  for bin in $"{binaries[@]}"; do

    if command -v bin >dev/null 2>&1; then
      continue
    else
      consoleLog -S "INFO" "No virtual environment Installs"

      case os in
        macos) dirExist /opt/homebrew/opt/$bin ;;
        linux) dirExist /usr/local/$bin ;;
        windows) dirExist C:\$bin ;;
        *) consoleLog -S "ERROR" "Can't infer platform UNEXPECTED"
      esac

      consoleLog -S "INFO" "Missing expected binary ${bin} (resolve automatically)"
    fi

  done
}




