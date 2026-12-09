#!/usr/bin/env bash
set -euo pipefail

BASE=$(cd $(dirname "${BASH_SOURCE[0]}") && pwd)
source "$BASE/config.sh"

downloadLibTorch() {
  wget https://download.pytorch.org/libtorch/nightly/cpu/libtorch-cxx11-abi-shared-with-deps-latest.zip -O libtorch.zip
  unzip libtorch.zip -d "$BINARY_PATH"
  rm libtorch.zip
}

handleHardLinkedInstall() {
  local binary="${1:-}"
  case $binary in
    libtorch) downloadLibTorch ;;
    *) consoleLog -S "ERROR" "Does not support $binary hardLinked binary"
  esac
}


handlePlatformInstall() {
  local missing_binaries=("$@")

    case "$os" in
          linux) handleMissingBinaryLinux "${missing_binaries[@]}" ;;
          macos)  handleMissingBinaryMacOs "${missing_binaries[@]}" ;;
          windows)  handleMissingBinaryWindows "${missing_binaries[@]}" ;;
        esac

}

handleMissingBinaryLinux() {
  local missing_binaries=("$@")

  for bin in "${missing_binaries[@]}"; do
    case bin in
      libtorch ) downloadLibTorch ; consoleLog -S "INFO" "Resolving missing $bin" ;;
      *) consoleLog -S "ERROR" "Couldn't resolve download for $bin"
    esac
  done
}

handleMissingBinaryMacOs() {
  local missing_binaries=("$@")

  for entry in "${missing_binaries[@]}"; do
    IFS=' - ' read -r bin version <<< "$entry"
    echo "$bin | ${version:-} [VERSION]"
  done

  echo "??? $missing_binaries"
    case "$bin" in
      libtorch ) downloadLibTorch ; consoleLog -S "INFO" "Resolving missing $bin" ;;
      *) if [[ ! -n $version ]]; then
          consoleLog -S "INFO" "Installing $bin from Brew WITHOUT -V"
          brew install --cask $bin
        else
           consoleLog -S "INFO" "Installing $bin from Brew WITH -V"
            arch -arm64 brew install "$bin@$version"
        fi  ;;
    esac
}

handleMissingBinaryWindows() {
  local missing_binaries=("$@")

  for bin in "${missing_binaries[@]}"; do
    case bin in
      libtorch ) downloadLibTorch ; consoleLog -S "INFO" "Resolving missing $bin" ;;
      *) consoleLog -S "ERROR" "Couldn't resolve download for $bin"
    esac
  done
}


#tryInstalls aren't located in the
tryInstall() {
  (cd "BASE_PATH/rust" && cargo build --release)
  local rustBuildStatus=$?

  if [[ $rustBuildStatus -ne 0 ]]; then
    consoleLog -S "ERROR" "Couldn't install with cargo build --release"
  fi

  consoleLog -S "Rust build okay"
}

###This is kinda like the run() step
run() {
  codebase_resources="BASE_PATH/kotlin/src/main/resources/native/$platform"
  mkdir -p "$resources"
  cp "$here/rust/target/release/$lib" "$resources/$lib"

  cd "$here/kotlin"

  kotlinc src/main/kotlin/*.kt -include-runtime -d aoti-demo.jar
  jar uf aoti-demo.jar -C src/main/resources native

  echo "built $here/kotlin/aoti-demo.jar with native/$platform/$lib"
}