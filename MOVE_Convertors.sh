#!/usr/bin/env bash

set -euo pipefail

CURRENT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# $1: the converter, $2: the folder it is in now, $3: its environment's name there
writePathAndEnv() {
  python3 "$CURRENT/updateGlobalPaths.py" --parentKey "$1" --childKey path --parameter "$2"
  python3 "$CURRENT/updateGlobalPaths.py" --parentKey "$1" --childKey virtual_env --parameter "$2/$3"
}

NCONV_A="AOTI4onnx"
NCONV_B="pt2Topte"
NCONV_C="pt2ToMlmodel"
INSTALL_PATH="${XDG_CONFIG_HOME:-$HOME}/.local/share/modelrt/addOn"
SCRIPTS_PATH="${XDG_CONFIG_HOME:-$HOME}/.local/share/modelrt/scripts"

updateConfigFile() {
  echo "Moving NCOVN_A"
  echo "Reaching script from: $CURRENT/$NCONV_A"
  mkdir -p $INSTALL_PATH/$NCONV_A && mv $CURRENT/$NCONV_A/ $INSTALL_PATH/$NCONV_A
  writePathAndEnv $NCONV_A $INSTALL_PATH/$NCONV_A/$NCONV_A .venv

  echo "Moving NCOVN_B"
  mkdir -p $INSTALL_PATH/$NCONV_B && mv $CURRENT/$NCONV_B/ $INSTALL_PATH/$NCONV_B
  writePathAndEnv $NCONV_B $INSTALL_PATH/$NCONV_B/$NCONV_B .venv

  echo "Moving NCOVN_C"
  mkdir -p $INSTALL_PATH/$NCONV_C && mv $CURRENT/$NCONV_C/ $INSTALL_PATH/$NCONV_C
  writePathAndEnv $NCONV_C $INSTALL_PATH/$NCONV_C/$NCONV_C venv

  # Language models from their Hugging Face weights (optimum-executorch), a converter with its own venv
  if [ -d "$CURRENT/llm2pte" ]; then
    echo "Moving llm2pte"
    mkdir -p $INSTALL_PATH/llm2pte && mv $CURRENT/llm2pte/ $INSTALL_PATH/llm2pte
    writePathAndEnv llm2pte $INSTALL_PATH/llm2pte/llm2pte .venv
  fi

  # The same for a Mac's GPU, on MLX
  if [ -d "$CURRENT/llm2mlx" ]; then
    echo "Moving llm2mlx"
    mkdir -p $INSTALL_PATH/llm2mlx && mv $CURRENT/llm2mlx/ $INSTALL_PATH/llm2mlx
    writePathAndEnv llm2mlx $INSTALL_PATH/llm2mlx/llm2mlx .venv
  fi

  # AmieConversion's own Python, which the JVM calls the converters through
  echo "Moving amieconv"
  mkdir -p $INSTALL_PATH && cp -R $CURRENT/amieconv $INSTALL_PATH/
}



moveMoreFiles() {
        # Helper for `moveFunction`. Copied, not moved: a converter's script installs the requirements.txt beside it
        # $1: directory to create for extra files
        # $2: primary script source path
        # $3: primary script destination path
        # $4+: additional files/directories to copy into $1
        local makeDirectory="$1" unModifPath="$2" toModifPath="$3"
        shift 3

        mkdir -p "$makeDirectory"
        cp "$unModifPath" "$toModifPath"

        local param
        for param in "$@"; do
                cp -R "$param" "$makeDirectory/"
        done
}

moveFunction() {
  #python3 "$CURRENT/updateGlobalPaths.py" --parameter "$1" --childKey install_script --parentKey AOTI4onnx

  local name script
  for name in "$NCONV_A:downloadNCONV_A.sh" "$NCONV_B:downloadNCONV_B.sh" "$NCONV_C:downloadNCONV_C.sh"; do
    script="${name#*:}"
    name="${name%%:*}"
    moveMoreFiles "$SCRIPTS_PATH/$name" "$CURRENT/$name/$script" "$SCRIPTS_PATH/$script" "$CURRENT/$name/requirements.txt"
  done
}

moveFunction

useInstaller() {
  bash "$CURRENT/../Installer/parseRequireFiles2.sh" "$1"
}

useInstaller "$CURRENT/$NCONV_A/installer.txt"
useInstaller "$CURRENT/$NCONV_B/installer.txt"
useInstaller "$CURRENT/$NCONV_C/installer.txt"
