#!/usr/bin/env bash

set -euo pipefail

CURRENT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

writePathAndEnv() {
  python3 "$CURRENT/updateGlobalPaths.py" --parameter "$1" --childKey path --parentKey AOTI4onnx
  python3 "$CURRENT/updateGlobalPaths.py" --parameter  "$2" --childKey virtual_env --parentKey AOTI4onnx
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
  writePathAndEnv $CURRENT/$NCONV_A $INSTALL_PATH/$NCONV_A

  echo "Moving NCOVN_B"
  mkdir -p $INSTALL_PATH/$NCONV_B && mv $CURRENT/$NCONV_B/ $INSTALL_PATH/$NCONV_B
  writePathAndEnv $CURRENT/$NCONV_B $INSTALL_PATH/$NCONV_B

  echo "Moving NCOVN_C"
  mkdir -p $INSTALL_PATH/$NCONV_C && mv $CURRENT/$NCONV_C/ $INSTALL_PATH/$NCONV_C
  writePathAndEnv $CURRENT/$NCONV_C $INSTALL_PATH/$NCONV_C

  # Language models from their Hugging Face weights (optimum-executorch), a converter with its own venv
  if [ -d "$CURRENT/llm2pte" ]; then
    echo "Moving llm2pte"
    mkdir -p $INSTALL_PATH/llm2pte && mv $CURRENT/llm2pte/ $INSTALL_PATH/llm2pte
    writePathAndEnv $CURRENT/llm2pte $INSTALL_PATH/llm2pte
  fi

  # AmieConversion's own Python, which the JVM calls the converters through
  echo "Moving amieconv"
  mkdir -p $INSTALL_PATH && cp -R $CURRENT/amieconv $INSTALL_PATH/
}



moveMoreFiles() {
        # Helper for `moveFunction`
        # $1: directory to create for extra files
        # $2: primary script source path
        # $3: primary script destination path
        # $4+: additional files/directories to move into $1
        local allParams=("$@")

        local makeDirectory="${allParams[0]:-}"
        local unModifPath="${allParams[1]:-}"
        local toModifPath="${allParams[2]:-}"
        local otherPaths=("${allParams[@]:3}")

        mkdir -p "$makeDirectory"
        mv "$unModifPath" "$toModifPath"

        for param in "${otherPaths[@]}"; do
                mv "$param" "$makeDirectory/"
        done
}

moveFunction() {
  #python3 "$CURRENT/updateGlobalPaths.py" --parameter "$1" --childKey install_script --parentKey AOTI4onnx

  mkdir -p $SCRIPTS_PATH/$NCONV_A && mv "$CURRENT/$NCONV_A/downloadNCONV_A.sh" "$SCRIPTS_PATH/downloadNCONV_A.sh"
  
  #script B
  moveMoreFiles $SCRIPTS_PATH/$NCONV_B \
	  $CURRENT/$NCONV_B/downloadNCONV_B.sh \
	  $SCRIPTS_PATH/downloadNCONV_B.sh \
	  $CURRENT/requirements.txt


  
  mkdir -p $SCRIPTS_PATH/$NCONV_C && mv "$CURRENT/$NCONV_C/downloadNCONV_C.sh" "$SCRIPTS_PATH/downloadNCONV_C.sh"

}

moveFunction

useInstaller() {
  /Users/samuel/GitHubRepository/AmieCli/amie/Installer/parseRequireFiles2.sh $1
}

useInstaller $CURRENT/$NCONV_A/installer.txt
useInstaller $CURRENT/$NCONV_B/installer.txt
useInstaller $CURRENT/$NCONV_C/installer.txt
