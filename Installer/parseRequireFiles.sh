#!/usr/bin/env bash

set -euo pipefail

#read requriement file and install with installer by default with <whatever> when asked to.

# should get directory for that repo like parseReqruire <repo>
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$BASE/setupModules.sh"
source "$BASE/config.sh"

parseSetupScript(){
  input=$1
  IFS=$'\n' read -r -d '' -a dependencies < "$PWD/$input" || true
  regex='^(\([a-zA-Z_-]+\)|installer|hardLinked|script)?[[:space:]]*<?([a-zA-Z0-9._-]+)>?(===?)?([0-9a-zA-Z._-]+)?$'

  for dep in "${dependencies[@]}"; do
    if [[ "$dep" =~ $regex ]]; then
        specifier="${BASH_REMATCH[1]}"
        specifier="${specifier#(}"
        specifier="${specifier%)}"

        package="${BASH_REMATCH[2]}"
        package="${package#<}"
        package="${package%>}"

        #operator="${BASH_REMATCH[3]}"

        version="${BASH_REMATCH[4]}"
        echo "$package <<<< "
        case $specifier in
            installer)
              echo "Installing with installer: "; handlePlatformInstall "$package - $version" ;;
            hardLinked) echo "Installing with hardLinked: " ;   handleHardLinkedInstall $package;;
            script) echo "Installing with script: " ;  bash "$SHELL_PATH/$package" ;;
          *) echo "NOT FOUND!!" ;;
        esac

        ##can pipe it and install using the tryInstallDependencies :D
        echo "$specifier $package $version"
      fi
  done
}

parseSetupScript $1

