#!/usr/bin/env bash
# Installs llm2pte: its Python environment (.venv, uv, Python 3.12) with the packages of requirements.txt, and pytest for
# its tests. installer.txt names this script; it runs from any folder, and again over an environment already made.
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
env="$here/.venv"
command -v uv >/dev/null || { echo "llm2pte: uv is required: https://docs.astral.sh/uv/" >&2; exit 1; }

uv venv --allow-existing --python "${MODELRT_PYTHON_VERSION:-3.12}" "$env"
uv pip install --python "$env/bin/python" -r "$here/requirements.txt" pytest pytest-cov
"$env/bin/python" -E -s -c "import torch, transformers, optimum.executorch; print(\"torch\", torch.__version__)"
