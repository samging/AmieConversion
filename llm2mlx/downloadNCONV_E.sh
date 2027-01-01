#!/usr/bin/env bash
# Installs llm2mlx: its Python environment (.venv, uv, Python 3.12) with the packages of requirements.txt, and pytest for
# its tests. installer.txt names this script; it runs from any folder, and again over an environment already made.
# On a Mac with Apple silicon only: MLX runs nowhere else. Nothing has to be set in the shell's environment after it.
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
env="$here/.venv"
# Not uname -m: a shell under Rosetta says x86_64 on an M5
if [[ "$(uname -s)" != Darwin || "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" != 1 ]]; then
    echo "note: MLX runs on a Mac with Apple silicon; nothing to install on $(uname -s) $(uname -m)"
    exit 0
fi
[[ "$(sw_vers -productVersion | cut -d. -f1)" -ge 14 ]] || { echo "llm2mlx: MLX needs macOS 14 or later, this is $(sw_vers -productVersion)" >&2; exit 1; }
command -v uv >/dev/null || { echo "llm2mlx: uv is required: https://docs.astral.sh/uv/" >&2; exit 1; }

# The architecture is named, for uv takes the shell's
uv venv --allow-existing --python "cpython-${MODELRT_PYTHON_VERSION:-3.12}-macos-aarch64" "$env"
uv pip install --python "$env/bin/python" -r "$here/requirements.txt" pytest pytest-cov
PATH="$env/bin:$PATH" "$env/bin/python" -E -s - <<'PY'
import sys
from importlib.metadata import version
from pathlib import Path
import mlx
from executorch.backends.mlx import MLXPartitioner
library = Path(next(iter(mlx.__path__))) / "lib"
missing = [n for n in ("libmlx.dylib", "mlx.metallib") if not (library / n).is_file()]
if missing:
    sys.exit(f"llm2mlx: {library} has no {' and no '.join(missing)}")
print("executorch", version("executorch"), "mlx", version("mlx-metal"))
PY
