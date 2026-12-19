"""A source model run in PyTorch, as the reference a conversion of it is checked against."""
from pathlib import Path

import torch

from amieconv import tensors

_loaded: dict = {}


def _module(path: str, kind: str):
    key = (path, Path(path).stat().st_mtime_ns, kind)
    if key not in _loaded:
        _loaded.clear()
        if kind == "program":
            _loaded[key] = torch.export.load(path).module()
        else:
            _loaded[key] = torch.jit.load(path, map_location="cpu").eval()
    return _loaded[key]


def run(path: str, kind: str, inputs: list, out_dir: str) -> list:
    """[path] ("program": an ExportedProgram, "torchscript") on [inputs]; its outputs written to [out_dir]."""
    module = _module(path, kind)
    with torch.no_grad():
        answer = tensors.outputs(module(*[tensors.read(s) for s in inputs]))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return [tensors.write(t, str(out / f"output_{i}.bin")) for i, t in enumerate(answer)]


def forget() -> None:
    _loaded.clear()
