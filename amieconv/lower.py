"""An ExportedProgram lowered to a runtime's format, with pt2Topte (ExecuTorch) and pt2ToMlmodel (CoreML).

Each converter is imported from its own directory as the module `main` (the worker of its environment puts that
directory on sys.path) and called as a library. The program's model_meta.json (its inputs' names and shapes) is
written beside a .pte as `<name>.meta.json`, since a .pte has no names of its own. While a .pte is made its weights are
on disk, not in memory ([paged]).
"""
import importlib
import json
import shutil
import time
import zipfile
from pathlib import Path

from amieconv.digest import META_NAME
from amieconv.paged import paged


def _converter():
    return importlib.import_module("main")


def meta_of(program: str) -> dict | None:
    with zipfile.ZipFile(program) as zf:
        name = next((n for n in zf.namelist() if n == META_NAME or n.endswith("/" + META_NAME)), None)
        return json.loads(zf.read(name)) if name else None


def program_to_pte(program: str, output: str, backend: str = "xnnpack", external_weights: bool = True) -> dict:
    started = time.time()
    out = Path(output)
    pages = out.parent / f".pages-{out.stem}"
    try:
        with paged(pages):
            result = _converter().convert(Path(program), out, backend=backend, external_weights=external_weights)
    finally:
        shutil.rmtree(pages, ignore_errors=True)
    meta = meta_of(program)
    if meta is not None:
        out.with_suffix(".meta.json").write_text(json.dumps(meta))
    result["meta"] = meta
    result["seconds"] = round(time.time() - started, 2)
    return result


def program_to_mlpackage(program: str, output: str) -> dict:
    started = time.time()
    _converter().convert_exported(program, output)
    return {"output": output, "meta": meta_of(program), "seconds": round(time.time() - started, 2)}
