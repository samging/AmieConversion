"""ONNX -> ExportedProgram / AOTInductor package, with AOTI4onnx as the converter and the inputs the rules chose.

AOTI4onnx converts one ONNX graph to PyTorch (load_onnx_as_torch: its operator handlers, float16 promotion, names
torch.export can walk). What it is converted *with* is decided outside it, by modelrt's rules from the model's digest,
and arrives here as `inputs`:

    [{"name": "input_ids", "dtype": "int64", "shape": [1, 128], "fill": "ids", "high": 1000}, ...]

one per graph input, in the graph's order, each with the static shape it is pinned to and how its example is made.
Every input is pinned (open dims and all) and the graph's constants folded, so shape arithmetic becomes constants
torch.export can trace; then the model is exported with one example per input.

What was chosen is stored in the result as model_meta.json, read back by the runtimes and the digest:

    {"inputs": [{"name", "dtype", "shape"}], "outputs": [{"name", "dtype", "shape"}], "dtype": "float32",
     "input_shape": [...], "output_shape": [...]}     (the last two: the first input and output, for older readers)
"""
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import torch

from amieconv import tensors
from amieconv.digest import META_NAME

_TORCH = {
    "float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16, "float64": torch.float64,
    "int64": torch.int64, "int32": torch.int32, "bool": torch.bool,
}


def example(spec: dict) -> torch.Tensor:
    """The example of one input, made as `fill` says: values the model takes, deterministic."""
    shape = [int(d) for d in spec["shape"]]
    dtype = _TORCH[spec["dtype"]]
    count = 1
    for d in shape:
        count *= d
    fill = spec.get("fill", "pattern")
    if fill == "ones":
        return torch.ones(shape, dtype=dtype)
    if fill == "zeros":
        return torch.zeros(shape, dtype=dtype)
    if fill == "range":
        return torch.arange(shape[-1], dtype=torch.int64).expand(shape).to(dtype).contiguous() if shape else torch.zeros(shape, dtype=dtype)
    if fill == "ids":
        high = max(int(spec.get("high") or 2), 2)
        return ((torch.arange(count, dtype=torch.int64) * 31 + 5) % (high - 1) + 1).reshape(shape).to(dtype)
    # "pattern": a smooth float signal, small integers otherwise
    if dtype.is_floating_point:
        return (torch.sin(torch.arange(count, dtype=torch.float64) * 0.37) * 0.5).reshape(shape).to(dtype)
    return (torch.arange(count) % 2).reshape(shape).to(dtype)


def _pinned(onnx_path: str, inputs: list, workdir: Path) -> str:
    """The ONNX model with every input pinned to its chosen shape and constants folded, saved in [workdir]."""
    import onnx
    import onnxslim

    model = onnx.load(onnx_path)
    by_name = {s["name"]: s for s in inputs}
    graph_inputs = [i for i in model.graph.input if i.name not in {t.name for t in model.graph.initializer}]
    missing = [i.name for i in graph_inputs if i.name not in by_name]
    if missing:
        raise ValueError(f"no shape was chosen for the inputs {missing}")
    for value in graph_inputs:
        dims = value.type.tensor_type.shape.dim
        shape = by_name[value.name]["shape"]
        if len(dims) and len(dims) != len(shape):
            raise ValueError(f"{value.name} has rank {len(dims)}, the shape chosen for it {shape}")
        if not len(dims):
            for _ in shape:
                dims.add()
        for dim, size in zip(dims, shape):
            dim.ClearField("dim_param")
            dim.dim_value = int(size)
    for out in model.graph.output:
        for dim in out.type.tensor_type.shape.dim:
            dim.ClearField("dim_param")
            dim.ClearField("dim_value")
    model = onnxslim.slim(model)
    path = workdir / "pinned.onnx"
    onnx.save(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True, location="pinned.onnx.data")
    return str(path)


def _export(onnx_path: str, inputs: list, dtype: str, workdir: Path):
    import onnx_aoti  # AOTI4onnx, the converter

    torch_model, converted = onnx_aoti.load_onnx_as_torch(_pinned(onnx_path, inputs, workdir), _TORCH[dtype])
    examples = tuple(example(s) for s in inputs)
    with torch.no_grad():
        exported = torch.export.export(torch_model, examples)
        answer = tensors.outputs(torch_model(*examples))
    names = [o.name for o in converted.graph.output]
    meta = {
        "inputs": [{"name": s["name"], "dtype": s["dtype"], "shape": [int(d) for d in s["shape"]]} for s in inputs],
        "outputs": [{"name": names[i] if i < len(names) else f"output_{i}", "dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape)}
                    for i, t in enumerate(answer)],
        "dtype": dtype,
    }
    meta["input_shape"] = meta["inputs"][0]["shape"] if meta["inputs"] else []
    meta["output_shape"] = meta["outputs"][0]["shape"] if meta["outputs"] else []
    return exported, meta


def onnx_to_program(onnx: str, output: str, inputs: list, dtype: str = "float32") -> dict:
    """ONNX -> ExportedProgram (torch.export.save), the format pt2Topte and pt2ToMlmodel read."""
    started = time.time()
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        exported, meta = _export(onnx, inputs, dtype, Path(work))
        torch.export.save(exported, str(out), extra_files={META_NAME: json.dumps(meta)})
    return {"output": str(out), "meta": meta, "seconds": round(time.time() - started, 2)}


def onnx_to_aoti(onnx: str, output: str, inputs: list, dtype: str = "float32") -> dict:
    """ONNX -> AOTInductor package: compiled for libtorch, with model_meta.json inside."""
    started = time.time()
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        exported, meta = _export(onnx, inputs, dtype, Path(work))
        with torch.no_grad():
            torch._inductor.aoti_compile_and_package(exported, package_path=str(out))
    with zipfile.ZipFile(out, "a") as zf:
        zf.writestr(META_NAME, json.dumps(meta))
    return {"output": str(out), "meta": meta, "seconds": round(time.time() - started, 2)}


def remove(path: str) -> None:
    """Removes what a failed step left (a file or a folder)."""
    p = Path(path)
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)
    elif p.exists():
        p.unlink()
