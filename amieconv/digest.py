"""What a model file is, read without running it and, for ONNX, without loading its weights.

Every digest is a dict of the same shape, whatever the format:

    format          "onnx", "program" (ExportedProgram .pt2), "aoti" (AOTInductor .pt2), "torchscript"
    format_version  ONNX: its IR version; a .pt2: the archive's version; TorchScript: None
    opsets          {"ai.onnx": 18, ...} for ONNX, {} otherwise
    producer        who wrote it ("pytorch 2.9.1", ...)
    inputs/outputs  [{"name", "dtype", "shape"}], a dim an int or the name of an open (dynamic) dim, a shape None
                    when the file doesn't say
    ops             {"MatMul": 37, ...} (ONNX operators, or aten operators of a program)
    external_data   whether the weights are in files beside it
    index_bounds    {input: n} for an integer input that indexes a table of n rows (token ids into an embedding)
    data_dependent  operators whose output shape depends on values, which torch.export can't trace
    weight_types    ONNX: {"float16": 120, ...}, the element types of its initializers
    converter       ONNX: {"onnx_opset": 23, "onnx": "1.18"}, the newest operator set this environment's onnx knows
    meta            what AmieConversion stored in it (model_meta.json), else None
"""
import json
import zipfile
from collections import Counter
from pathlib import Path

META_NAME = "model_meta.json"

# Operators whose output shape depends on the values (AOTI4onnx refuses them); kept here so digesting starts no torch
DATA_DEPENDENT_OPS = ("NonZero", "NonMaxSuppression", "Unique", "Loop", "If", "Scan", "SequenceMap")


def _external_files(graph) -> list[str]:
    """The files the weights kept outside the model are in, relative to it"""
    files = set()
    for init in graph.initializer:
        if init.data_location == 1:  # TensorProto.EXTERNAL; onnx is imported only where it is used
            files.update(e.value for e in init.external_data if e.key == "location")
    return sorted(files)


def onnx(path: str) -> dict:
    import onnx as _onnx
    from onnx import TensorProto

    model = _onnx.load(path, load_external_data=False)
    graph = model.graph
    initializers = {i.name: i for i in graph.initializer}

    def value(v) -> dict:
        t = v.type.tensor_type
        shape = None
        if t.HasField("shape"):
            shape = [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?") for d in t.shape.dim]
        return {"name": v.name, "dtype": _onnx_dtype(t.elem_type), "shape": shape}

    inputs = [value(i) for i in graph.input if i.name not in initializers]
    ops = Counter(n.op_type for n in graph.node)

    # An integer input that (through Casts) is the indices of a Gather on an initializer: ids into a table of rows
    casts = {n.output[0]: n.input[0] for n in graph.node if n.op_type in ("Cast", "Identity")}
    bounds = {}
    names = {i["name"] for i in inputs}
    for node in graph.node:
        if node.op_type == "Gather" and len(node.input) >= 2 and node.input[0] in initializers:
            source = node.input[1]
            while source in casts:
                source = casts[source]
            if source in names and initializers[node.input[0]].dims:
                rows = int(initializers[node.input[0]].dims[0])
                bounds[source] = min(bounds.get(source, rows), rows)

    return {
        "format": "onnx",
        "format_version": model.ir_version,
        "opsets": {(o.domain or "ai.onnx"): o.version for o in model.opset_import},
        "producer": f"{model.producer_name} {model.producer_version}".strip(),
        "inputs": inputs,
        "outputs": [value(o) for o in graph.output],
        "ops": dict(sorted(ops.items())),
        "external_data": any(i.data_location == TensorProto.EXTERNAL for i in graph.initializer),
        "external_files": _external_files(graph),
        "index_bounds": bounds,
        "data_dependent": sorted(op for op in ops if op in DATA_DEPENDENT_OPS),
        "weight_types": dict(Counter(_onnx_dtype(i.data_type) for i in graph.initializer)),
        "converter": {"onnx_opset": _onnx.defs.onnx_opset_version(), "onnx": _onnx.__version__},
        "meta": None,
    }


def _onnx_dtype(code: int) -> str:
    from onnx import TensorProto

    return {
        TensorProto.FLOAT: "float32", TensorProto.DOUBLE: "float64", TensorProto.FLOAT16: "float16",
        TensorProto.BFLOAT16: "bfloat16", TensorProto.INT64: "int64", TensorProto.INT32: "int32",
        TensorProto.INT16: "int16", TensorProto.INT8: "int8", TensorProto.UINT8: "uint8", TensorProto.BOOL: "bool",
        TensorProto.STRING: "string",
    }.get(code, TensorProto.DataType.Name(code).lower() if code else "unknown")


def _archive(path: str) -> tuple[dict | None, str | None, bool]:
    """A .pt2's model_meta.json, archive version and whether it is an AOTInductor package."""
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        meta = next((n for n in names if n == META_NAME or n.endswith("/" + META_NAME)), None)
        version = next((n for n in names if n.endswith("/archive_version") or n.endswith("/version")), None)
        return (
            json.loads(zf.read(meta)) if meta else None,
            zf.read(version).decode().strip() if version else None,
            any(n.endswith(".wrapper.so") or "/aotinductor/" in n for n in names),
        )


def program(path: str) -> dict:
    """An ExportedProgram (torch.export.save), or an AOTInductor package: told apart by what the archive holds."""
    meta, version, aoti = _archive(path)
    if aoti:
        return {
            "format": "aoti", "format_version": version, "opsets": {}, "producer": "AOTInductor",
            "inputs": (meta or {}).get("inputs") or _legacy(meta, "input"), "outputs": (meta or {}).get("outputs") or _legacy(meta, "output"),
            "ops": {}, "external_data": False, "index_bounds": {}, "data_dependent": [], "meta": meta,
        }
    import torch

    exported = torch.export.load(path)
    user_inputs = list(exported.graph_signature.user_inputs)
    user_outputs = list(exported.graph_signature.user_outputs)
    nodes = {n.name: n for n in exported.graph.nodes}

    def spec(name: str) -> dict:
        fake = nodes[name].meta.get("val") if name in nodes else None
        if fake is None or not hasattr(fake, "shape"):
            return {"name": name, "dtype": "unknown", "shape": None}
        shape = [int(d) if str(d).lstrip("-").isdigit() else str(d) for d in fake.shape]
        return {"name": name, "dtype": str(fake.dtype).removeprefix("torch."), "shape": shape}

    ops = Counter(str(n.target).split(".")[1] if str(n.target).startswith("aten.") else str(n.target)
                  for n in exported.graph.nodes if n.op == "call_function")
    names = (meta or {}).get("inputs")
    inputs = [spec(n) for n in user_inputs]
    if names and len(names) == len(inputs):
        for given, i in zip(names, inputs):
            i["name"] = given["name"]
    out_names = (meta or {}).get("outputs")
    outputs = [spec(n) for n in user_outputs]
    if out_names and len(out_names) == len(outputs):
        for given, o in zip(out_names, outputs):
            o["name"] = given["name"]
    return {
        "format": "program", "format_version": version, "opsets": {}, "producer": f"torch {torch.__version__}",
        "inputs": inputs, "outputs": outputs, "ops": dict(sorted(ops.items())), "external_data": False,
        "index_bounds": {}, "data_dependent": [], "meta": meta,
    }


def _legacy(meta: dict | None, which: str) -> list | None:
    """AOTI4onnx's own model_meta.json: {"input_shape", "output_shape", "dtype"}, one input and one output."""
    if not meta or f"{which}_shape" not in meta:
        return None
    return [{"name": which, "dtype": meta.get("dtype", "float32"), "shape": meta[f"{which}_shape"]}]


def torchscript(path: str) -> dict:
    import torch

    module = torch.jit.load(path, map_location="cpu")
    graph = module.forward.graph if hasattr(module, "forward") else module.graph
    inputs = []
    for value in list(graph.inputs())[1:]:  # the first is self
        t = value.type()
        shape = None
        dtype = "unknown"
        if isinstance(t, torch.TensorType):
            sizes = t.sizes()
            shape = list(sizes) if sizes is not None else None
            dtype = str(t.dtype()).removeprefix("torch.") if t.dtype() is not None else "unknown"
        inputs.append({"name": value.debugName().split(".")[0], "dtype": dtype, "shape": shape})
    ops = Counter(n.kind().split("::")[-1] for n in graph.nodes() if n.kind().startswith("aten::"))
    return {
        "format": "torchscript", "format_version": None, "opsets": {}, "producer": f"torch {torch.__version__}",
        "inputs": inputs, "outputs": [{"name": f"output_{i}", "dtype": "unknown", "shape": None} for i, _ in enumerate(graph.outputs())],
        "ops": dict(sorted(ops.items())), "external_data": False, "index_bounds": {}, "data_dependent": [], "meta": None,
    }


def any_file(path: str) -> dict:
    """The digest of [path] by what it is."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".onnx":
        return onnx(path)
    if suffix == ".pt2":
        return program(path)
    if suffix in (".pt", ".pth", ".torchscript"):
        return torchscript(path)
    raise ValueError(f"{p.name}: no digest for {suffix or 'a file without an extension'} here")
