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


def cache_of(graph) -> tuple[list, list]:
    """The keys and values a decoder takes from the step before and gives to the next (past_key_values.0.key, present.0.key),
    as graph inputs and outputs; none unless every one of them can be empty, as at a text's first step.

    A converted model has every size fixed, so there is no cache that grows: a decoder is converted without one and reads
    its whole text again for each token (amieconv.export drops these)."""
    stored = {i.name for i in graph.initializer}
    given = [i for i in graph.input if i.name not in stored]
    names = {i.name for i in given}
    past = [i for i in given if i.name.startswith(("past_key_values", "past."))]
    if "input_ids" not in names or "use_cache_branch" in names or any(len(empty_of(i, 1)) != 4 or 0 not in empty_of(i, 1) for i in past):
        return [], []
    return past, [o for o in graph.output if o.name.startswith("present")] if past else []


def empty_of(value, batch: int) -> list[int]:
    """The shape of a cache input that holds nothing yet: the batch first, every other size it leaves open 0"""
    return [d.dim_value if d.HasField("dim_value") else batch if i == 0 else 0 for i, d in enumerate(value.type.tensor_type.shape.dim)]


def _unhandled(graph) -> dict:
    """The operators outside ONNX's own domain that AOTI4onnx has no converter for, by their domain"""
    foreign = {(n.domain, n.op_type) for n in graph.node if n.domain not in ("", "ai.onnx")}
    if not foreign:
        return {}
    from onnx_op_handler import handles  # AOTI4onnx: imports PyTorch, so only a model that has such operators waits for it

    left = {}
    for domain, op in sorted(foreign):
        if not handles(domain, op):
            left.setdefault(domain, []).append(op)
    return left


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

    past, present = cache_of(graph)
    kept = {v.name for v in (*past, *present)}
    inputs = [value(i) for i in graph.input if i.name not in initializers and i.name not in kept]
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
        "outputs": [value(o) for o in graph.output if o.name not in kept],
        "cache": [i.name for i in past],
        "ops": dict(sorted(ops.items())),
        "unhandled": _unhandled(graph),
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


def _executorch_only(path: str) -> bool:
    """Whether the graph of an ExportedProgram calls ExecuTorch's LLM kernels (custom_sdpa, update_cache), which PyTorch alone can't load"""
    with zipfile.ZipFile(path) as archive:
        graphs = [n for n in archive.namelist() if n.endswith(".json") and "/models/" in f"/{n}"]
        return any(b"llama.custom_sdpa" in (text := archive.read(n)) or b"llama.update_cache" in text or b"llama::" in text for n in graphs)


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

    if _executorch_only(path):
        raise ValueError(f"{Path(path).name} is a language model's program with ExecuTorch's own operators, made for its .pte alone; "
                         "convert the GGUF or the weights it was made of instead")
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
    """A TorchScript file keeps no shapes and mostly no types: they are read from what its inputs go into ([_reached])."""
    import torch

    try:
        module = torch.jit.load(path, map_location="cpu").eval()
    except RuntimeError as e:
        raise ValueError(f"{Path(path).name} is no TorchScript: weights or a pickled object (torch.save) have no graph to convert; "
                         f"save the model with torch.jit.save, or torch.export.save for a .pt2 ({str(e).splitlines()[0]})") from None
    takes = [a for a in module.forward.schema.arguments[1:] if not a.has_default_value()]
    graph = module.forward.inlined_graph
    values = list(graph.inputs())[1:]  # the first is self
    inputs, bounds = [], {}
    for argument, value in zip(takes, values):
        shape, dtype, rows = None, "unknown", None
        t = value.type()
        if isinstance(t, torch.TensorType):
            shape = list(t.sizes()) if t.sizes() is not None else None
            dtype = str(t.dtype()).removeprefix("torch.") if t.dtype() is not None else "unknown"
            reached = _reached(module, graph, value)
            if reached:
                shape = shape or reached[1]
                dtype = reached[0] if dtype == "unknown" else dtype
                rows = reached[2]
        else:
            dtype = str(t)
        name = argument.name
        if dtype == "unknown":
            dtype = "int64" if any(w in name.lower() for w in ("mask", "ids", "position")) else "float32"
        inputs.append({"name": name, "dtype": dtype, "shape": shape})
        if rows:
            bounds[name] = rows
    # A mask, or the types of the tokens, is as long as the tokens
    tokens = next((i["shape"] for i in inputs if i["name"] in bounds), None)
    for i in inputs:
        if i["shape"] is None and i["dtype"] == "int64" and tokens:
            i["shape"] = list(tokens)
    ops = Counter(n.kind().split("::")[-1] for n in _nodes(graph) if n.kind().startswith("aten::"))
    return {
        "format": "torchscript", "format_version": None, "opsets": {}, "producer": f"torch {torch.__version__}",
        "inputs": inputs, "outputs": [{"name": f"output_{i}", "dtype": "unknown", "shape": None} for i, _ in enumerate(graph.outputs())],
        "ops": dict(sorted(ops.items())), "external_data": False, "index_bounds": bounds, "data_dependent": [], "meta": None,
    }


def _nodes(graph):
    """Every node of a TorchScript graph, those inside its loops and branches too"""
    for node in graph.nodes():
        yield node
        for block in node.blocks():
            yield from _nodes(block)


#: What hands its first input on with the same meaning
_SAME = {"to", "contiguous", "clone", "detach", "type_as", "float", "long"}
#: Numbers added or taken from the whole input, as an image is normalized inside a model
_EVERY = {"sub", "add", "mul", "div", "sub_", "add_", "mul_", "div_", "clamp"}


def _reached(module, graph, value) -> tuple | None:
    """What [value], an input, must be for the first weights it goes into: its type, its shape (open sizes named) and, for
    ids, how many rows the table has. A convolution takes images with as many channels as its weights, a matrix rows
    of its width, an embedding whole numbers."""
    def weight(v):
        """The tensor a value stands for: a constant, or an attribute of the module by its path"""
        node, path = v.node(), []
        while node.kind() == "prim::GetAttr":
            path.append(node.s("name"))
            node = node.inputsAt(0).node()
        if path:
            held = module
            for name in reversed(path):
                held = getattr(held, name, None)
            return held
        return v.toIValue() if node.kind() == "prim::Constant" else None

    todo, seen = [value], set()
    while todo:
        at = todo.pop(0)
        if at.debugName() in seen:
            continue
        seen.add(at.debugName())
        for use in at.uses():
            node = use.user
            op = node.kind().split("::")[-1]
            given = list(node.inputs())
            if op in _SAME and use.offset == 0 or op in _EVERY and (op == "clamp" or weight(given[1 - min(use.offset, 1)]) is not None):
                todo.append(node.output())
                continue
            if op == "Loop" and use.offset >= 2:  # carried through a loop: the trip count and the condition come first
                todo.append(list(next(iter(node.blocks())).inputs())[use.offset - 1])
                continue
            table = None
            if op == "embedding" and use.offset == 1:
                table = weight(given[0])
                if hasattr(table, "shape"):
                    return "int64", ["batch", "sequence"], int(table.shape[0])
            if op in ("_convolution", "conv1d", "conv2d", "conv3d") and use.offset == 0:
                table = weight(given[1])
                if hasattr(table, "shape"):
                    groups = given[8 if op == "_convolution" else 6].toIValue() or 1
                    sides = {3: ["length"], 4: ["height", "width"], 5: ["depth", "height", "width"]}[table.dim()]
                    return _type(table), ["batch", int(table.shape[1]) * int(groups), *sides], None
            if op in ("linear", "matmul", "addmm") and use.offset == (1 if op == "addmm" else 0):
                table = weight(given[2 if op == "addmm" else 1])
                if hasattr(table, "shape") and table.dim() == 2:
                    return _type(table), ["batch", int(table.shape[1] if op == "linear" else table.shape[0])], None
    return None


def _type(tensor) -> str:
    return str(tensor.dtype).removeprefix("torch.")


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
