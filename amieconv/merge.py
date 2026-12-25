"""Several ONNX models merged into one graph, with onnx.compose.

    chain     each model's inputs are fed by the outputs of those before it: a -> b -> c
    parallel  the models side by side in one graph, sharing the inputs they have in common if asked

What onnx.compose leaves to its caller is done here: one opset and IR version for all, names that clash, weights over
protobuf's 2 GB, and which output feeds which input when nobody said.
"""
import json
import os
import shutil
import tempfile
from pathlib import Path

import onnx
from onnx import compose, helper, version_converter

# A protobuf message holds 2 GB at most: well before that the weights go to a file beside the model
_INLINE_LIMIT = 1_500_000_000
# The image size of each input, {"<input>": [height, width]}: a merged model has no configs beside it, and its inputs may differ
IMAGE_SIZES = "amieconv.image_sizes"


def _inputs(graph) -> list:
    """What the graph is fed: old models list their weights among the inputs too."""
    weights = {t.name for t in graph.initializer} | {t.values.name for t in graph.sparse_initializer}
    return [i for i in graph.input if i.name not in weights]


def _type(value) -> str:
    if value.type.WhichOneof("value") != "tensor_type":
        return value.type.WhichOneof("value") or "unknown"
    t = value.type.tensor_type
    dtype = onnx.TensorProto.DataType.Name(t.elem_type).lower()
    dims = [str(d.dim_value) if d.HasField("dim_value") else (d.dim_param or "?") for d in t.shape.dim]
    return f"{dtype}[{', '.join(dims)}]" if t.HasField("shape") else dtype


def _said(values) -> str:
    return ", ".join(f"{v.name} {_type(v)}" for v in values) or "none"


def _mismatch(out, into):
    """Why [out] can't feed [into], or None. Dimensions left open agree with any."""
    kinds = out.type.WhichOneof("value"), into.type.WhichOneof("value")
    if None in kinds:
        return None
    if kinds[0] != kinds[1]:
        return "one is a tensor, the other isn't"
    if kinds[0] != "tensor_type":
        return None
    a, b = out.type.tensor_type, into.type.tensor_type
    if a.elem_type and b.elem_type and a.elem_type != b.elem_type:
        return "their types differ"
    if a.HasField("shape") and b.HasField("shape"):
        if len(a.shape.dim) != len(b.shape.dim):
            return "their numbers of dimensions differ"
        for x, y in zip(a.shape.dim, b.shape.dim):
            if x.HasField("dim_value") and y.HasField("dim_value") and x.dim_value != y.dim_value:
                return "their shapes differ"
    return None


def _connections(outputs, inputs, asked, name) -> list:
    """Which of [outputs] feeds which of [inputs]: as [asked], else by name, the only pair, or the only fit."""
    outs, ins = {o.name: o for o in outputs}, {i.name: i for i in inputs}
    if asked is not None:
        pairs = asked
    elif set(outs) & set(ins):
        pairs = [(n, n) for n in ins if n in outs]
    elif len(outs) == 1 and len(ins) == 1:
        pairs = [(next(iter(outs)), next(iter(ins)))]
    else:
        fits = {i: [o for o in outs if _mismatch(outs[o], ins[i]) is None] for i in ins}
        pairs = [(f[0], i) for i, f in fits.items() if len(f) == 1]
        if not pairs or len({o for o, _ in pairs}) != len(pairs) or any(len(f) > 1 for f in fits.values()):
            raise ValueError(
                f"it isn't clear what feeds {name}: say it with output=input. Outputs: {_said(outputs)}. Its inputs: {_said(inputs)}"
            )
    for o, i in pairs:
        why = _mismatch(outs[o], ins[i])
        if why:
            raise ValueError(f"{o} {_type(outs[o])} can't feed {i} {_type(ins[i])} of {name}: {why}")
    return pairs


def _names(model) -> set:
    names = set()

    def walk(graph):
        names.update(v.name for v in (*graph.input, *graph.output, *graph.value_info))
        names.update(t.name for t in graph.initializer)
        names.update(n for t in graph.sparse_initializer for n in (t.values.name, t.indices.name))
        for node in graph.node:
            names.update((node.name, *node.input, *node.output))
            for a in node.attribute:
                for g in ([a.g] if a.HasField("g") else []) + list(a.graphs):
                    walk(g)

    walk(model.graph)
    names.update(f.name for f in model.functions)
    names.discard("")
    return names


def _rename_uses(graph, new: dict):
    for node in graph.node:
        for k, n in enumerate(node.input):
            if n in new:
                node.input[k] = new[n]
        for a in node.attribute:
            for g in ([a.g] if a.HasField("g") else []) + list(a.graphs):
                _rename_uses(g, new)


def _one_version(models: list, names: list) -> list:
    """The models at one opset and IR version, the newest among them."""
    opset = max(o.version for m in models for o in m.opset_import if o.domain in ("", "ai.onnx"))
    out = []
    for m, name in zip(models, names):
        own = next((o.version for o in m.opset_import if o.domain in ("", "ai.onnx")), opset)
        if own != opset:
            try:
                m = version_converter.convert_version(m, opset)
            except Exception as e:
                raise ValueError(f"{name} is of opset {own} and couldn't be raised to {opset}, the newest of the models: {e}") from e
        out.append(m)
    ir = max(m.ir_version for m in out)
    others = {}
    for m, name in zip(out, names):
        m.ir_version = ir
        for o in m.opset_import:
            if o.domain not in ("", "ai.onnx") and others.setdefault(o.domain, o.version) != o.version:
                raise ValueError(f"the models use version {others[o.domain]} and {o.version} of the operators of {o.domain}")
    return out


def _join(a, b, pairs: list, order: int, share: bool):
    """[b] added to [a], with [pairs] (output of a, input of b) connected: (model, b's prefix, its inputs that a's stand for)."""
    inputs = [i.name for i in _inputs(b.graph)]
    new = {n: n for n in inputs}
    prefix = ""
    if _names(a) & _names(b):
        prefix = f"m{order}_"
        while any(n.startswith(prefix) for n in _names(a)):
            prefix = "_" + prefix
        b = compose.add_prefix(b, prefix)
        new = {n: prefix + n for n in inputs}
    shared = {}
    if share:
        theirs = {i.name: i for i in _inputs(a.graph)}
        ours = {i.name: i for i in _inputs(b.graph)}
        for n in inputs:
            if n in theirs and _mismatch(theirs[n], ours[new[n]]) is None:
                shared[new[n]] = n
        if not shared:
            raise ValueError(f"no input to share: no name and type in both {_said(theirs.values())} and {_said(ours.values())}")
    graph = compose.merge_graphs(a.graph, b.graph, io_map=[(o, new[i]) for o, i in pairs])
    if shared:
        passed = [o.name for o in graph.output if o.name in shared]
        if passed:  # merged away, they would be missing among the outputs
            raise ValueError(f"the inputs {passed} are outputs too and can't be shared")
        _rename_uses(graph, shared)
        kept = [i for i in graph.input if i.name not in shared]
        del graph.input[:]
        graph.input.extend(kept)
    opsets = {("" if o.domain == "ai.onnx" else o.domain): o.version for m in (a, b) for o in m.opset_import}
    model = helper.make_model(
        graph, producer_name="amieconv.merge", ir_version=a.ir_version, opset_imports=[helper.make_opsetid(d, v) for d, v in opsets.items()]
    )
    model.functions.extend([*a.functions, *b.functions])
    # Each model's own notes (labels, strides): the first one's keep their key
    notes = {p.key: p.value for p in a.metadata_props}
    for p in b.metadata_props:
        notes[p.key if notes.get(p.key, p.value) == p.value else f"m{order}.{p.key}"] = p.value
    helper.set_model_props(model, notes)
    return model, prefix, shared


def _part(model, order: int, prefix: str, first: int) -> dict:
    """What became of one model: its operators lie together in the merged graph, from [first] on."""
    return {
        "order": order + 1, "prefix": prefix, "nodes": {"first": first, "count": len(model.graph.node)},
        "inputs": {i.name: {"name": prefix + i.name, "type": _type(i)} for i in _inputs(model.graph)},
        "outputs": {o.name: {"name": prefix + o.name, "type": _type(o)} for o in model.graph.output},
    }


def merge(models: list, output: str, connect: list = None, parallel: bool = False, share_inputs: bool = False, overwrite: bool = False, keys: list = None,
          image_sizes: list = None) -> dict:
    """[models] (paths) as one ONNX model at [output]; [connect] is [[output, input], ...], names as the models have them.

    The answer's "models" says what became of each, under its key of [keys] (else its file's name): where its operators
    are in the merged graph, the prefix its names got, and what each of its inputs and outputs is called or joined to.
    [image_sizes] says for each model what its configs do, {input: [height, width]}; the merged one notes it (IMAGE_SIZES).
    """
    if len(models) < 2:
        raise ValueError("a merge takes two models or more")
    if parallel and connect:
        raise ValueError("models side by side have nothing connected")
    if share_inputs and not parallel:
        raise ValueError("only models side by side share inputs")
    out = Path(output).absolute()
    data = out.with_name(out.name + "_data")
    if any(os.path.realpath(m) == os.path.realpath(p) for m in models for p in (out, data)):
        raise ValueError(f"{out} is one of the models to merge")
    taken = [str(p) for p in (out, data) if p.exists()]
    if taken and not overwrite:
        raise FileExistsError(f"{', '.join(taken)} exists already")

    names = [Path(m).name for m in models]
    keys = list(keys or [Path(m).stem for m in models])
    if len(keys) != len(models) or len(set(keys)) != len(keys):
        raise ValueError(f"each model needs a key of its own, got {keys}")
    loaded = _one_version([onnx.load(m) for m in models], names)
    asked = [tuple(p) for p in connect] if connect else None
    used, connections = set(), []
    merged = loaded[0]
    parts = {keys[0]: _part(merged, 0, "", 0)}
    # Who gives each output of the merged graph: the model's key and the output's name there
    givers = {o.name: (keys[0], o.name) for o in merged.graph.output}
    for k, model in enumerate(loaded[1:], start=2):
        pairs = []
        if not parallel:
            outs, ins = list(merged.graph.output), _inputs(model.graph)
            mine = None
            if asked is not None:
                mine = [p for p in asked if p not in used and p[0] in {o.name for o in outs} and p[1] in {i.name for i in ins}]
                used.update(mine)
                mine = mine or None
                if mine is None and len(models) == 2:
                    raise ValueError(f"{', '.join('='.join(p) for p in asked)} names no output and input. Outputs: {_said(outs)}. Inputs of {names[k - 1]}: {_said(ins)}")
            pairs = _connections(outs, ins, mine, names[k - 1])
            connections += [{"output": o, "input": i, "model": names[k - 1]} for o, i in pairs]
        first = len(merged.graph.node)
        merged, prefix, shared = _join(merged, model, pairs, k, share_inputs)
        key = keys[k - 1]
        part = parts[key] = _part(model, k - 1, prefix, first)
        for o, i in pairs:
            giver, theirs = givers[o]
            part["inputs"][i] = {**part["inputs"][i], "name": None, "from": {"model": giver, "output": theirs}}
            out_of = parts[giver]["outputs"][theirs]
            out_of["name"] = None
            out_of.setdefault("to", []).append({"model": key, "input": i})
        for ours, theirs in shared.items():
            part["inputs"][ours.removeprefix(prefix)].update(name=theirs, shared=True)
        givers.update({prefix + o.name: (key, o.name) for o in model.graph.output})
    left = [p for p in asked or [] if p not in used]
    if left:
        raise ValueError(f"no output and input for {', '.join('='.join(p) for p in left)}")

    if image_sizes and any(image_sizes):
        _note_sizes(merged, [parts[k] for k in keys], image_sizes)

    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".merge-", dir=out.parent))
    try:
        big = merged.ByteSize() > _INLINE_LIMIT
        if big:
            onnx.save_model(merged, work / out.name, save_as_external_data=True, all_tensors_to_one_file=True, location=data.name)
        else:
            onnx.save_model(merged, work / out.name)
        result = {
            "path": str(out), "inputs": [f"{i.name} {_type(i)}" for i in _inputs(merged.graph)],
            "outputs": [f"{o.name} {_type(o)}" for o in merged.graph.output], "connections": connections,
            "nodes": len(merged.graph.node), "models": parts, "files": [out.name] + ([data.name] if big else []),
        }
        del merged, loaded
        _opens(work / out.name)
        if data.exists() and not big:
            data.unlink()
        for f in result["files"]:
            os.replace(work / f, out.with_name(f))
        return result
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _note_sizes(model, parts: list, sizes: list):
    """[sizes] in the merged [model]'s notes, by the names its inputs have there. The note of a model that was a merge itself goes: its sizes are among these."""
    images = {i.name for i in _inputs(model.graph) if len(i.type.tensor_type.shape.dim) in (3, 4)}
    noted = {}
    for part, own in zip(parts, sizes):
        for name, size in own.items():
            now = part["inputs"].get(name, {}).get("name")
            if now in images:  # an input shared by several takes the first one's size
                noted.setdefault(now, size)
    notes = {p.key: p.value for p in model.metadata_props if p.key != IMAGE_SIZES and not p.key.endswith("." + IMAGE_SIZES)}
    helper.set_model_props(model, {**notes, IMAGE_SIZES: json.dumps(noted)})


def _opens(path: Path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.log_severity_level = 3
    try:
        ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    except Exception as e:
        raise ValueError(f"the merged model doesn't open in ONNX Runtime, nothing was written: {e}") from e
