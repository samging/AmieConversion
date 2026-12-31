"""ONNX or TorchScript -> ExportedProgram / AOTInductor package, with the inputs the rules chose: ONNX by AOTI4onnx,
TorchScript by PyTorch's own converter (TS2EPConverter).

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
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import torch

from amieconv import tensors
from amieconv.digest import META_NAME, cache_of, empty_of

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

    model = onnx.load(onnx_path, load_external_data=False)
    beside = _files_beside(model)
    by_name = {s["name"]: s for s in inputs}
    _without_cache(model.graph, int(inputs[0]["shape"][0]) if inputs and inputs[0]["shape"] else 1)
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
    if beside:
        # The slimmer writes a model from memory in one piece, which holds 2 GB at most; from a file its weights stay apart
        for name in beside:
            (workdir / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(onnx_path).parent / name, workdir / name)
        whole = workdir / "whole.onnx"
        onnx.save(model, str(whole))
        model = onnxslim.slim(str(whole))
        for file in (whole, *(workdir / name for name in beside)):
            file.unlink()
    else:
        model = onnxslim.slim(model)
    _fold_integer_weights(model.graph)
    _fold_biases(model.graph)
    _plain_norm_names(model.graph)
    path = workdir / "pinned.onnx"
    onnx.save(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True, location="pinned.onnx.data")
    return str(path)


def _files_beside(model) -> set[str]:
    """The files that [model] keeps weights in, by their paths from its own folder"""
    from onnx import external_data_helper as external

    found = {external.ExternalDataInfo(t).location for t in external._get_all_tensors(model) if external.uses_external_data(t)}
    if outside := [name for name in found if Path(name).is_absolute() or ".." in Path(name).parts]:
        raise ValueError(f"the model keeps weights outside its folder: {outside}")
    return found


def _without_cache(graph, batch: int):
    """A decoder without the keys and values it takes from the step before and gives to the next (digest.cache_of):
    nothing is kept yet, as at the first step, so the whole text goes in at once. Of one text it gives the logits of the
    last token ([_last_logits]), the only ones the next token is chosen by."""
    from onnx import helper

    past, present = cache_of(graph)
    empty = {i.name: empty_of(i, batch) for i in past}
    if not empty:
        return
    for node in graph.node:
        if node.op_type == "GroupQueryAttention":  # its cache is optional
            for k, name in enumerate(node.input):
                if name in empty:
                    node.input[k] = ""
        elif node.op_type == "Concat" and any(i in empty for i in node.input):
            left = [i for i in node.input if i not in empty]
            if left:
                del node.input[:]
                node.input.extend(left)
                if len(left) == 1:
                    node.op_type = "Identity"
                    del node.attribute[:]
    # What is left asks for the past's size, or whether there is one
    used = {i for node in graph.node for i in node.input}
    types = {i.name: i.type.tensor_type.elem_type for i in past}
    graph.initializer.extend(helper.make_tensor(name, types[name], shape, []) for name, shape in empty.items() if name in used)
    gone = {v.name for v in present}
    for values, names in ((graph.input, empty), (graph.output, gone)):
        kept = [v for v in values if v.name not in names]
        del values[:]
        values.extend(kept)
    if batch == 1:
        _last_logits(graph)


def _last_logits(graph):
    """The logits of a text's last token alone, where its mask ends or its positions are highest (what fills it up has 0
    in both): for each of 512 tokens the 262144 of Gemma would be half a gigabyte an answer."""
    from onnx import TensorProto, helper

    names = {i.name for i in graph.input}
    maker = next((n for n in graph.node if "logits" in n.output), None)
    if maker is None or not {"attention_mask", "position_ids"} & names:
        return
    if "attention_mask" in names:
        found = [helper.make_node("ReduceSum", ["attention_mask"], ["last_count"], keepdims=0), helper.make_node("Sub", ["last_count", "last_one"], ["last_place"])]
    else:
        found = [helper.make_node("ReduceMax", ["position_ids"], ["last_place"], keepdims=0)]
    types = {i.name: i.type.tensor_type.elem_type for i in graph.input}
    whole = types["attention_mask" if "attention_mask" in names else "position_ids"]
    graph.initializer.extend([helper.make_tensor("last_one", whole, [], [1]), helper.make_tensor("last_shape", TensorProto.INT64, [1], [1])])
    found.append(helper.make_node("Reshape", ["last_place", "last_shape"], ["last_index"]))
    weights = {t.name for t in graph.initializer} | {o for n in graph.node if n.op_type == "Transpose" for o in n.output}
    if maker.op_type == "MatMul" and maker.input[1] in weights:  # so the rows nobody reads aren't computed
        found.append(helper.make_node("Gather", [maker.input[0], "last_index"], ["last_hidden"], axis=1))
        maker.input[0] = "last_hidden"
    else:
        maker.output[list(maker.output).index("logits")] = "every_logits"
        found.append(helper.make_node("Gather", ["every_logits", "last_index"], ["logits"], axis=1))
    # After what they read: the slimmer and the converter take the nodes in order
    rest = [n for n in graph.node if n is not maker]
    order = [*rest, *found, maker] if maker.input[0] == "last_hidden" else [*rest, maker, *found]
    order = [type(maker).FromString(n.SerializeToString()) for n in order]
    del graph.node[:]
    graph.node.extend(order)


def _fold_integer_weights(graph):
    """Each convolution's weight and bias stored in integers with a scale (a DequantizeLinear of constants) stored as
    the floats they stand for: a convolution takes them as weights only."""
    import numpy as np
    from onnx import numpy_helper

    weights = {t.name: t for t in graph.initializer}
    makers = {o: n for n in graph.node for o in n.output}
    folded = set()
    for node in graph.node:
        for name in node.input[1:3] if node.op_type in ("Conv", "ConvTranspose") else ():
            made = makers.get(name)
            if made is None or made.op_type != "DequantizeLinear" or name in folded or any(i and i not in weights for i in made.input):
                continue
            attributes = {a.name: a.i for a in made.attribute}
            if attributes.get("block_size"):
                continue
            value, scale, *zero = [numpy_helper.to_array(weights[i]) for i in made.input if i]
            if scale.size > 1:  # one per slice of an axis
                along = [1] * value.ndim
                along[attributes.get("axis", 1)] = -1
                scale, zero = scale.reshape(along), [z.reshape(along) for z in zero]
            whole = value.astype(np.int64) - (zero[0].astype(np.int64) if zero else 0)
            graph.initializer.append(numpy_helper.from_array((whole * scale).astype(scale.dtype), name))
            folded.add(name)
    kept = [n for n in graph.node if not (n.op_type == "DequantizeLinear" and n.output[0] in folded)]
    del graph.node[:]
    graph.node.extend(kept)


def _fold_biases(graph):
    """Each convolution's bias that is a constant spread by an Expand (as PyTorch's exporter writes a zero bias)
    stored as a weight. The slimmer leaves an Expand alone, as it makes a model grow, and a convolution takes its
    bias as a weight only. A bias has one number per channel, so nothing grows here."""
    import numpy as np
    from onnx import numpy_helper

    weights = {t.name: t for t in graph.initializer}
    makers = {o: n for n in graph.node for o in n.output}
    folded = set()
    for node in graph.node:
        bias = node.input[2] if node.op_type in ("Conv", "ConvTranspose") and len(node.input) > 2 else ""
        expand = makers.get(bias)
        if expand is None or expand.op_type != "Expand" or bias in folded or node.input[1] not in weights:
            continue
        value, shape = expand.input
        # A CastLike to a tensor's type: a bias is of its weight's type, so that is the type it casts to
        if value in makers and makers[value].op_type == "CastLike":
            value = makers[value].input[0]
        if value not in weights or shape not in weights:
            continue
        spread = numpy_helper.to_array(weights[value]) * np.ones(numpy_helper.to_array(weights[shape]))  # broadcasts both ways, as Expand
        graph.initializer.append(numpy_helper.from_array(spread.astype(numpy_helper.to_array(weights[node.input[1]]).dtype), bias))
        folded.add(bias)
    kept = [n for n in graph.node if not (n.op_type == "Expand" and n.output[0] in folded)]
    del graph.node[:]
    graph.node.extend(kept)


def _plain_norm_names(graph):
    """Batch normalizations named without `/` and `.`: their weights are named after them, and ExecuTorch, which makes
    a convolution of one, looks its new weight up by a name torch.fx has written plainly."""
    kept = {v.name for v in (*graph.input, *graph.output)}
    new = {}
    for node in graph.node:
        name = node.output[0]
        if node.op_type == "BatchNormalization" and name not in kept and not name.isidentifier():
            new[name] = f"norm_{len(new)}_" + re.sub(r"\W", "_", name)

    def rename(g):
        for node in g.node:
            for names in (node.input, node.output):
                for k, n in enumerate(names):
                    if n in new:
                        names[k] = new[n]
            for a in node.attribute:
                for inner in ([a.g] if a.HasField("g") else []) + list(a.graphs):
                    rename(inner)
        for v in g.value_info:
            v.name = new.get(v.name, v.name)

    rename(graph)


def _lowerable(exported):
    """Without what ExecuTorch's lowering stops at, though it changes no answer: the in-place detach torch.tensor()
    leaves on a constant it makes while it is traced, and the -inf a MaxPool is padded with, which its XNNPACK backend
    can't write into a .pte. The least number of the type is as good.

    A copy of a tensor that is used itself too (a Cast to the type it has) goes: XNNPACK drops it inside a part of the
    graph, which then gives one tensor out twice, and is refused for it.

    Weights nothing reads go too. onnx2pytorch keeps each initializer beside the layer it gave a copy of it, and both
    would be written: every model twice its size."""
    from torch.export.graph_signature import InputKind

    graph = exported.graph_module.graph
    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        if node.target is torch.ops.aten.detach_.default:
            node.replace_all_uses_with(node.args[0])
            graph.erase_node(node)
        elif node.target is torch.ops.aten.pad.default and len(node.args) == 4 and node.args[3] in (float("inf"), float("-inf")):
            limits = torch.finfo(node.meta["val"].dtype)
            node.args = (*node.args[:3], limits.min if node.args[3] < 0 else limits.max)
    copies = (torch.ops.aten.clone.default, torch.ops.aten.to.dtype)
    # What is written in place needs its copy
    if not any(n.op == "call_function" and getattr(getattr(n.target, "_schema", None), "is_mutable", False) for n in graph.nodes):
        for node in list(graph.nodes):
            if node.op != "call_function" or node.target not in copies or any(u.op == "output" for u in node.users):
                continue
            was, now = node.args[0].meta["val"], node.meta["val"]
            if was.dtype == now.dtype and was.dim_order() == now.dim_order():
                node.replace_all_uses_with(node.args[0])
                graph.erase_node(node)
    idle = {n.name: n for n in graph.nodes if n.op == "placeholder" and not n.users}
    kept = []
    for spec in exported.graph_signature.input_specs:
        if spec.kind in (InputKind.PARAMETER, InputKind.BUFFER, InputKind.CONSTANT_TENSOR) and spec.arg.name in idle:
            graph.erase_node(idle[spec.arg.name])
            exported.state_dict.pop(spec.target, None)
            exported.constants.pop(spec.target, None)
        else:
            kept.append(spec)
    exported.graph_signature.input_specs[:] = kept
    exported.graph_module.recompile()
    return exported


def _answers(exported) -> list:
    """What [exported] gives, as the tensors without values it was traced with; none when one of them isn't a tensor"""
    from torch.export.graph_signature import OutputKind

    nodes = {n.name: n for n in exported.graph.nodes}
    specs = [s for s in exported.graph_signature.output_specs if s.kind == OutputKind.USER_OUTPUT]
    values = [nodes[s.arg.name].meta.get("val") if getattr(s.arg, "name", None) in nodes else None for s in specs]
    fixed = [isinstance(v, torch.Tensor) and all(isinstance(d, int) for d in v.shape) for v in values]
    return values if values and all(fixed) else []


def _export(onnx_path: str, inputs: list, dtype: str, workdir: Path):
    import onnx_aoti  # AOTI4onnx, the converter

    torch_model, converted = onnx_aoti.load_onnx_as_torch(_pinned(onnx_path, inputs, workdir), _TORCH[dtype])
    examples = tuple(example(s) for s in inputs)
    with torch.no_grad():
        exported = _lowerable(torch.export.export(torch_model, examples))
        # The trace knows what it gives: a model of 1024 by 1024 images takes gigabytes to run
        answer = _answers(exported) or tensors.outputs(torch_model(*examples))
    _named(exported, [s["name"] for s in inputs])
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


def _from_torchscript(path: str, inputs: list):
    """The TorchScript model at [path] as an ExportedProgram, and what is said of it"""
    import warnings

    from torch._export.converter import TS2EPConverter

    module = torch.jit.load(path, map_location="cpu").eval()
    examples = tuple(example(s) for s in inputs)
    takes = module.forward.schema.arguments[1:]
    if len(examples) < len(takes):
        # The arguments left at their defaults go inside: the converter takes only what it is given an example of
        # (tracing keeps a scripted model's branches and loops as they are)
        class Given(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, *given):
                return self.inner(*given)
        module = torch.jit.trace(Given(module), examples, check_trace=False).eval()
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        answer = tensors.outputs(module(*examples))
        converted = TS2EPConverter(module, examples).convert()
        # It leaves the sizes open; exported again they are the examples', as every program's here
        exported = torch.export.export(converted.module(), examples)
        exported = _lowerable(torch.export.export(module, examples) if (module := _sizes_known(exported)) is not None else exported)
        # The converter leaves the weights tied to the model's own, which ExecuTorch's lowering can't copy
        for held in (exported.state_dict, exported.constants):
            for name, value in held.items():
                if isinstance(value, torch.nn.Parameter):
                    held[name] = torch.nn.Parameter(value.detach().clone(), requires_grad=False)
                elif isinstance(value, torch.Tensor):
                    held[name] = value.detach().clone()
    _named(exported, [s["name"] for s in inputs])
    meta = {
        "inputs": [{"name": s["name"], "dtype": s["dtype"], "shape": [int(d) for d in s["shape"]]} for s in inputs],
        "outputs": [{"name": f"output_{i}", "dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape)} for i, t in enumerate(answer)],
        "dtype": "float32",
    }
    return exported, meta


def _sizes_known(exported):
    """[exported] as a module with the numbers a trace took out of tensors that no input reaches put in as numbers; None
    when it has none. `x.shape[-1] // 2` is traced as a division of tensors, and what is cut to such a size has one that
    looks open, which no runtime's lowering takes."""
    module = exported.module()
    graph = module.graph
    known = {}

    class OfInput(Exception):
        pass

    def value(node):
        if node not in known:
            if node.op == "get_attr":
                held = module
                for part in node.target.split("."):
                    held = getattr(held, part)
                known[node] = held
            elif node.op == "call_function" and not getattr(getattr(node.target, "_schema", None), "is_mutable", False):
                known[node] = node.target(*torch.fx.map_arg(node.args, value), **torch.fx.map_arg(node.kwargs, value))
            else:
                raise OfInput
        return known[node]

    replaced = False
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target not in (torch.ops.aten._local_scalar_dense.default, torch.ops.aten.item.default):
            continue
        try:
            number = value(node)
        except (OfInput, RecursionError):
            continue
        node.replace_all_uses_with(number)
        graph.erase_node(node)
        replaced = True
    if not replaced:
        return None
    module.recompile()
    return module


def _named(exported, names: list) -> None:
    """The inputs of [exported] called [names], by which CoreML shows and sorts them: torch.export and the TorchScript converter
    call them otherwise (input_list_0, mask_1). Where a name can't be one in Python, several are x_000, x_001: sorted as they come."""
    import builtins
    import keyword

    def plain(name: str) -> bool:
        return name.isidentifier() and not keyword.iskeyword(name) and not hasattr(builtins, name) and name not in ("torch", "math", "inf", "nan", "device")
    if not all(plain(n) for n in names):
        if len(names) == 1:
            return
        names = [f"x_{i:03d}" for i in range(len(names))]
    nodes = {n.name: n for n in exported.graph.nodes}
    of_user = [s for s in exported.graph_signature.input_specs if s.kind.name == "USER_INPUT"]
    called = exported.module_call_graph[0].signature
    was = {}
    # One that has the name of another's input makes way first
    for spec, name in zip(of_user, names):
        if name in nodes and nodes[name] is not nodes[spec.arg.name]:
            if nodes[name].op == "placeholder":
                return
            nodes[name]._rename(f"{name}_value")
    for spec, name in zip(of_user, names):
        node = nodes[spec.arg.name]
        if node.name != name:
            was[node.name] = name
            node._rename(name)
            node.target = node.name
            spec.arg.name = node.name
    if called is not None:
        for argument in called.inputs:
            if getattr(argument, "name", None) in was:
                argument.name = was[argument.name]
        # What a later pass (run_decompositions) names them by again
        if called.forward_arg_names:
            called.forward_arg_names = list(names)
    exported.graph_module.recompile()


def torchscript_to_program(torchscript: str, output: str, inputs: list) -> dict:
    """TorchScript (torch.jit.save) -> ExportedProgram"""
    started = time.time()
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    exported, meta = _from_torchscript(torchscript, inputs)
    torch.export.save(exported, str(out), extra_files={META_NAME: json.dumps(meta)})
    return {"output": str(out), "meta": meta, "seconds": round(time.time() - started, 2)}


def remove(path: str) -> None:
    """Removes what a failed step left (a file or a folder)."""
    p = Path(path)
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)
    elif p.exists():
        p.unlink()
