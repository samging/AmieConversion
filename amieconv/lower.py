"""An ExportedProgram lowered to a runtime's format, with pt2Topte (ExecuTorch), pt2ToMlmodel (CoreML) and PyTorch's own
AOTInductor (libtorch, in AOTI4onnx's environment).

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
    import tempfile

    import torch

    started = time.time()
    exported = torch.export.load(program)
    example = exported.example_inputs
    with tempfile.TemporaryDirectory(dir=Path(output).parent) as work:
        plain = program
        if _otherwise_in_coreml(exported) or _unknown_to_coreml(exported):
            plain = str(Path(work) / "plain.pt2")
            exported = _plain(_written_out(exported))
            torch.export.save(exported, plain)
        wide = _past_half(exported, example)
        del exported
        _converter().convert_exported(plain, output, wide=wide)
    return {"output": output, "meta": meta_of(program), "seconds": round(time.time() - started, 2)}


def _otherwise_in_coreml(exported) -> bool:
    """Whether [exported] has an operator that coremltools translates into another one: it takes GELU's tanh form for the exact
    one, and scales what rms_norm reads to 1 without its epsilon, which then weighs thousands of times as much"""
    import torch

    aten = torch.ops.aten
    return any(n.target is aten.rms_norm.default or (n.target is aten.gelu.default and n.kwargs.get("approximate", (*n.args, "none")[1]) == "tanh")
               for n in exported.graph.nodes)


def _written_out(exported):
    """[exported] with the operators of [_otherwise_in_coreml] in ones that coremltools translates as they are"""
    import math

    import torch

    def gelu(x, approximate="none"):
        if approximate != "tanh":
            return NotImplemented
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * (x * x * x))))

    def rms_norm(x, shape, weight=None, eps=None):
        mean = (x * x).mean([-1 - i for i in range(len(shape))], keepdim=True)
        out = x * torch.rsqrt(mean + (torch.finfo(x.dtype).eps if eps is None else eps))
        return out if weight is None else out * weight

    if not _otherwise_in_coreml(exported):
        return exported
    return exported.run_decompositions({torch.ops.aten.gelu.default: gelu, torch.ops.aten.rms_norm.default: rms_norm})


def _past_half(exported, example) -> bool:
    """Whether a run on [example] has values that float16, which CoreML computes in, can't hold or nearly so: a language
    model's before its norms, and their squares. A mask's lowest number isn't one, it is minus infinity in either."""
    import torch

    if example is None:
        return False
    most = torch.finfo(torch.float16).max / 4

    class Watch(torch.fx.Interpreter):
        past = False

        def run_node(self, node):
            value = super().run_node(node)
            if not self.past and node.op == "call_function" and isinstance(value, torch.Tensor) and value.is_floating_point():
                sizes = value.abs()
                self.past = bool(((sizes > most) & (sizes < 1e30)).any())
            return value

    watch = Watch(exported.module())
    with torch.no_grad():
        watch.run(*example[0], *example[1].values())
    return watch.past


def _unknown_to_coreml(exported) -> set:
    """The operators of [exported] that coremltools has no translation of"""
    import torch
    from coremltools.converters.mil.frontend.torch.torch_op_registry import _TORCH_OPS_REGISTRY as known

    # It knows where of three tensors, not with a number among them
    where = torch.ops.aten.where
    numbers = {where.Scalar, where.ScalarSelf, where.ScalarOther}

    def name(op) -> str:
        return op._schema.name.split("::")[-1]
    return {n.target for n in exported.graph.nodes if n.op == "call_function" and isinstance(n.target, torch._ops.OpOverload)
            and (n.target in numbers or (name(n.target) not in known and name(n.target).rstrip("_") not in known))}


def _plain(exported):
    """[exported] with each operator coremltools doesn't know (aten.diff, which a language model's mask is made with) written
    in those it does, by PyTorch's own decompositions, and without the ones that compute nothing (an alias, a check)"""
    import torch
    from torch._decomp import core_aten_decompositions

    core = core_aten_decompositions()
    for _ in range(4):  # one may be written in another it doesn't know
        table = {op: core[op] if op in core else op.decompose for op in _unknown_to_coreml(exported) if op in core or op._can_decompose()}
        if not table:
            break
        exported = exported.run_decompositions(table)
    same = {"alias", "detach", "lift_fresh_copy", "lift_fresh", "alias_copy", "detach_copy"}
    graph = exported.graph_module.graph
    for node in list(graph.nodes):
        if node.op != "call_function" or not isinstance(node.target, torch._ops.OpOverload):
            continue
        name = node.target._schema.name.split("::")[-1]
        if name in same and not any(u.op == "output" for u in node.users):
            node.replace_all_uses_with(node.args[0])
            graph.erase_node(node)
        elif name == "_assert_tensor_metadata" and not node.users:
            graph.erase_node(node)
    exported.graph_module.recompile()
    return exported


def program_to_aoti(program: str, output: str) -> dict:
    """ExportedProgram -> AOTInductor package: compiled for libtorch on this machine, with the program's model_meta.json inside."""
    import torch

    started = time.time()
    exported = torch.export.load(program)
    with torch.no_grad():
        torch._inductor.aoti_compile_and_package(exported, package_path=output)
    meta = meta_of(program) or _meta(exported)
    with zipfile.ZipFile(output, "a") as zf:
        zf.writestr(META_NAME, json.dumps(meta))
    return {"output": output, "meta": meta, "seconds": round(time.time() - started, 2)}


def _meta(exported) -> dict:
    """What a program that wasn't made here says of its inputs and outputs, for the package's model_meta.json"""
    nodes = {n.name: n for n in exported.graph.nodes}

    def spec(name: str) -> dict:
        value = nodes[name].meta["val"]
        return {"name": name, "dtype": str(value.dtype).removeprefix("torch."), "shape": [int(d) for d in value.shape]}
    return {"inputs": [spec(n) for n in exported.graph_signature.user_inputs], "outputs": [spec(n) for n in exported.graph_signature.user_outputs]}
