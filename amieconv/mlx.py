"""Hugging Face causal language models -> ExecuTorch programs for MLX, in llm2mlx's environment: the GPU of a Mac with Apple
silicon, and nothing else. ExecuTorch has its MLX backend from 1.5 on and llm2pte stays on 1.2, hence an environment of its own.

The program is `forward(input_ids [1, n], cache_position [n])` -> logits [1, 1, vocabulary] after the last token, n up to
[AT_ONCE]. Its keys and values are not in it: each layer hands them to a cache the runtime makes (kvcache.update_and_attend), of the
sizes the program's constant methods say and for as many tokens as the one who opens it asks (runtime/src/pte_runtime.cpp).

ExecuTorch's own example (backends/mlx/examples/llm) keeps them in the program and finds the position of a token by counting what
isn't zero in them, so a second text on the same open model is read at the first one's end. Here the position is the one given.

MLX picks its kernels for the chip as it runs, so there is one program for an M1 and an M5. What differs for the program is
the type it computes in, [dtype]: an M1 or M2 has no bfloat16 in its GPU, and float16 is faster there, but a Gemma's values
don't fit in it ([_kind_of_float]).
"""
import json
import time
from contextlib import contextmanager
from pathlib import Path

#: The most tokens one run reads: a longer prompt is read in parts. More is no faster, and takes more memory
AT_ONCE = 512

#: ExecuTorch's numbers of the types a cache is kept in
_CODES = {"bf16": 15, "fp16": 5}

#: Their values grow past float16's 65,504 between layers: NaN, or an answer of one word again and again
_WIDE = ("gemma",)

#: How many weights share a scale. In 8 bits ExecuTorch gives a row one, which is less exact, and MLX is no faster for it
GROUP = 64


def available() -> dict:
    """Whether this environment can export for MLX and this Mac run it, and why not"""
    import platform
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return {"ok": False, "why": f"MLX runs on a Mac with Apple silicon, not on {platform.system()} {platform.machine()}"}
    try:
        from executorch.backends.mlx import MLXPartitioner  # noqa: F401
        from executorch.version import __version__
    except ImportError as e:
        return {"ok": False, "why": f"this environment's ExecuTorch has no MLX backend ({e})"}
    return {"ok": True, "executorch": __version__}


def _kind_of_float(model_type: str, asked: str | None) -> str:
    """The type to compute in: [asked], unless a model of its kind has values float16 can't hold"""
    wide = any(w in model_type for w in _WIDE)
    if asked not in (None, *_CODES):
        raise ValueError(f"MLX computes in {' or '.join(_CODES)}, not in {asked}")
    return "bf16" if wide or asked is None else asked


def export(source: str, output: str, max_seq_len: int = 1024, qlinear: str = "8w", dtype: str | None = None) -> dict:
    """[source] (a snapshot, or what llm.unpack made of a .gguf) as [output], a .pte for MLX, in a process of its own"""
    from amieconv import llm
    can = available()
    if not can["ok"]:
        raise RuntimeError(can["why"])
    return llm._alone("export_mlx", Path(output), source=source, output=output, max_seq_len=max_seq_len, qlinear=qlinear, dtype=dtype)


def _loaded(source: str, qlinear: str, dtype):
    """The model, its matrices quantized as each layer is read: one layer at a time is in float32 beside the quantized rest"""
    import torch
    from executorch.extension.llm.export.quantize import quantize_model_
    from transformers import AutoConfig
    from amieconv import llm

    config = AutoConfig.from_pretrained(source)
    model = llm._still(llm._empty(source, config, attn_implementation="mlx_offgraph"))
    stream = llm._Streamed(source, model)
    name, layers = stream.layers()

    def settle(module):
        # What isn't quantized (norms, biases); the rotary frequencies stay in float32, they are buffers
        for part in module.modules():
            for n, p in list(part.named_parameters(recurse=False)):
                if type(p.data) is torch.Tensor and p.device.type != "meta" and p.is_floating_point():
                    setattr(part, n, torch.nn.Parameter(p.data.to(dtype), requires_grad=False))

    def quantize(module, linear, embedding=None, tied=False):
        quantize_model_(module, qlinear_config=linear, qlinear_group_size=_group(module), qembedding_config=embedding,
                        qembedding_group_size=_group(module) if embedding else None, tie_word_embeddings=tied)

    def _group(module):
        # Groups must fill a row
        rows = [m.weight.shape[-1] for m in module.modules() if isinstance(m, (torch.nn.Linear, torch.nn.Embedding))]
        return next((g for g in (GROUP, 32) if all(r % g == 0 for r in rows)), 0)

    for i, layer in enumerate(layers):
        stream.load(f"{name}.{i}.", layer)
        layer.to(dtype)
        quantize(layer, qlinear)
        settle(layer)
    parent_name, _, attr = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, attr, torch.nn.ModuleList())
    stream.load("", model)
    stream.check_loaded()
    settle(model)
    # The head decides between words whose scores are close: never in 4 bits (llm._of_head)
    quantize(model, "8w", "8w", bool(getattr(config, "tie_word_embeddings", False)))
    setattr(parent, attr, layers)
    for part in model.modules():
        if getattr(part, "dtype", None) is torch.float32:
            part.dtype = dtype
    return model.eval()


@contextmanager
def _fused_rotation(model):
    """While in it, [model] turns its queries and keys by MLX's own operator, one for what are ten otherwise, where it does so as
    Llama does; any other kind is left as it is written. Gives what sets the position its next run starts at, None when left"""
    import inspect
    import sys

    import torch
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as plain

    written = sys.modules[type(model).__module__]
    body = getattr(written, "apply_rotary_pos_emb", None)
    rotary = [m for n, m in model.named_modules() if n.rsplit(".", 1)[-1] == "rotary_emb"]
    kinds = {}
    if body is not None and len(rotary) == 1 and inspect.getsource(body) == inspect.getsource(plain):
        for name, values in rotary[0].named_buffers(recurse=False):
            if name.endswith("inv_freq") and "original" not in name:
                kind = name.removesuffix("inv_freq").rstrip("_")
                turned = getattr(rotary[0], f"{kind}_attention_scaling" if kind else "attention_scaling", None)
                if turned != 1:
                    kinds = {}
                    break
                kinds[kind] = values
    if not kinds or not (values.ndim == 1 for values in kinds.values()):
        yield None
        return
    for kind, values in kinds.items():
        model.register_buffer(f"wavelengths_{kind}", 1.0 / values.float(), persistent=False)
    start = []

    def which(x, position_ids, layer_type=None):
        # In the place of the cosines and sines, which nothing computes any more
        kind = layer_type or ""
        return getattr(model, f"wavelengths_{kind}"), position_ids

    def turn(q, k, wavelengths, _, unsqueeze_dim=1):
        return tuple(torch.ops.mlx.rope(x, x.shape[-1], start[-1], False, 500000.0, 1.0, wavelengths) for x in (q, k))

    saved = rotary[0].forward
    rotary[0].forward, written.apply_rotary_pos_emb = which, turn
    try:
        yield start
    finally:
        rotary[0].forward, written.apply_rotary_pos_emb = saved, body


def _export_mlx(source: str, output: str, max_seq_len: int, qlinear: str, dtype: str | None) -> dict:
    import torch
    from executorch.backends.mlx import MLXPartitioner
    from executorch.backends.mlx.llm.cache import resolve_hf_cache_layout
    from executorch.backends.mlx.llm.hf_attention import register_mlx_offgraph_attention
    from executorch.backends.mlx.passes import get_default_passes
    from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, to_edge_transform_and_lower
    from executorch.exir.passes import MemoryPlanningPass
    from executorch.extension.llm.export.model_metadata import write_cache_geometry, write_max_context_len, write_max_seq_len, write_vocab_size

    started = time.time()
    said = json.loads((Path(source) / "config.json").read_text())
    kind = str(said.get("model_type", ""))
    dtype = _kind_of_float(kind, dtype)
    register_mlx_offgraph_attention()
    model = _loaded(source, qlinear, {"bf16": torch.bfloat16, "fp16": torch.float16}[dtype])
    config = model.config.get_text_config()
    types, heads, sizes = resolve_hf_cache_layout(model.config)
    window = getattr(config, "sliding_window", None) or 0
    windows = [window if t == "sliding_attention" else 0 for t in types]
    at_once = min(AT_ONCE, max_seq_len)

    with _fused_rotation(model) as start, torch.no_grad():
        class Steps(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = model

            def forward(self, input_ids, cache_position):
                if start is not None:
                    first = cache_position[0].item()
                    torch._check(first >= 0)
                    start.append(first)
                return self.model(input_ids=input_ids, position_ids=cache_position.unsqueeze(0), use_cache=False,
                                  past_key_values=None, logits_to_keep=1).logits.to(torch.float32)

        count = torch.export.Dim("tokens", max=at_once)
        program = torch.export.export(Steps(), (torch.zeros((1, 3), dtype=torch.long), torch.arange(3)),
                                      dynamic_shapes=({1: count}, {0: count}), strict=False)
    lowered = to_edge_transform_and_lower(
        {"forward": program}, transform_passes=get_default_passes(), partitioner=[MLXPartitioner()],
        compile_config=EdgeCompileConfig(_check_ir_validity=False, _skip_dim_order=True),
        constant_methods={**write_max_seq_len(at_once), **write_max_context_len(max_seq_len), **write_vocab_size(config.vocab_size),
                          **write_cache_geometry(heads, sizes, windows), "get_kv_dtype": _CODES[dtype]})
    del program
    # What MLX doesn't have would need ExecuTorch's CPU kernels, which the runtime for it is without
    left = sorted({str(n.target) for n in lowered.exported_program().graph.nodes
                   if n.op == "call_function" and "executorch_call_delegate" not in str(n.target) and "getitem" not in str(n.target)})
    if left:
        raise ValueError(f"MLX has no {', '.join(left)}, which this {kind} needs")
    made = lowered.to_executorch(config=ExecutorchBackendConfig(
        extract_delegate_segments=True, memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False)))
    out = Path(output)
    part = out.with_name(f".{out.name}.part")
    with open(part, "wb") as f:
        made.write_to_file(f)
    part.replace(out)
    return {"pte": str(out), "ptd": [], "max_seq_len": max_seq_len, "qlinear": qlinear, "dtype": dtype,
            "fused_rotation": start is not None, "seconds": round(time.time() - started, 1)}
