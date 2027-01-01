"""Hugging Face causal language models -> ExecuTorch, in llm2pte's environment (optimum-executorch).

An ONNX Runtime GenAI build (4-bit MatMulNBits, GroupQueryAttention and the other com.microsoft operators, its KV
cache as 56 inputs) has no route through torch.export, so a language model is exported from its original weights:
the Hugging Face repo it was built from. The program keeps its KV cache inside itself (a mutable buffer, which
ExecuTorch keeps between runs of one loaded method), its linear layers are int8-activation / int4-weight groups lowered
to XNNPACK, its embeddings int8. With [fast] (the default) attention and the cache update are ExecuTorch's LLM kernels
(custom_sdpa, update_cache), which read only the positions filled so far, and the runtime must be built with them
(runtime/CMakeLists.txt: EXECUTORCH_BUILD_KERNELS_LLM, EXECUTORCH_BUILD_KERNELS_QUANTIZED); without, only standard
operators, five times slower on a 0.6B model.

A .gguf (llama.cpp's file) goes in by [unpack], which writes it as such a snapshot (ggufs.py); [export] to a .pt2 and [lower]
from it to a .pte are the same export in two steps, with the ExportedProgram kept between.

Its method `forward(input_ids [1, n], cache_position [n])` reads n tokens at those positions and answers logits.
`reference` answers the original model's logits in float32 for the check, which belongs to the caller.

Neither loads the whole model at once ([streamed]): the model is built empty (its weights on the meta device), and the
weights are read from the snapshot's safetensors shards one decoder layer at a time, in float32 as before. The export
quantizes each layer as soon as it is read, so only one layer is ever in full precision beside the quantized rest (a
model takes about 1 byte a parameter, not 4), and a big matrix (the embeddings, the head) a few thousand rows at a time
([_chunked_quantization]: the same numbers, a chunk's temporaries); the reference reads each layer's weights just before the layer runs and
lets them go after. The export is traced with no weights at all ([_Fake]); the lowering to XNNPACK has them on disk, and
writes them to .ptd files, which the runtime maps rather than reads ([paged]).
"""

import os
import shutil
import time
from pathlib import Path


def download(repo: str, revision: str | None = None) -> dict:
    """The repo's files that make the model (weights, config, tokenizer) in the Hugging Face cache; its commit."""
    from huggingface_hub import snapshot_download, model_info

    sha = model_info(repo, revision=revision).sha
    path = snapshot_download(repo, revision=sha, allow_patterns=[
        "*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.tiktoken",
    ])
    return {"path": path, "revision": sha}


def _shards(source: str) -> dict:
    """Each tensor's name in the snapshot's safetensors, to the shard file that holds it."""
    import json
    folder = Path(source)
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        return {name: str(folder / file) for name, file in json.loads(index.read_text())["weight_map"].items()}
    from safetensors import safe_open
    names = {}
    for file in sorted(folder.glob("*.safetensors")):
        with safe_open(str(file), framework="pt") as f:
            names.update({name: str(file) for name in f.keys()})
    return names


class _Streamed:
    """[model] built empty and its weights read from [source]'s shards when asked, in float32: [load] a module's own,
    [unload] them back to the meta device. A tied output head is tied again to the embeddings it shares."""

    def __init__(self, source: str, model):
        self.model = model
        self.shards = _shards(source)

    def _key(self, name: str) -> str:
        if name in self.shards:
            return name
        for other in ("model." + name, name.removeprefix("model.")):
            if other in self.shards:
                return other
        raise KeyError(f"{name} is in no shard of the snapshot")

    def load(self, prefix: str, module) -> None:
        import torch
        from accelerate.utils import set_module_tensor_to_device
        from safetensors import safe_open
        names = [prefix + n for n, p in module.named_parameters(recurse=True) if p.device.type == "meta"]
        names += [prefix + n for n, b in module.named_buffers(recurse=True) if b.device.type == "meta"]
        by_file = {}
        for name in names:
            if self._tied(name):
                continue
            by_file.setdefault(self.shards[self._key(name)], []).append(name)
        for file, wanted in by_file.items():
            with safe_open(file, framework="pt") as f:
                for name in wanted:
                    set_module_tensor_to_device(self.model, name, "cpu", value=f.get_tensor(self._key(name)).to(torch.float32))
        self.tie()

    def unload(self, prefix: str, module) -> None:
        from accelerate.utils import set_module_tensor_to_device
        for n, _ in list(module.named_parameters(recurse=True)):
            set_module_tensor_to_device(self.model, prefix + n, "meta")

    def _tied(self, name: str) -> bool:
        head = self.model.get_output_embeddings()
        return (getattr(self.model.config, "tie_word_embeddings", False) and head is not None
                and name.endswith("weight") and self.model.get_submodule(name.rsplit(".", 1)[0]) is head
                and not any(k in self.shards for k in (name, "model." + name)))

    def tie(self) -> None:
        head, embed = self.model.get_output_embeddings(), self.model.get_input_embeddings()
        if (getattr(self.model.config, "tie_word_embeddings", False) and head is not None and embed is not None
                and head.weight.device.type == "meta" and embed.weight.device.type != "meta"):
            head.weight = embed.weight

    def layers(self):
        """The decoder layers: the longest ModuleList of the model that is in no other (a layer's experts), with its name"""
        import torch
        lists = []
        for n, m in self.model.named_modules():
            if isinstance(m, torch.nn.ModuleList) and not any(n.startswith(f"{outer}.") for outer, _ in lists):
                lists.append((n, m))
        if not lists:
            raise ValueError("the model has no list of layers to stream")
        return max(lists, key=lambda nm: len(nm[1]))

    def check_loaded(self) -> None:
        left = [n for n, p in self.model.named_parameters() if p.device.type == "meta"]
        if left:
            raise ValueError(f"{len(left)} weights were in no shard: {left[:3]}")


def _empty(source: str, config, **kwargs):
    """[source]'s model, built with every weight on the meta device (its buffers real: rotary frequencies)."""
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoModelForCausalLM
    from . import layers
    with init_empty_weights(include_buffers=False):
        return layers.put_in(AutoModelForCausalLM.from_config(config, dtype=torch.float32, **kwargs))


def _still(model):
    """[model] with Phi 3's rotary frequencies as they are made, those of its short texts: transformers picks them anew in
    every run, by the largest position it is given, a look at the values that torch.export refuses. [_export] sees to it that
    the program keeps no more tokens than they are for."""
    for module in model.modules():
        if getattr(module, "rope_type", None) == "longrope":
            module.rope_type = "default"
    return model


#: What [delicate] reads: short texts of different kinds, for a model may have its extreme values in some only
PROBES = ("The capital of France is", "In 1969, 2 men walked on the", "def add(a, b):\n    return a +", "1234567 $%& 3.14159", "Hello \U0001f44b na\u00efve \u4f60\u597d \u0645\u0631\u062d\u0628\u0627",
          "Once upon a time, there was a little girl named", "- one\n- two\n\n  \"quoted\"\tand (so) on;")
#: How far a layer's output may move, of its own length, when what its matrices read is rounded: 0.01 to 0.1 is usual, SmolLM2
#: 1.7B's eighth layer moves by 11. And of one matrix alone, in a layer past it
MOVED, MOVED_BY_ONE = 0.2, 0.1


def _rounded(x):
    """[x] as XNNPACK reads it for a matrix of "8da" weights: each token's values in 256 steps from its smallest to its largest"""
    low, high = x.amin(-1, keepdim=True).clamp(max=0), x.amax(-1, keepdim=True).clamp(min=0)
    step = ((high - low) / 255).clamp(min=1e-9)
    zero = (-128 - low / step).round().clamp(-128, 127)
    return (((x / step).round() + zero).clamp(-128, 127) - zero) * step


def _delicate(source: str) -> dict:
    """The matrices of [source] that must not have their inputs rounded to 8 bits, and how far each decoder layer moves when
    they are. Some models make a value thousands of times the others in one layer (a "massive activation"); in 256 steps up to it
    the others are lost, and with them the text. Every other matrix takes the rounding, for the speed and the memory.
    One pass over [PROBES], a layer's weights in memory at a time."""
    import torch
    from transformers import AutoConfig, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(source)
    texts = [ids for t in PROBES if (ids := tokenizer(t)["input_ids"][:64])]
    # Filled up on the right: a decoder's tokens don't see what comes after them
    longest = max(map(len, texts))
    ids = torch.tensor([t + [t[-1]] * (longest - len(t)) for t in texts])
    real = torch.tensor([[True] * len(t) + [False] * (longest - len(t)) for t in texts])
    model = _still(_empty(source, AutoConfig.from_pretrained(source)))
    stream = _Streamed(source, model)
    name, layers = stream.layers()
    moved, exact, busy = [], [], []

    def first(out):
        return out[0] if isinstance(out, tuple) else out

    def watch(layer, args, kwargs, out, prefix):
        if busy:
            return
        busy.append(prefix)
        matrices = {n: m for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
        want = first(out)

        def move(names) -> float:
            hooks = [matrices[n].register_forward_pre_hook(lambda m, a: (_rounded(a[0]), *a[1:])) for n in names]
            try:
                got = first(layer(*args, **kwargs))
            finally:
                for h in hooks:
                    h.remove()
            return float(((got - want).norm(dim=-1) / want.norm(dim=-1).clamp(min=1e-9))[real].max())
        whole = move(matrices)
        moved.append(round(whole, 4))
        if whole > MOVED:
            exact.extend(prefix + n for n in matrices if move([n]) > MOVED_BY_ONE)
        busy.clear()
        stream.unload(prefix, layer)

    for i, layer in enumerate(layers):
        prefix = f"{name}.{i}."
        layer.register_forward_pre_hook(lambda m, args, p=prefix: None if busy else stream.load(p, m))
        layer.register_forward_hook(lambda m, args, kwargs, out, p=prefix: watch(m, args, kwargs, out, p), with_kwargs=True)
    _around(model, stream, name, layers)
    model.eval()
    with torch.no_grad():
        model(ids, use_cache=False)
    return {"exact": exact, "moved": moved}


def _around(model, stream, name: str, layers) -> None:
    """Everything of [model] but its layers, read"""
    import torch
    parent_name, _, attr = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, attr, torch.nn.ModuleList())
    stream.load("", model)
    setattr(parent, attr, layers)


class _put_aside:
    """While in it, [names] of [model] are out of it, so that what quantizes its matrices leaves them as they are"""

    def __init__(self, model, names):
        self.model, self.names, self.held = model, list(names), []

    def __enter__(self):
        import torch
        for name in self.names:
            path, _, attr = name.rpartition(".")
            parent = self.model.get_submodule(path)
            self.held.append((parent, attr, getattr(parent, attr)))
            setattr(parent, attr, torch.nn.Identity())
        return self

    def __exit__(self, *exc):
        for parent, attr, module in self.held:
            setattr(parent, attr, module)
        return False


#: A matrix of more values than this is quantized a few rows at a time ([_chunked_quantization])
CHUNKED_ABOVE = 16 * 1024 * 1024
CHUNK_ROWS = 4096


class _chunked_quantization:
    """While in it, torchao quantizes a big matrix (an embedding table, an output head: 151,936 rows for Qwen) a few
    thousand rows at a time. Its scales come from a block of one row (per row, or groups along a row), so the rows are
    independent and the result is the same to the bit; the float32 temporaries its scale search makes (several times the
    matrix, gigabytes for a 1.5B model's head) are a chunk's, not the whole matrix's."""

    def __enter__(self):
        import torch
        from torchao.quantization.quantize_.workflows.intx.intx_unpacked_to_int8_tensor import IntxUnpackedToInt8Tensor
        self.cls = IntxUnpackedToInt8Tensor
        self.saved = IntxUnpackedToInt8Tensor.__dict__["from_hp"]
        whole = self.saved.__func__

        def from_hp(cls, hp_tensor, block_size, target_dtype, **kwargs):
            if hp_tensor.dim() != 2 or block_size[0] != 1 or hp_tensor.numel() <= CHUNKED_ABOVE:
                return whole(cls, hp_tensor, block_size, target_dtype, **kwargs)
            parts = [whole(cls, hp_tensor[i:i + CHUNK_ROWS], block_size, target_dtype, **kwargs)
                     for i in range(0, hp_tensor.shape[0], CHUNK_ROWS)]
            first = parts[0]
            return cls(
                qdata=torch.cat([q.qdata for q in parts]),
                scale=torch.cat([q.scale for q in parts]),
                zero_point=torch.cat([q.zero_point for q in parts]),
                target_dtype=first.target_dtype, block_size=first.block_size, dtype=first.dtype,
                activation_quantization=first.activation_quantization,
            )

        IntxUnpackedToInt8Tensor.from_hp = classmethod(from_hp)
        return self

    def __exit__(self, *exc):
        self.cls.from_hp = self.saved
        return False


def _of_head(qlinear: str | None) -> str | None:
    """How the output head is quantized when the other matrices are in [qlinear]: never in 4 bits, for it decides between
    words whose scores are close (in 4 bits, all else exact, Phi 4 mini says another next word on five texts of eight)"""
    return "8da8w" if qlinear == "8da4w" else qlinear


def _head_of(model) -> str | None:
    """The path of [model]'s output head when it is a matrix of its own to quantize"""
    import torch
    head = model.get_output_embeddings()
    return _path_of(model, head) if isinstance(head, torch.nn.Linear) else None


def _streamed_loader(qlinear: str | None, qembedding: str | None, exact=()):
    """What stands in for AutoModelForCausalLM.from_pretrained in optimum's causal_lm task: the model built empty, each
    decoder layer read and quantized at once, then the embeddings, the norms and the head read and quantized."""
    import torch
    from optimum.exporters.executorch.quantization import quantize_model_

    class Loader:
        @staticmethod
        def from_pretrained(source, device_map=None, dtype=None, config=None, attn_implementation=None, generation_config=None, **_):
            model = _still(_empty(source, config, attn_implementation=attn_implementation))
            if generation_config is not None:
                model.generation_config = generation_config
            stream = _Streamed(source, model)
            name, layers = stream.layers()
            for i, layer in enumerate(layers):
                stream.load(f"{name}.{i}.", layer)
                with _chunked_quantization(), _put_aside(model, [n for n in exact if n.startswith(f"{name}.{i}.")]):
                    quantize_model_(layer, qlinear_config=qlinear)
            # The rest (embeddings, norms, head) without the layers, so they aren't quantized twice
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, torch.nn.ModuleList())
            stream.load("", model)
            stream.check_loaded()
            # Of matrices only the head is left
            with _chunked_quantization():
                quantize_model_(model, qlinear_config=_of_head(qlinear), qembedding_config=qembedding)
            setattr(parent, attr, layers)
            model.eval()
            return model
    return Loader


class _fake_inner_tensors:
    """While in it, torchao's unwrap_tensor_subclass takes a fake tensor inside a quantized one for the plain tensor it
    stands for: its check is `type(val) is torch.Tensor`, which a FakeTensor is not, and it then asks it for the inner
    tensors only a subclass has"""

    def __enter__(self):
        import torch
        from torchao.utils import UnwrapTensorSubclass
        self.cls = UnwrapTensorSubclass
        self.saved = UnwrapTensorSubclass.right_inverse

        def right_inverse(module, tensor):
            rebuild_stack, plain_tensors, todo = [], [], [tensor]
            while todo:
                obj = todo.pop()
                inner_tensors, metadata = obj.__tensor_flatten__()
                rebuild_stack.append((type(obj), metadata, inner_tensors))
                for attr_name in inner_tensors:
                    val = getattr(obj, attr_name)
                    (todo if hasattr(val, "__tensor_flatten__") else plain_tensors).append(val)
            module.rebuild_stack = rebuild_stack
            return plain_tensors

        UnwrapTensorSubclass.right_inverse = right_inverse
        return self

    def __exit__(self, *exc):
        self.cls.right_inverse = self.saved
        return False


class _Fake:
    """The model of a fake trace ([fake] in [export]): built and quantized with no weights at all, every parameter a
    fake tensor (shapes and types, no data), so that torch.export traces it without copying a byte; strict Dynamo
    copies real quantized weights as it traces (1,366 aten::clone calls, 1.4 GB for Qwen2.5-0.5B). The real weights
    go into the exported program before it is lowered ([materialize]): read from the shards and quantized one module
    at a time, by the same calls, so the program is the one the real model gives."""

    def __init__(self):
        self.model = None
        self.source = None
        self.qlinear = None
        self.qembedding = None
        self.exact = ()
        self.head = None

    def loader(self, qlinear: str | None, qembedding: str | None, exact=()):
        import torch
        from optimum.exporters.executorch.quantization import quantize_model_
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        fake = self
        fake.qlinear, fake.qembedding, fake.exact = qlinear, qembedding, tuple(exact)

        class Loader:
            @staticmethod
            def from_pretrained(source, device_map=None, dtype=None, config=None, attn_implementation=None, generation_config=None, **_):
                model = _still(_empty(source, config, attn_implementation=attn_implementation))
                if generation_config is not None:
                    model.generation_config = generation_config
                # The mode torch.export takes over when it finds fake parameters: its shape env tracks fakes
                mode = FakeTensorMode(shape_env=ShapeEnv(tracked_fakes=[]), allow_non_fake_inputs=True, export=True)
                with mode:
                    for module in model.modules():
                        for name, p in list(module.named_parameters(recurse=False)):
                            if p.device.type == "meta":
                                setattr(module, name, torch.nn.Parameter(torch.empty(p.shape, dtype=torch.float32), requires_grad=False))
                    _Streamed(source, model).tie()
                    if getattr(model.config, "tie_word_embeddings", False):
                        head, embed = model.get_output_embeddings(), model.get_input_embeddings()
                        if head is not None and embed is not None:
                            head.weight = embed.weight
                    # hqq searches its scales in the data, which a fake tensor has none of; affine gives the same
                    # shapes and types, and the values are the real quantization's anyway ([materialize])
                    fake.head = _head_of(model)
                    head = torch.nn.Sequential()
                    if fake.head:
                        head.add_module("m", model.get_submodule(fake.head))
                    with _fake_inner_tensors():
                        with _put_aside(model, [*fake.exact, *([fake.head] if fake.head else [])]):
                            quantize_model_(model, qlinear_config=qlinear, qembedding_config=qembedding, qparams_algorithm="affine")
                        if fake.head and qlinear:
                            quantize_model_(head, qlinear_config=_of_head(qlinear), qparams_algorithm="affine")
                model.eval()
                fake.model, fake.source = model, source
                return model
        return Loader

    def materialize(self, program, keep=lambda value: value) -> int:
        """[program]'s fake weights replaced by real ones, a module at a time, each as [keep] gives it back (paged.Pages.tensor);
        how many tensors were replaced"""
        import gc
        import torch
        from torch._subclasses.fake_tensor import is_fake
        stream = _Streamed(self.source, self.model)
        names = {n for n, _ in self.model.named_parameters(remove_duplicate=False)}
        wanted = {}  # module path -> [(store, key, local name)]
        for store in (program.state_dict, program.constants):
            for key, value in store.items():
                if not isinstance(value, torch.Tensor) or not is_fake(value):
                    continue
                name = key
                while name not in names and "." in name:
                    name = name.split(".", 1)[1]
                if name not in names:
                    raise ValueError(f"the program's {key} is no weight of the model")
                path, local = (name.split(".parametrizations.", 1)[0], "parametrizations." + name.split(".parametrizations.", 1)[1]) \
                    if ".parametrizations." in name else name.rsplit(".", 1)
                wanted.setdefault(path, []).append((store, key, local))
        done = collected = 0
        for path, places in wanted.items():
            real = self._real(stream, path)
            for store, key, local in places:
                value = real[local]
                old = store[key]
                if tuple(old.shape) != tuple(value.shape) or old.dtype != value.dtype:
                    raise ValueError(f"{key}: the real weight is {tuple(value.shape)} {value.dtype}, the traced one {tuple(old.shape)} {old.dtype}")
                value = keep(value)
                store[key] = torch.nn.Parameter(value, requires_grad=False) if isinstance(old, torch.nn.Parameter) else value
                done += 1
            del real
            if done - collected > 200:  # each walks the whole program, a third of a second
                collected = done
                gc.collect()
        return done

    def _real(self, stream: "_Streamed", path: str) -> dict:
        """The module at [path] built on its own with its real weights, quantized as the model's was: its tensors by name"""
        import torch
        from optimum.exporters.executorch.quantization import quantize_model_
        from safetensors import safe_open
        module = self.model.get_submodule(path)
        head = self.model.get_output_embeddings()
        embed = self.model.get_input_embeddings()

        def weight(name: str) -> torch.Tensor:
            try:
                key = stream._key(f"{path}.{name}")
            except KeyError:
                # A tied head is the embeddings' weight
                if module is head and name == "weight" and embed is not None:
                    key = stream._key(f"{_path_of(self.model, embed)}.weight")
                else:
                    raise
            with safe_open(stream.shards[key], framework="pt") as f:
                return f.get_tensor(key).to(torch.float32)

        if path in self.exact:
            return {n: weight(n) for n, _ in module.named_parameters(recurse=False)}
        if isinstance(module, torch.nn.Linear):
            alone = torch.nn.Linear(module.in_features, module.out_features, bias=module.bias is not None, device="meta")
            config = dict(qlinear_config=_of_head(self.qlinear) if path == self.head else self.qlinear)
        elif isinstance(module, torch.nn.Embedding):
            alone = torch.nn.Embedding(module.num_embeddings, module.embedding_dim, device="meta")
            config = dict(qembedding_config=self.qembedding)
        else:
            return {n: weight(n) for n, _ in module.named_parameters(recurse=False)}
        alone.weight = torch.nn.Parameter(weight("weight"), requires_grad=False)
        if isinstance(alone, torch.nn.Linear) and alone.bias is not None:
            alone.bias = torch.nn.Parameter(weight("bias"), requires_grad=False)
        holder = torch.nn.Sequential()
        holder.add_module("m", alone)
        with _chunked_quantization():
            quantize_model_(holder, **config)
        return {n: p.detach() for n, p in holder.m.named_parameters()}


def _path_of(model, module) -> str:
    return next(n for n, m in model.named_modules() if m is module)


def _alone(step: str, beside: Path, **args) -> dict:
    """[step] of this module in a process of its own (this Python, `-c`, its arguments and answer as JSON files beside
    [beside]): what it held (torch keeps what it freed) goes back to the system when it ends, so the next step starts
    from nothing and the peak is the largest of them, not their sum."""
    import json
    import subprocess
    import sys
    beside.parent.mkdir(parents=True, exist_ok=True)
    asked, answered = beside.with_name(f".{beside.stem}.{step}-args.json"), beside.with_name(f".{beside.stem}.{step}-answer.json")
    asked.write_text(json.dumps(args))
    answered.unlink(missing_ok=True)
    home = str(Path(__file__).resolve().parent.parent)
    code = (
        "import json, sys, traceback\n"
        f"sys.path.insert(0, {home!r})\n"
        "from amieconv import llm\n"
        f"asked, answered = {str(asked)!r}, {str(answered)!r}\n"
        "try:\n"
        f"    answer = {{'ok': llm._{step}(**json.load(open(asked)))}}\n"
        "except BaseException as e:\n"
        "    answer = {'failed': f'{type(e).__name__}: {e}', 'trace': traceback.format_exc(limit=8)}\n"
        "json.dump(answer, open(answered, 'w'))\n"
    )
    try:
        # flatc, which ExecuTorch runs by its name, is beside this Python
        path = os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", os.defpath)])
        done = subprocess.run([sys.executable, "-I", "-c", code], env={**os.environ, "PATH": path})
        if not answered.is_file():
            raise RuntimeError(f"the {step}'s process ended without an answer (exit code {done.returncode}: killed or crashed)")
        answer = json.loads(answered.read_text())
    finally:
        asked.unlink(missing_ok=True)
        answered.unlink(missing_ok=True)
    if "ok" not in answer:
        raise RuntimeError(f"the {step} failed: {answer['failed']}\n{answer.get('trace', '')}")
    return answer["ok"]


def export(source: str, output: str, max_seq_len: int = 1024, qlinear: str | None = "8da4w", fast: bool = True,
           streamed: bool = True, fake: bool = True) -> dict:
    """[source] (a downloaded snapshot) as [output]: a .pte, what it says of itself and the files it wrote; or, named
    .pt2, the ExportedProgram it is lowered from, which [lower] takes on. Streamed, each step in a process of its own
    ([_alone]) with the weights on disk ([paged]): a .pte goes by a .pt2 beside it, removed once it is lowered.
    With inputs rounded to 8 bits ("8da…"), the matrices that can't bear it are found first and left as they are ([_delicate])."""
    exact = _alone("delicate", Path(output), source=source)["exact"] if (qlinear or "").startswith("8da") else []
    args = dict(source=source, output=output, max_seq_len=max_seq_len, qlinear=qlinear, fast=fast, streamed=streamed, fake=fake, exact=exact)
    if not streamed:
        return _export(**{**args, "fake": False})
    out = Path(output)
    if out.suffix == ".pt2":
        return _alone("export", out, **args)
    program = out.with_name(f".{out.stem}.export.pt2")
    try:
        said = _alone("export", program, **{**args, "output": str(program)})
        made = lower(str(program), output)
    finally:
        program.unlink(missing_ok=True)
    said.pop("pt2")
    return {**said, **made, "seconds": round(said["seconds"] + made["seconds"], 1)}


def export_plain(source: str, output: str, tokens: int) -> dict:
    """[source] as the ExportedProgram [output] of standard operators alone, in float32, for the runtimes that have none of
    ExecuTorch's kernels (CoreML, AOTInductor): forward(input_ids [1, tokens], position_ids [1, tokens]) -> logits [1, 1, vocabulary]
    after the last token, which is the one of the highest position: a shorter text is filled up with zeros in both. There is no
    cache, each run reads all of it."""
    return _alone("export_plain", Path(output), source=source, output=output, tokens=tokens)


def _export_plain(source: str, output: str, tokens: int) -> dict:
    import inspect
    import json
    import time

    import torch
    from transformers import AutoModelForCausalLM

    started = time.time()
    model = _still(AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32, attn_implementation="sdpa")).eval()
    picks = "logits_to_keep" in inspect.signature(model.forward).parameters

    class Plain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, input_ids, position_ids):
            last = position_ids.argmax(-1)
            if picks:
                return self.model(input_ids=input_ids, position_ids=position_ids, use_cache=False, logits_to_keep=last).logits
            return self.model(input_ids=input_ids, position_ids=position_ids, use_cache=False).logits.index_select(1, last)

    ids = torch.arange(tokens)[None] % 7 + 1
    positions = torch.arange(tokens)[None]
    with torch.no_grad():
        plain = Plain()
        program = torch.export.export(plain, (ids, positions))
        shape = list(plain(ids, positions).shape)
    meta = {"inputs": [{"name": n, "dtype": "int64", "shape": [1, tokens]} for n in ("input_ids", "position_ids")],
            "outputs": [{"name": "logits", "dtype": "float32", "shape": shape}], "dtype": "float32"}
    torch.export.save(program, output, extra_files={"model_meta.json": json.dumps(meta)})
    return {"pt2": output, "seconds": round(time.time() - started, 1)}


def unpack(source: str, folder: str) -> dict:
    """[source], a .gguf, as the snapshot [export] and [reference] take ([ggufs]), in a process of its own"""
    return _alone("unpack", Path(folder), source=source, folder=folder)


def _unpack(source: str, folder: str) -> dict:
    from amieconv import ggufs
    return ggufs.unpack(source, folder)


def unpack_pictures(source: str, projector: str, folder: str) -> dict:
    """The .gguf [source] and its [projector] as the snapshot of a model that reads pictures ([pictures]), in a process of its own"""
    return _alone("unpack_pictures", Path(folder), source=source, projector=projector, folder=folder)


def _unpack_pictures(source: str, projector: str, folder: str) -> dict:
    from amieconv import pictures
    return pictures.unpack(source, projector, folder)


def export_pictures(source: str, output: str, max_seq_len: int = 2048, qlinear: str = "8da8w") -> dict:
    """[source], a snapshot of [unpack_pictures], as [output], a .pte, in a process of its own"""
    return _alone("export_pictures", Path(output), source=source, output=output, max_seq_len=max_seq_len, qlinear=qlinear)


def _export_pictures(source: str, output: str, max_seq_len: int, qlinear: str) -> dict:
    from amieconv import pictures
    return pictures.export(source, output, max_seq_len, qlinear)


def reference_pictures(source: str, text: str, pixels: str) -> dict:
    """What the program of [source] is checked against ([pictures.reference]), in a process of its own"""
    return _alone("reference_pictures", Path(pixels), source=source, text=text, pixels=pixels)


def _reference_pictures(source: str, text: str, pixels: str) -> dict:
    from amieconv import pictures
    return pictures.reference(source, text, pixels)


def export_pair(source: str, output: str, max_seq_len: int = 512, qlinear: str = "8da8w") -> dict:
    """[source], a T5 of [unpack], as [output], a .pte of two methods with its weights beside it ([pairs]), in a process of its own"""
    return _alone("export_pair", Path(output), source=source, output=output, max_seq_len=max_seq_len, qlinear=qlinear)


def _export_pair(source: str, output: str, max_seq_len: int, qlinear: str) -> dict:
    from amieconv import pairs
    return pairs.export(source, output, max_seq_len, qlinear)


def _export_mlx(**args) -> dict:
    from amieconv import mlx
    return mlx._export_mlx(**args)


def reference_pair(source: str) -> dict:
    """What the program of [source] is checked against ([pairs.reference]), in a process of its own"""
    return _alone("reference_pair", Path(source), source=source)


def _reference_pair(source: str) -> dict:
    from amieconv import pairs
    return pairs.reference(source)


def lower(source: str, output: str) -> dict:
    """[source], a .pt2 of [export], as [output] (.pte, its weights beside it as .ptd), in a process of its own"""
    return _alone("lower", Path(output), source=source, output=output)


class _Saved(Exception):
    """Raised once the .pt2 is written, so that optimum doesn't go on to lower it"""


def _save(programs: dict, metadata: dict, output: Path) -> None:
    import json
    import torch
    program = next(iter(programs.values()))
    made = output.with_name(f".{output.name}.part.pt2")
    torch.export.save(program, str(made), extra_files={"constant_methods.json": json.dumps(metadata)})
    made.replace(output)


def _data(work: Path, out: Path) -> list:
    """The weights an export wrote apart in [work], moved beside [out] and named for it; a program finds them by key"""
    data = []
    for ptd in sorted(work.glob("*.ptd")):
        target = out.with_name(out.stem + ("" if not data else f".{len(data)}") + ".ptd")
        ptd.replace(target)
        data.append(str(target))
    return data


def _lower(source: str, output: str) -> dict:
    import json
    import torch
    # The operators a program names must be there to read it: ExecuTorch's LLM kernels and torchao's
    import executorch.extension.llm.custom_ops.custom_ops  # noqa: F401
    import torchao.quantization  # noqa: F401
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, to_edge_transform_and_lower
    from executorch.exir.passes import MemoryPlanningPass
    from optimum.executorch.passes.remove_padding_idx_embedding_pass import RemovePaddingIdxEmbeddingPass
    from amieconv.paged import outside, paged, sharded
    started = time.time()
    out = Path(output)
    work = out.parent / (".lower-" + out.stem)
    shutil.rmtree(work, ignore_errors=True)
    extra = {"constant_methods.json": ""}
    try:
        with paged(work / "pages"), sharded():
            program = torch.export.load(source, extra_files=extra)
            if not extra["constant_methods.json"]:
                raise ValueError(f"{Path(source).name} is no language model's ExportedProgram: it has no constant_methods.json")
            # As optimum's xnnpack recipe lowers it, its weights in .ptd files
            made = to_edge_transform_and_lower(
                {"forward": program}, partitioner=[XnnpackPartitioner()],
                compile_config=EdgeCompileConfig(_check_ir_validity=False, _skip_dim_order=True),
                constant_methods=json.loads(extra["constant_methods.json"]), transform_passes=[RemovePaddingIdxEmbeddingPass()],
            )
            del program
            made = made.to_executorch(config=ExecutorchBackendConfig(
                extract_delegate_segments=True, external_constants=outside, do_quant_fusion_and_const_prop=True,
                memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False)))
            part = out.with_name(f".{out.name}.part")
            with open(part, "wb") as f:
                made.write_to_file(f)
            part.replace(out)
            made.write_tensor_data_to_file(str(work))
        data = _data(work, out)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {"pte": str(out), "ptd": data, "seconds": round(time.time() - started, 1)}


def _said(source: str) -> dict:
    """The config of [source]"""
    import json
    config = Path(source) / "config.json"
    return json.loads(config.read_text()) if config.is_file() else {}


def _kind(source: str) -> str:
    """The model_type of the config of [source]"""
    return str(_said(source).get("model_type", ""))


def _export(source: str, output: str, max_seq_len: int, qlinear: str | None, fast: bool, streamed: bool, fake: bool = False, exact=()) -> dict:
    from optimum.exporters.executorch import main_export
    from optimum.exporters.executorch.tasks import causal_lm

    # GPT-2's attention isn't told the positions, which ExecuTorch's own kernels need: standard operators, slower
    fast = fast and _kind(source) != "gpt2"
    config = _said(source)
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    short = config.get("original_max_position_embeddings")
    if rope.get("rope_type") == "longrope" and short and max_seq_len > short:
        raise ValueError(f"a program of {max_seq_len} tokens; this model turns its positions otherwise past {short}: ask for no more")
    out = Path(output)
    work = out.parent / (".llm-" + out.stem)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    started = time.time()
    kwargs = {"max_seq_len": max_seq_len}
    if qlinear:
        kwargs["qlinear"] = qlinear
    if fast:
        # A Mamba has no attention for ExecuTorch's kernels to stand in for, and BLOOM's is its own; the recipe looks for them
        attends = (config.get("mamba") or {}).get("kind") != 1 and _kind(source) != "bloom"
        kwargs.update(use_custom_sdpa=attends, use_custom_kv_cache=attends, qembedding="8w")
    from optimum.exporters.executorch.recipes import xnnpack
    saved = (causal_lm.AutoModelForCausalLM, causal_lm.quantize_model_)
    saved_lower = xnnpack.to_edge_transform_and_lower
    try:
        if fake:
            # Traced with no weights; the real ones put in, a module at a time, just before the lowering
            tracer = _Fake()
            causal_lm.AutoModelForCausalLM = tracer.loader(qlinear, kwargs.get("qembedding"), exact)
            causal_lm.quantize_model_ = lambda *a, **k: None

            def lower(programs, *a, **k):
                for program in (programs.values() if isinstance(programs, dict) else [programs]):
                    tracer.materialize(program)
                return saved_lower(programs, *a, **k)
            xnnpack.to_edge_transform_and_lower = lower
        elif streamed:
            # Loaded and quantized a layer at a time, so optimum's own quantization after the load has nothing to do
            causal_lm.AutoModelForCausalLM = _streamed_loader(qlinear, kwargs.get("qembedding"), exact)
            causal_lm.quantize_model_ = lambda *a, **k: None
        if out.suffix == ".pt2":
            def save(programs, *a, constant_methods=None, **k):
                from amieconv.paged import paged
                with paged(work / "pages") as pages:
                    if fake:
                        for program in programs.values():
                            tracer.materialize(program, pages.tensor)
                    _save(programs, constant_methods, out)
                raise _Saved
            xnnpack.to_edge_transform_and_lower = save
        main_export(source, task="text-generation", recipe="xnnpack", output_dir=str(work), **kwargs)
    except _Saved:
        shutil.rmtree(work, ignore_errors=True)
        return {"pt2": str(out), "max_seq_len": max_seq_len, "qlinear": qlinear or "none", "fast": fast, "streamed": streamed,
                "fake": fake, "exact": list(exact), "seconds": round(time.time() - started, 1)}
    except BaseException:
        # A failed export (a full disk, a model it can't trace) leaves nothing behind
        shutil.rmtree(work, ignore_errors=True)
        raise
    finally:
        causal_lm.AutoModelForCausalLM, causal_lm.quantize_model_ = saved
        xnnpack.to_edge_transform_and_lower = saved_lower
    pte = next(work.glob("*.pte"))
    pte.replace(out)
    data = _data(work, out)
    shutil.rmtree(work, ignore_errors=True)
    return {"pte": str(out), "ptd": data, "max_seq_len": max_seq_len, "qlinear": qlinear or "none", "fast": fast,
            "streamed": streamed, "fake": fake, "exact": list(exact), "seconds": round(time.time() - started, 1)}


def reference(source: str, text: str, streamed: bool = True) -> dict:
    """The original model in float32 on [text]: its token ids and the logits after the last of them. [streamed]: each
    decoder layer's weights read just before it runs and let go after, the embeddings, norms and head kept."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(source)
    # With the start token a model of its kind reads first: without it Gemma's own answers are noise, and nothing to check by
    ids = tokenizer(text)["input_ids"]
    if streamed:
        model = _empty(source, AutoConfig.from_pretrained(source))
        stream = _Streamed(source, model)
        name, layers = stream.layers()
        for i, layer in enumerate(layers):
            prefix = f"{name}.{i}."
            layer.register_forward_pre_hook(lambda m, args, p=prefix: stream.load(p, m))
            layer.register_forward_hook(lambda m, args, out, p=prefix: stream.unload(p, m))
        _around(model, stream, name, layers)
    else:
        model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor([ids]), use_cache=False).logits[0, -1]
    return {"ids": ids, "logits": logits.tolist()}
