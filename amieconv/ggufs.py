"""A GGUF file (llama.cpp's) -> the folder of a Hugging Face model, in llm2pte's environment, for [llm] to export:

    model.gguf -> config.json, tokenizer, safetensors -> ExportedProgram (.pt2) -> .pte + .ptd

transformers knows how a GGUF names its tensors, what it did to them (Llama's permuted heads, Gemma's norms plus one) and
how its header says a config and a tokenizer; those rules are used as they are. Its own loader makes every tensor float32
at once, 4 bytes a parameter, so [unpack] writes them one at a time instead. A tensor it has no name for, or a weight of
the model that no tensor fills, stops it: transformers only warns and leaves such a weight random.
"""

import json
from pathlib import Path
from unittest import mock

#: Weights to a safetensors file, held in memory until it is written
SHARD = 256 * 1024 ** 2
#: A tensor of more values than this is dequantized some rows at a time
SLICED = 16 * 1024 ** 2


def architecture(source: str) -> str:
    """The architecture the header names: "gemma3", "qwen3", "llama" """
    from gguf import GGUFReader
    return _arch(GGUFReader(source))


def _arch(reader) -> str:
    field = reader.fields.get("general.architecture")
    return str(field.contents()) if field else "unknown"


def _rope(reader, config: dict) -> None:
    """Llama 3's long-context scaling, which a GGUF keeps as the tensor rope_freqs (a divisor a frequency) and
    transformers' reader drops: put back as the config has it, when it gives the same divisors"""
    import math
    import numpy as np
    given = next((t for t in reader.tensors if t.name == "rope_freqs.weight"), None)
    if given is None:
        return
    given = np.asarray(given.data, dtype=np.float32).reshape(-1)
    theta, factor = float(config.get("rope_theta") or 10000.0), float(given.max())
    scaling = dict(rope_type="llama3", factor=factor, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=8192)
    wanted = []
    for i in range(len(given)):
        wave = 2 * math.pi * theta ** (2 * i / (2 * len(given)))
        low, high = 8192 / 1.0, 8192 / 4.0
        wanted.append(1.0 if wave < high else factor if wave > low else 1 / ((1 - (s := (8192 / wave - 1) / 3)) / factor + s))
    if not np.allclose(given, wanted, rtol=1e-3):
        raise ValueError("its rope_freqs are not Llama 3's scaling, the only one known here")
    config["rope_scaling"] = scaling


def _config(source: str, reader, arch: str):
    from transformers import AutoConfig
    from transformers.modeling_gguf_pytorch_utils import load_gguf_checkpoint
    try:
        # It opens the file by itself, and a header of 150,000 tokens takes seconds and half a gigabyte: it gets ours
        with mock.patch("gguf.GGUFReader", lambda *_: reader):
            said = load_gguf_checkpoint(source)["config"]
    except (ValueError, KeyError) as e:
        raise ValueError(f"a GGUF of the architecture \"{arch}\", which transformers can't read: {e}") from None
    if arch == "gpt2":
        # Its positions are learned, a row each; transformers' reader takes them for the 1,024 of GPT-2 itself
        said["n_positions"] = said["max_position_embeddings"] = int(reader.fields["gpt2.context_length"].contents())
    tokens = reader.fields.get("tokenizer.ggml.tokens")
    if tokens is not None and (said.get("pad_token_id") or 0) >= len(tokens.data):
        said["pad_token_id"] = None  # one past the vocabulary, for "none"
    _rope(reader, said)
    kind = said.pop("model_type")
    if said.get("num_key_value_heads") is None and hasattr(AutoConfig.for_model(kind), "num_key_value_heads"):
        # Left out, it is one a head, as llama.cpp reads it; without it the heads of q and k would stay permuted
        said["num_key_value_heads"] = said.get("num_attention_heads")
    config = AutoConfig.for_model(kind, **said)
    return config, said


#: How a byte-level BPE cuts a text into words before it merges, by the name the header gives it (tokenizer.ggml.pre), as
#: llama.cpp has them (llama-vocab.cpp). One of another name is refused: other cuts give other ids, and worse answers
_WORDS = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}%s| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_CUTS = {
    **dict.fromkeys(("llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "pixtral", "lfm2", "dbrx", "smaug-bpe"), _WORDS % "{1,3}"),
    **dict.fromkeys(("qwen2", "deepseek-r1-qwen", "stablelm2", "megrez", "kormo", "hunyuan", "solar-open"), _WORDS % ""),
    # GPT-2's own, which tokenizers has as its byte level's; with every digit cut off alone first in the second row
    **dict.fromkeys(("gpt-2", "phi-2", "olmo", "mpt", "roberta-bpe", "gigachat", "exaone"), "gpt2"),
    **dict.fromkeys(("smollm", "starcoder", "refact", "command-r", "codeshell"), "gpt2 digits"),
}
#: Their layers look at the values they are given, which torch.export refuses
_UNEXPORTED = ("lfm2",)
#: A GGUF of before the header said it, by its architecture
_UNSAID = {"qwen2": "qwen2", "qwen3": "qwen2", "gpt2": "gpt-2", "starcoder2": "starcoder"}
#: Those that put the token of a beginning before a text when the header doesn't say, as llama.cpp does
_BEGUN = ("llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "lfm2", "pixtral")
#: Gemma's vocabulary as a BPE with its merges written out: spaces are ▁, no cut into words, a byte of no piece its <0x..>
_WHOLE = ("gemma4", "granite-embed-multi-311m")
_NORMAL, _UNKNOWN, _CONTROL, _USER, _UNUSED, _BYTE = range(1, 7)


def _tokenizer(reader, arch: str, out: Path) -> None:
    """The header's vocabulary as tokenizer.json, its named tokens and chat template as tokenizer_config.json. Not by
    transformers' converters: they read Gemma's merge order as probabilities and cut Llama 3's numbers as GPT-2 does"""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors

    def said(name: str, other=None):
        field = reader.fields.get(f"tokenizer.ggml.{name}")
        return other if field is None else field.contents()

    kind, tokens = said("model"), said("tokens")
    if kind not in ("llama", "gpt2"):
        raise ValueError(f"its tokenizer is of the kind \"{kind}\"; the kinds read are \"llama\" (SentencePiece) and \"gpt2\" (byte-level BPE)")
    types = said("token_type", [_NORMAL] * len(tokens))
    vocab = {}
    for i, t in enumerate(tokens):
        vocab.setdefault(t, i)
    named = {n: tokens[int(i)] for n, k in dict(bos="bos", eos="eos", unk="unknown", pad="padding").items()
             if (i := said(f"{k}_token_id")) is not None and int(i) < len(tokens)}
    pre = said("pre")
    pre = _UNSAID.get(arch, pre) if pre in (None, "default") else pre
    unk = named.get("unk") or next((t for i, t in enumerate(tokens) if types[i] == _UNKNOWN), None)
    if kind == "llama":
        # SentencePiece merges the two neighbours whose join has the best score: every way to make a token, best token first
        scores = said("scores")
        if scores is None:
            raise ValueError("its tokenizer has no scores")
        made = [t for i, t in enumerate(tokens) if types[i] in (_NORMAL, _UNUSED) and len(t) > 1]
        made.sort(key=lambda t: -scores[vocab[t]])
        merges = [(t[:k], t[k:]) for t in made for k in range(1, len(t)) if t[:k] in vocab and t[k:] in vocab]
        fast = Tokenizer(models.BPE(vocab, merges, unk_token=unk, fuse_unk=True, byte_fallback=True))
        front = said("add_space_prefix", True)
        fast.normalizer = normalizers.Sequence(([normalizers.Prepend("▁")] if front else []) + [normalizers.Replace(" ", "▁")])
        fast.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()] + ([decoders.Strip(" ", 1, 0)] if front else []))
    elif pre in _WHOLE:
        merges = [m for t in said("merges") if (m := tuple(t.split(" ", 1)))[0] in vocab and m[1] in vocab and "".join(m) in vocab]
        fast = Tokenizer(models.BPE(vocab, merges, unk_token=unk, fuse_unk=True, byte_fallback=True))
        fast.normalizer = normalizers.Replace(" ", "▁")
        fast.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()])
        kind = "llama"  # from here on as Gemma's SentencePiece one
    else:
        if pre not in _CUTS:
            raise ValueError(f"its tokenizer cuts words the way of \"{pre}\", which is not known here; known: {', '.join(sorted((*_CUTS, *_WHOLE)))}")
        fast = Tokenizer(models.BPE(vocab, [tuple(m.split(" ", 1)) for m in said("merges")]))
        cut = _CUTS[pre]
        if pre in ("qwen2", "deepseek-r1-qwen", "stablelm2", "megrez"):
            fast.normalizer = normalizers.NFC()
        fast.pre_tokenizer = pre_tokenizers.Sequence(
            [pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False)] if cut == "gpt2 digits" else
            [pre_tokenizers.ByteLevel(add_prefix_space=False)] if cut == "gpt2" else
            [pre_tokenizers.Split(Regex(cut), "isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        fast.decoder = decoders.ByteLevel()
    # Found in a text before anything is merged: the marks of a chat, and the pieces a vocabulary was given by hand
    fast.add_special_tokens([AddedToken(t, special=True, normalized=False) for i, t in enumerate(tokens) if types[i] == _CONTROL])
    fast.add_tokens([AddedToken(t, special=False, normalized=kind == "llama") for i, t in enumerate(tokens) if types[i] == _USER])
    if "bos" in named and said("add_bos_token", kind == "llama" or pre in _BEGUN):
        bos = named["bos"]
        fast.post_processor = processors.TemplateProcessing(single=[bos, "$A"], pair=[bos, "$A", bos, "$B:1"], special_tokens=[(bos, vocab[bos])])
    if fast.get_vocab_size() != len(vocab):
        raise ValueError(f"its tokenizer came out with {fast.get_vocab_size()} tokens, the GGUF has {len(vocab)}")
    config = {"tokenizer_class": "PreTrainedTokenizerFast", "clean_up_tokenization_spaces": False} | {f"{n}_token": t for n, t in named.items()}
    template = reader.fields.get("tokenizer.chat_template")
    if template is not None:
        config["chat_template"] = str(template.contents())
    fast.save(str(out / "tokenizer.json"))
    (out / "tokenizer_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1))


def _values(tensor):
    """[tensor]'s values: float32, or, of a big quantized one (an embedding table), the float16 it is kept in, made some rows
    at a time, for dequantizing takes several times the memory of what it gives"""
    import numpy as np
    from gguf import GGMLQuantizationType as Q, dequantize
    data, kind = tensor.data, tensor.tensor_type
    if tensor.n_elements <= SLICED or data.ndim != 2 or kind in (Q.F32, Q.F64):
        return dequantize(data, kind)
    rows = max(1, SLICED // 4 // (int(tensor.n_elements) // data.shape[0]))
    out = np.empty((data.shape[0], int(tensor.n_elements) // data.shape[0]), dtype=np.float32 if kind == Q.BF16 else np.float16)
    for i in range(0, data.shape[0], rows):
        with np.errstate(over="ignore"):
            out[i:i + rows] = dequantize(data[i:i + rows], kind)
        if out.dtype == np.float16 and not np.isfinite(out[i:i + rows]).all():
            return dequantize(data, kind)  # a value past float16's
    return out


def unpack(source: str, folder: str) -> dict:
    """[source] (a .gguf) as a Hugging Face model in [folder]: its config, tokenizer and weights, a quantized tensor as
    float16 (within a 4,000th of it, far finer than its own steps), a float one as it is."""
    import numpy as np
    import torch
    from accelerate import init_empty_weights
    from gguf import GGMLQuantizationType as Q, GGUFReader
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM
    from transformers.modeling_gguf_pytorch_utils import TENSOR_PROCESSORS, TensorProcessor, get_gguf_hf_weights_map

    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    reader = GGUFReader(source)
    parts = reader.fields.get("split.count")
    if parts is not None and int(parts.contents()) > 1:
        raise ValueError(f"one of {int(parts.contents())} parts of a split GGUF: join them first (llama-gguf-split --merge first.gguf whole.gguf)")
    arch = _arch(reader)
    pooling = reader.fields.get(f"{arch}.pooling_type")
    if pooling is not None and int(pooling.contents()) != 0:
        kind = "a reranker" if int(pooling.contents()) == 4 else "an embedding model"
        raise ValueError(f"{kind}, which writes no text; an ONNX export of it opens with initMod")
    if arch in _UNEXPORTED:
        raise ValueError(f"a GGUF of the architecture \"{arch}\", which the export to ExecuTorch can't trace yet")
    absent = [k for k in ("block_count", "embedding_length", "attention.head_count") if f"{arch}.{k}" not in reader.fields]
    if absent:
        raise ValueError(f"its header doesn't say {' or '.join(f'{arch}.{k}' for k in absent)}: no language model of llama.cpp's")
    config, said = _config(source, reader, arch)
    with init_empty_weights():
        try:
            model = AutoModelForCausalLM.from_config(config)
        except ValueError:
            raise ValueError(f"a GGUF of the architecture \"{arch}\", which is no causal language model") from None
    head = model.get_output_embeddings()
    tied = {f"{n}.weight" for n, m in model.named_modules() if m is head} if getattr(config, "tie_word_embeddings", False) else set()
    wanted = {n: tuple(p.shape) for n, p in model.named_parameters() if n not in tied}
    names = get_gguf_hf_weights_map(model)
    processor = TENSOR_PROCESSORS.get(arch, TensorProcessor)(config=said)

    shard, held, index, unknown = {}, 0, {}, []

    def flush():
        nonlocal shard, held
        if shard:
            file = f"model-{len(set(index.values())):05d}.safetensors"
            save_file(shard, str(out / file), metadata={"format": "pt"})
            index.update({n: file for n in shard})
            shard, held = {}, 0

    for tensor in reader.tensors:
        if tensor.name == "rope_freqs.weight":
            continue
        kept = {"tensors": {}}
        weights = _values(tensor)
        while weights.ndim > 1 and weights.shape[0] == 1:
            weights = weights[0]  # some writers give every tensor four dimensions
        made = processor.process(weights=weights, name=tensor.name, tensor_key_mapping=names, parsed_parameters=kept)
        if made.name is not None:
            if made.name not in names:
                unknown.append(tensor.name)
                continue
            kept["tensors"][names[made.name]] = made.weights
        whole = {Q.F32: torch.float32, Q.F64: torch.float32, Q.BF16: torch.bfloat16}.get(tensor.tensor_type, torch.float16)
        for name, value in kept["tensors"].items():
            value = value if isinstance(value, torch.Tensor) else torch.from_numpy(value if value.dtype == np.float16 else np.array(value, dtype=np.float32))
            if name not in wanted:
                raise ValueError(f"{tensor.name} is {name}, which the model has not")
            if [n for n in value.shape if n != 1] == [n for n in wanted[name] if n != 1]:
                value = value.reshape(wanted[name])  # a dimension of 1 is no difference
            if tuple(value.shape) != wanted[name]:
                raise ValueError(f"{tensor.name} is {tuple(value.shape)}, and the model's {name} {wanted[name]}: its config is not all in the GGUF")
            narrow = value.to(whole)
            if whole is torch.float16 and narrow is not value and not torch.isfinite(narrow).all():
                narrow = value
            shard[name] = narrow.contiguous()
            held += narrow.numel() * narrow.element_size()
        if held >= SHARD:
            flush()
    flush()
    if unknown:
        raise ValueError(f"{len(unknown)} of its tensors have no place in the model: {unknown[:4]}")
    missing = [n for n in wanted if n not in index]
    if missing:
        raise ValueError(f"{len(missing)} weights of the model are not in the GGUF: {missing[:4]}")

    config.architectures = [type(model).__name__]
    config.save_pretrained(out)
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}))
    _tokenizer(reader, arch, out)
    header = {k: reader.fields[f"tokenizer.ggml.{k}_token_id"].contents() for k in ("bos", "eos", "eot", "eom", "padding")
              if f"tokenizer.ggml.{k}_token_id" in reader.fields}
    ends = sorted({int(header[k]) for k in ("eos", "eot", "eom") if k in header})
    generation = {"eos_token_id": ends} | ({"bos_token_id": int(header["bos"])} if "bos" in header else {})
    (out / "generation_config.json").write_text(json.dumps(generation))
    return {"path": str(out), "architecture": arch, "parameters": int(sum(np.prod(s) for s in wanted.values())),
            "quantization": max((t.tensor_type.name for t in reader.tensors), key=[t.tensor_type.name for t in reader.tensors if len(t.shape) > 1].count)}
