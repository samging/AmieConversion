"""A GGUF file (llama.cpp's) -> the folder of a Hugging Face model, in llm2pte's environment, for [llm] to export:

    model.gguf -> config.json, tokenizer, safetensors -> ExportedProgram (.pt2) -> .pte + .ptd

transformers knows how a GGUF names its tensors, what it did to them (Llama's permuted heads, Gemma's norms plus one) and
how its header says a config and a tokenizer; those rules are used as they are. Its own loader makes every tensor float32
at once, 4 bytes a parameter, so [unpack] writes them one at a time instead. A tensor it has no name for, or a weight of
the model that no tensor fills, stops it: transformers only warns and leaves such a weight random.
"""

import inspect
import json
import shutil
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


def _heads(reader, arch: str, config) -> int | None:
    """The size of a head, for a config that has one of its own: transformers reads it for some architectures and leaves the
    others the default of their class (128 for Qwen3). As llama.cpp has it: what the header says, or the width over the heads"""
    if not hasattr(config, "head_dim"):
        return None
    if arch == "mamba":
        return config.head_dim
    said = reader.fields.get(f"{arch}.attention.key_length")
    return int(said.contents()) if said is not None else config.hidden_size // config.num_attention_heads


#: Phi 3's divisors of its frequencies, for texts up to the length it was first trained on and for longer ones
_FACTORS = ("rope_factors_short.weight", "rope_factors_long.weight")


def _longrope(reader, arch: str, config: dict) -> None:
    """The long-context scaling of Phi 3, Phi 4 and MiniCPM, whose divisors a GGUF keeps as two tensors and transformers'
    reader drops"""
    import numpy as np
    given = {t.name: [float(x) for x in np.asarray(t.data, dtype=np.float32).reshape(-1)] for t in reader.tensors if t.name in _FACTORS}

    def said(name: str, other=None):
        field = reader.fields.get(f"{arch}.{name}")
        return other if field is None else field.contents()

    turned = said("rope.dimension_count")
    if arch == "phi3" and turned is not None:
        # Phi 4 mini turns three quarters of a head
        config["partial_rotary_factor"] = int(turned) / (int(config["hidden_size"]) // int(config["num_attention_heads"]))
    if not given:
        return
    if len(given) != 2:
        raise ValueError(f"of its two lists of rope factors only {next(iter(given))} is there")
    config["original_max_position_embeddings"] = int(said("rope.scaling.original_context_length", config["max_position_embeddings"]))
    config["rope_scaling"] = dict(rope_type="longrope", short_factor=given[_FACTORS[0]], long_factor=given[_FACTORS[1]],
                                  attention_factor=float(said("rope.scaling.attn_factor", 1.0)))


def _scaling(reader, arch: str, config: dict) -> None:
    """The stretched positions a header asks for ("linear", "yarn"), which transformers' reader drops: without them the model
    still writes, and worse. One of another kind is refused"""
    def said(name: str, other=None):
        field = reader.fields.get(f"{arch}.rope.scaling.{name}")
        return other if field is None else field.contents()

    older = reader.fields.get(f"{arch}.rope.scale_linear")
    kind, factor = said("type", "linear" if older is not None else "none"), float(said("factor", 1.0 if older is None else older.contents()))
    if "rope_scaling" in config or kind in ("none", "longrope") or factor == 1.0:
        return
    if kind not in ("linear", "yarn"):
        raise ValueError(f"its positions are scaled the way of \"{kind}\"; the ways read are linear, longrope and yarn")
    config["rope_scaling"] = dict(rope_type=kind, factor=factor)
    if kind == "yarn":
        first = int(said("original_context_length", config["max_position_embeddings"]))
        config["rope_scaling"] |= dict(original_max_position_embeddings=first, beta_fast=float(said("yarn_beta_fast", 32.0)),
                                       beta_slow=float(said("yarn_beta_slow", 1.0)))
        if (strength := said("attn_factor", said("yarn_attn_factor"))) is not None:
            config["rope_scaling"]["attention_factor"] = float(strength)
        elif (all_dims := said("yarn_log_multiplier")) is not None and float(all_dims) != 0:
            config["rope_scaling"] |= dict(mscale=1.0, mscale_all_dim=float(all_dims))
        config["max_position_embeddings"] = int(first * factor)  # transformers takes the factor from these two


#: What every header says of a model of Llama's kind, by its names in a config
_LLAMAS = {"context_length": "max_position_embeddings", "block_count": "num_hidden_layers", "feed_forward_length": "intermediate_size",
           "embedding_length": "hidden_size", "rope.freq_base": "rope_theta", "attention.head_count": "num_attention_heads",
           "attention.head_count_kv": "num_key_value_heads", "attention.layer_norm_rms_epsilon": "rms_norm_eps", "vocab_size": "vocab_size"}
_SCALES = {"embedding_scale": "embedding_multiplier", "residual_scale": "residual_multiplier", "logit_scale": "logits_scaling",
           "attention.scale": "attention_multiplier"}
#: Architectures transformers has the model of and no GGUF rules for: its model, what the header says, and the architecture
#: whose rules undo what llama.cpp's converter did to the tensors (conversion/*.py there)
_ADDED = {
    "granite": ("granite", _LLAMAS | _SCALES, "llama"),
    "granitemoe": ("granite", _LLAMAS | _SCALES, "llama"),
    "minicpm": ("granite", _LLAMAS | _SCALES, "llama"),  # the same layers, with its scales in the header
    "olmo": ("olmo", _LLAMAS | {"attention.clamp_kqv": "clip_qkv"}, "llama"),
    "ernie4_5": ("ernie4_5", _LLAMAS, None),
    "exaone4": ("exaone4", _LLAMAS | {"attention.sliding_window": "sliding_window"}, None),
    "hunyuan-dense": ("hunyuan_v1_dense", _LLAMAS, None),
    "qwen35": ("qwen3", _LLAMAS | {"attention.key_length": "head_dim"}, None),
    "mamba": ("llama", _LLAMAS, None),
    "k2-horizon": ("llama", _LLAMAS | {"attention.key_length": "head_dim"}, None),  # its dense ones, up to 7B
    "falcon-h1": ("llama", _LLAMAS | {"attention.key_length": "head_dim"}, None),
    "granitehybrid": ("granite", _LLAMAS | _SCALES, "llama"),
    "gptneox": ("gpt_neox", _LLAMAS | {"attention.layer_norm_epsilon": "layer_norm_eps", "use_parallel_residual": "use_parallel_residual"}, "bloom"),
}


def _added(reader, arch: str) -> dict:
    """The config of an architecture of [_ADDED], as transformers' reader gives those it knows"""
    kind, names, _ = _ADDED[arch]
    said = {"model_type": kind, "tie_word_embeddings": all(t.name != "output.weight" for t in reader.tensors)}
    for key, name in names.items():
        field = reader.fields.get(f"{arch}.{key}")
        if field is None:
            continue
        value = field.contents()
        if isinstance(value, list):
            if arch == "granitehybrid":
                value = [n for n in value if n]  # none in the layers that have a state instead
            if len(set(value)) != 1:
                raise ValueError(f"its {arch}.{key} differs from layer to layer")
            value = value[0]
        said[name] = value
    tokens = reader.fields.get("tokenizer.ggml.tokens")
    if "vocab_size" not in said and tokens is not None:
        said["vocab_size"] = len(tokens.data)
    for name in ("bos", "eos"):
        field = reader.fields.get(f"tokenizer.ggml.{name}_token_id")
        said[f"{name}_token_id"] = None if field is None else int(field.contents())
    said["pad_token_id"] = None
    if kind == "granite":
        absent = [k for k in _SCALES if f"{arch}.{k}" not in reader.fields and (arch, k) != ("minicpm", "attention.scale")]
        if absent:
            raise ValueError(f"its header doesn't say {' or '.join(f'{arch}.{k}' for k in absent)}")
        if arch == "minicpm":
            said["attention_multiplier"] = (said["hidden_size"] // said["num_attention_heads"]) ** -0.5  # as Llama's
    if arch == "k2-horizon":
        def count(name: str) -> int:
            field = reader.fields.get(f"k2-horizon.{name}")
            return int(field.contents()) if field is not None else 0
        if count("expert_count") or count("attention.group_norm_groups") > 1:
            raise ValueError("a K2 Horizon with a mixture of experts or with norms in groups; those read are the dense ones with whole norms")
    if arch == "exaone4":
        said.setdefault("sliding_window", None)
        pattern = reader.fields.get("exaone4.attention.sliding_window_pattern")
        said["layer_types"] = [("sliding_attention" if near else "full_attention") for near in pattern.contents()] if pattern is not None \
            else ["full_attention"] * said["num_hidden_layers"] if said["sliding_window"] is None else None
    if arch == "qwen35":
        def number(name: str) -> int:
            return int(reader.fields[f"qwen35.{name}"].contents())
        has = {t.name for t in reader.tensors}
        ahead = reader.fields.get("qwen35.nextn_predict_layers")
        said["num_hidden_layers"] -= int(ahead.contents()) if ahead is not None else 0  # the last guess a token further, for speed
        said["delta_net"] = dict(layers=[i for i in range(said["num_hidden_layers"]) if f"blk.{i}.ssm_a" in has], conv=number("ssm.conv_kernel"), size=number("ssm.state_size"),
                                 key_heads=number("ssm.group_count"), value_heads=number("ssm.time_step_rank"), turned=number("rope.dimension_count"))
    if arch in ("mamba", "falcon-h1", "granitehybrid"):
        def number(name: str, other=None) -> int:
            field = reader.fields.get(f"{arch}.ssm.{name}")
            return int(field.contents()) if field is not None else other
        has = {t.name for t in reader.tensors}
        if number("dt_b_c_rms", 0):
            raise ValueError("a Falcon Mamba, whose layers are normed in a way not known here")
        turned = reader.fields.get(f"{arch}.rope.scaling.finetuned")
        said["mamba"] = dict(kind=1 if arch == "mamba" else 2, layers=[i for i in range(said["num_hidden_layers"]) if f"blk.{i}.ssm_a" in has], conv=number("conv_kernel"),
                             inner=number("inner_size"), size=number("state_size"), rank=number("time_step_rank"), groups=number("group_count", 1),
                             normed=any(n.endswith("ssm_norm.weight") for n in has), beside=arch == "falcon-h1",
                             unturned=arch == "granitehybrid" and turned is not None and not turned.contents())
        if arch == "mamba":
            said |= dict(num_attention_heads=1, num_key_value_heads=1, intermediate_size=1, head_dim=2)  # it has none; as little as can be said
    if arch == "gptneox":
        said["n_head"] = said["num_attention_heads"]  # the name the rules for its tensors ask for
        said["rotary_pct"] = int(reader.fields["gptneox.rope.dimension_count"].contents()) / (said["hidden_size"] // said["num_attention_heads"])
    return said


#: The layers of the 27B of Gemma 2 and Gemma 3, which llama.cpp knows them by
_BIGGEST = {"gemma2": 46, "gemma3_text": 62}


def _config(source: str, reader, arch: str):
    from transformers import AutoConfig
    from transformers.modeling_gguf_pytorch_utils import load_gguf_checkpoint
    try:
        # It opens the file by itself, and a header of 150,000 tokens takes seconds and half a gigabyte: it gets ours
        with mock.patch("gguf.GGUFReader", lambda *_: reader):
            said = _added(reader, arch) if arch in _ADDED else load_gguf_checkpoint(source)["config"]
    except (ValueError, KeyError) as e:
        raise ValueError(f"a GGUF of the architecture \"{arch}\", which transformers can't read: {e}") from None
    if arch == "gpt2":
        # Its positions are learned, a row each; transformers' reader takes them for the 1,024 of GPT-2 itself
        said["n_positions"] = said["max_position_embeddings"] = int(reader.fields["gpt2.context_length"].contents())
    tokens = reader.fields.get("tokenizer.ggml.tokens")
    if tokens is not None and (said.get("pad_token_id") or 0) >= len(tokens.data):
        said["pad_token_id"] = None  # one past the vocabulary, for "none"
    _rope(reader, said)
    _longrope(reader, arch, said)
    _scaling(reader, arch, said)
    if arch == "t5":
        # transformers' reader takes every one for a Flan T5: gated, with a head of its own, as many layers on both sides
        has, below = {t.name for t in reader.tensors}, reader.fields.get("t5.decoder_block_count")
        said |= dict(feed_forward_proj="gated-gelu" if "enc.blk.0.ffn_gate.weight" in has else "relu", tie_word_embeddings="output.weight" not in has,
                     num_decoder_layers=int(below.contents()) if below is not None else said["num_layers"])
        said.pop("is_gated_act", None)
    if arch == "bloom":
        said["tie_word_embeddings"] = all(t.name != "output.weight" for t in reader.tensors)  # transformers' reader takes it for tied
    if arch == "llama" and any(t.name == "blk.0.attn_q.bias" for t in reader.tensors):
        said["attention_bias"] = True
    many = reader.fields.get(f"{arch}.expert_count")
    if many is not None and int(many.contents()) > 0 and arch in ("llama", "granitemoe", "minicpm"):
        said["num_local_experts"], said["num_experts_per_tok"] = int(many.contents()), int(reader.fields[f"{arch}.expert_used_count"].contents())
    kind = said.pop("model_type")
    if said.get("num_key_value_heads") is None and hasattr(AutoConfig.for_model(kind), "num_key_value_heads"):
        # Left out, it is one a head, as llama.cpp reads it; without it the heads of q and k would stay permuted
        said["num_key_value_heads"] = said.get("num_attention_heads")
    config = AutoConfig.for_model(kind, **said)
    head = _heads(reader, arch, config)
    again = {}
    if head is not None and head != config.head_dim:
        again["head_dim"] = head
    if tokens is not None and (getattr(config, "pad_token_id", None) or 0) >= len(tokens.data):
        again["pad_token_id"] = None  # the default of its class (Phi 3's is 32,000), past a smaller vocabulary
    if hasattr(config, "query_pre_attn_scalar"):
        # Gemma 2 and 3 scale by the size of a head, and their 27B by the width over the heads; transformers has 256 for every one
        again["query_pre_attn_scalar"] = config.hidden_size // config.num_attention_heads if config.num_hidden_layers == _BIGGEST.get(kind) else head
    if again:
        said.update(again)
        config = AutoConfig.for_model(kind, **said)
    return config, said


#: How a byte-level BPE cuts a text into words before it merges, by the name the header gives it (tokenizer.ggml.pre), as
#: llama.cpp has them (llama-vocab.cpp). One of another name is refused: other cuts give other ids, and worse answers
_WORDS = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}%s| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_ENDS = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
_UPPER, _LOWER = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]", r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"
#: GPT-4o's: a word ends where small letters turn to capitals
_CASED = (rf"[^\r\n\p{{L}}\p{{N}}]?{_UPPER}*{_LOWER}+{_ENDS}?|[^\r\n\p{{L}}\p{{N}}]?{_UPPER}+{_LOWER}*{_ENDS}?"
          r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
_CUTS = {
    **dict.fromkeys(("llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "pixtral", "lfm2", "dbrx", "smaug-bpe"), _WORDS % "{1,3}"),
    **dict.fromkeys(("qwen2", "deepseek-r1-qwen", "stablelm2", "megrez", "kormo", "hunyuan", "solar-open"), _WORDS % ""),
    **dict.fromkeys(("gpt-4o", "llama4", "kanana2", "talkie"), _CASED),
    # The digits first, by threes, then the words of what is between them
    "minicpm5": (r"\p{N}{1,3}", _WORDS % "+"),
    "qwen35": _ENDS + r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    # Digits, then Chinese and Japanese, then DeepSeek 3's words
    "hunyuan-dense": (r"\p{N}{1,3}", "[一-龥\u3040-\u309f\u30a0-\u30ff]+",
                      r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"),
    "deepseek-coder": (r"[\r\n]", r"\s?\p{L}+", r"\s?\p{P}+", "[一-龥ࠀ-一가-퟿]+", r"\p{N}"),
    "bloom": r" ?[^(\s|.,!?…。，、।۔،)]+",
    # Llama 3's, with the marks over letters and the joiners of Arabic and Indian scripts as parts of a word
    "k2-horizon": _ENDS + r"|[^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\u200C|\u200D)+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    # GPT-2's own, which tokenizers has as its byte level's; with every digit cut off alone first in the second row
    **dict.fromkeys(("gpt-2", "phi-2", "olmo", "mpt", "roberta-bpe", "gigachat", "exaone", "exaone4", "granite-docling", "gpt2"), "gpt2"),
    **dict.fromkeys(("smollm", "starcoder", "refact", "command-r", "codeshell"), "gpt2 digits"),
}
#: Those that take a word that is a token as that token, whatever its merges would make of it
_WORD_FIRST = ("minicpm5",)
#: A GGUF of before the header said it, by its architecture
_UNSAID = {"qwen2": "qwen2", "qwen3": "qwen2", "gpt2": "gpt-2", "starcoder2": "starcoder"}
#: Those that put the token of a beginning before a text when the header doesn't say, as llama.cpp does
_BEGUN = ("llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "lfm2", "pixtral")
#: Gemma's vocabulary as a BPE with its merges written out: spaces are ▁, no cut into words, a byte of no piece its <0x..>
_WHOLE = ("gemma4", "granite-embed-multi-311m")
_NORMAL, _UNKNOWN, _CONTROL, _USER, _UNUSED, _BYTE = range(1, 7)


def _merges(written: list, vocab: dict) -> list:
    """The merges of a byte-level BPE, without those that make or need a piece the vocabulary doesn't have. Phi 4 mini has a
    few, of the mark for a broken character, that tokenizers would refuse it for; llama.cpp reads on, and only a text
    with such a mark can come out otherwise. With more than one in a hundred the two lists aren't of the same model"""
    pairs = [tuple(m.split(" ", 1)) for m in written]
    kept = [p for p in pairs if len(p) == 2 and p[0] in vocab and p[1] in vocab and p[0] + p[1] in vocab]
    if (len(pairs) - len(kept)) * 100 > len(pairs):
        raise ValueError(f"{len(pairs) - len(kept)} of its tokenizer's {len(pairs)} merges are of pieces its vocabulary doesn't have")
    return kept


def _tokenizer(reader, arch: str, out: Path) -> None:
    """The header's vocabulary as tokenizer.json, its named tokens and chat template as tokenizer_config.json. Not by
    transformers' converters: they read Gemma's merge order as probabilities and cut Llama 3's numbers as GPT-2 does"""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors

    def said(name: str, other=None):
        field = reader.fields.get(f"tokenizer.ggml.{name}")
        return other if field is None else field.contents()

    kind, tokens = said("model"), said("tokens")
    if kind not in ("llama", "gpt2", "t5"):
        raise ValueError(f"its tokenizer is of the kind \"{kind}\"; the kinds read are \"llama\" and \"t5\" (SentencePiece) and \"gpt2\" (byte-level BPE)")
    types = said("token_type", [_NORMAL] * len(tokens))
    vocab = {}
    for i, t in enumerate(tokens):
        vocab.setdefault(t, i)
    named = {n: tokens[int(i)] for n, k in dict(bos="bos", eos="eos", unk="unknown", pad="padding").items()
             if (i := said(f"{k}_token_id")) is not None and int(i) < len(tokens)}
    pre = said("pre")
    if pre in (None, "default"):
        # Not said, so as the models of this architecture were made; but one whose merges join digits was not cut by Qwen's
        # words, which part every two of them: it is GPT-2's. llama.cpp's own guess for these is further from either
        pre = _UNSAID.get(arch, pre)
        if pre == "qwen2" and any(m.replace(" ", "").isdecimal() for m in said("merges", [])):
            pre = "gpt-2"
    unk = named.get("unk") or next((t for i, t in enumerate(tokens) if types[i] == _UNKNOWN), None)
    if kind == "t5":
        # SentencePiece's other way: of all ways to cut a text, the one whose pieces are likeliest together
        scores, folds, tidy = said("scores"), said("precompiled_charsmap"), said("remove_extra_whitespaces", True)
        if scores is None or unk is None:
            raise ValueError("its tokenizer has no scores, or no token for what it doesn't know")
        fast = Tokenizer(models.Unigram([(t, float(s)) for t, s in zip(tokens, scores)], unk_id=vocab[unk], byte_fallback=_BYTE in types))
        fast.normalizer = normalizers.Sequence(([normalizers.Precompiled(bytes(int(b) & 255 for b in folds))] if folds else [])
                                               + ([normalizers.Strip(), normalizers.Replace(Regex(" {2,}"), " ")] if tidy else []))
        around = dict(replacement="▁", prepend_scheme="always" if said("add_space_prefix", True) else "never", split=False)  # a run of spaces may be one piece
        fast.pre_tokenizer = pre_tokenizers.Metaspace(**around)
        fast.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Metaspace(**around), decoders.Fuse()])
    elif kind == "llama":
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
        fast = Tokenizer(models.BPE(vocab, _merges(said("merges"), vocab), ignore_merges=pre in _WORD_FIRST))
        cut = _CUTS[pre]
        if pre in ("qwen2", "qwen35", "deepseek-r1-qwen", "stablelm2", "megrez", "k2-horizon"):
            fast.normalizer = normalizers.NFC()
        fast.pre_tokenizer = pre_tokenizers.Sequence(
            [pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False)] if cut == "gpt2 digits" else
            [pre_tokenizers.ByteLevel(add_prefix_space=False)] if cut == "gpt2" else
            [*(pre_tokenizers.Split(Regex(c), "isolated") for c in ((cut,) if isinstance(cut, str) else cut)),
             pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        fast.decoder = decoders.ByteLevel()
    # Found in a text before anything is merged: the marks of a chat, and the pieces a vocabulary was given by hand
    fast.add_special_tokens([AddedToken(t, special=True, normalized=False) for i, t in enumerate(tokens) if types[i] == _CONTROL])
    fast.add_tokens([AddedToken(t, special=False, normalized=kind == "llama") for i, t in enumerate(tokens) if types[i] == _USER])
    if "bos" in named and said("add_bos_token", kind == "llama" or pre in _BEGUN):
        bos = named["bos"]
        fast.post_processor = processors.TemplateProcessing(single=[bos, "$A"], pair=[bos, "$A", bos, "$B:1"], special_tokens=[(bos, vocab[bos])])
    if arch == "t5" and "eos" in named and said("add_eos_token", True):
        # What reads a text is told where it ends
        first, end = [named["bos"]] if "bos" in named and said("add_bos_token", False) else [], named["eos"]
        fast.post_processor = processors.TemplateProcessing(single=[*first, "$A", end], pair=[*first, "$A", end, "$B:1", end],
                                                            special_tokens=[(t, vocab[t]) for t in {*first, end}])
    if fast.get_vocab_size() != len(vocab):
        raise ValueError(f"its tokenizer came out with {fast.get_vocab_size()} tokens, the GGUF has {len(vocab)}")
    config = {"tokenizer_class": "PreTrainedTokenizerFast", "clean_up_tokenization_spaces": False} | {f"{n}_token": t for n, t in named.items()}
    template = reader.fields.get("tokenizer.chat_template")
    if template is not None:
        config["chat_template"] = str(template.contents())
    fast.save(str(out / "tokenizer.json"))
    said_as = out / "tokenizer_config.json"
    said_as.write_text(json.dumps(config, ensure_ascii=False, indent=1))
    if template is not None and (turns := _turns(out)) is not None:
        said_as.write_text(json.dumps(config | {"chat_turns": turns}, ensure_ascii=False, indent=1))


def _turns(folder: Path) -> dict | None:
    """What the chat template of the tokenizer in [folder] writes around the messages of a chat, found by running it on
    stand-ins, so that a runtime without Jinja can write the same: "begin", the first question, "answer", what the model said,
    "ask", the next question, "last", the model's turn; "system", before and after such a message, when the template has one;
    "end", the token that ends the model's turn. None when it writes a turn otherwise the second time, or fails"""
    from transformers import PreTrainedTokenizerFast
    tokenizer = PreTrainedTokenizerFast.from_pretrained(folder)

    def around(*roles) -> list:
        said = [dict(role=role, content=f"zq{role}{i}qz") for i, role in enumerate(roles)]
        rest, out = tokenizer.apply_chat_template(said, tokenize=False, add_generation_prompt=True, enable_thinking=False), []
        for message in said:
            before, found, rest = rest.partition(message["content"])
            if not found or message["content"] in rest:
                raise ValueError("a message that isn't written once")
            out.append(before)
        return [*out, rest]
    try:
        begin, last = around("user")
        first, answer, ask, end = around("user", "assistant", "user")
        if (first, end) != (begin, last) or around("user", "assistant", "user", "assistant", "user") != [begin, answer, ask, answer, ask, last]:
            return None
    except Exception:  # a template can raise what it likes
        return None
    turns = {"begin": begin, "answer": answer, "ask": ask, "last": last}
    try:
        before, after, *rest = around("system", "user", "assistant", "user")
        if rest == [answer, ask, last]:
            turns["system"] = [before, after]
    except Exception:
        pass  # Gemma's, for one, refuses it
    bos = tokenizer.bos_token
    if bos and tokenizer("a")["input_ids"][:1] == [tokenizer.bos_token_id]:
        # As llama.cpp does: a text begins with it, whether the template says so or not
        turns["begin"] = turns["begin"] if begin.startswith(bos) else bos + begin
        if "system" in turns and not turns["system"][0].startswith(bos):
            turns["system"][0] = bos + turns["system"][0]
    ends = [t for t in tokenizer.all_special_tokens + list(tokenizer.get_added_vocab()) if ask.startswith(t)]
    if ends:
        turns["end"] = max(ends, key=len)
    return turns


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


# What a conversion has on the disk at its fullest, in bytes a parameter: the weights in float16, the .pt2 and the program it
# becomes. Measured on Qwen3 8B in 4 bits, 5.4; a model in 8 bits takes less
DISK = 5.5


def room(parameters: int, folder: Path) -> None:
    """Raises when the disk of [folder] has no room for the conversion of so many [parameters], before anything is written"""
    needs, free = parameters * DISK, shutil.disk_usage(folder).free
    if free < needs:
        raise ValueError(f"its conversion takes up to {needs / 1e9:.1f} GB of disk while it runs, and {free / 1e9:.1f} GB are free where {folder} is: "
                         f"free {(needs - free) / 1e9:.1f} GB more; most of it is given back at the end")


def unpack(source: str, folder: str) -> dict:
    """[source] (a .gguf) as a Hugging Face model in [folder]: its config, tokenizer and weights, a quantized tensor as
    float16 (within a 4,000th of it, far finer than its own steps), a float one as it is."""
    import numpy as np
    import torch
    from accelerate import init_empty_weights
    from gguf import GGMLQuantizationType as Q, GGUFReader
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM
    from . import layers
    from transformers.modeling_gguf_pytorch_utils import TENSOR_PROCESSORS, GGUFTensor, TensorProcessor, get_gguf_hf_weights_map

    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    reader = GGUFReader(source)
    parts = reader.fields.get("split.count")
    if parts is not None and int(parts.contents()) > 1:
        raise ValueError(f"one of {int(parts.contents())} parts of a split GGUF: join them first (llama-gguf-split --merge first.gguf whole.gguf)")
    arch = _arch(reader)
    if arch == "t5encoder":
        raise ValueError("the half of a T5 that reads: it writes no text")
    if arch in ("dflash", "eagle3"):
        raise ValueError("a drafter: it guesses the next words for another, bigger model from what that one computes, and writes nothing by itself")
    pooling = reader.fields.get(f"{arch}.pooling_type")
    if pooling is not None and int(pooling.contents()) != 0:
        kind = "a reranker" if int(pooling.contents()) == 4 else "an embedding model"
        raise ValueError(f"{kind}, which writes no text; an ONNX export of it opens with initModel")
    causal = reader.fields.get(f"{arch}.attention.causal")
    if causal is not None and not causal.contents():
        raise ValueError("a model that reads a text from both sides, to label or measure it, and writes none")
    absent = [k for k in ("block_count", "embedding_length", "attention.head_count") if f"{arch}.{k}" not in reader.fields]
    if absent:
        raise ValueError(f"its header doesn't say {' or '.join(f'{arch}.{k}' for k in absent)}: no language model of llama.cpp's")
    room(sum(int(t.n_elements) for t in reader.tensors), out)
    config, said = _config(source, reader, arch)
    with init_empty_weights():
        try:
            model = AutoModelForSeq2SeqLM.from_config(config) if arch == "t5" else layers.put_in(AutoModelForCausalLM.from_config(config))
        except ValueError:
            raise ValueError(f"a GGUF of the architecture \"{arch}\", which is no causal language model") from None
    head = model.get_output_embeddings()
    tied = {f"{n}.weight" for n, m in model.named_modules() if m is head} if getattr(config, "tie_word_embeddings", False) else set()
    if arch == "t5":
        tied |= {"encoder.embed_tokens.weight", "decoder.embed_tokens.weight"}  # both sides have one table, "shared"
    wanted = {n: tuple(p.shape) for n, p in model.named_parameters() if n not in tied}
    alike = {"qwen35": "qwen3", "mamba": "llama", "k2-horizon": "llama", "falcon-h1": "llama", "granitehybrid": "granite"}
    processor = TENSOR_PROCESSORS.get(_ADDED[arch][2] if arch in _ADDED else arch, TensorProcessor)(config=said)
    # transformers 5.11, which llm2mlx needs, takes the processor as well
    asked = {"processor": processor} if "processor" in inspect.signature(get_gguf_hf_weights_map).parameters else {}
    names = get_gguf_hf_weights_map(model, model_type=alike.get(arch, arch) if arch in _ADDED else None, **asked)

    shard, held, index, unknown = {}, 0, {}, []

    def flush():
        nonlocal shard, held
        if shard:
            file = f"model-{len(set(index.values())):05d}.safetensors"
            save_file(shard, str(out / file), metadata={"format": "pt"})
            index.update({n: file for n in shard})
            shard, held = {}, 0

    for tensor in reader.tensors:
        if tensor.name == "rope_freqs.weight" or tensor.name in _FACTORS:
            continue  # in the config
        if arch == "t5" and tensor.name.endswith("cross_attn_rel_b.weight"):
            continue  # written by some, used by none
        if arch == "qwen35" and tensor.name.startswith("blk.") and int(tensor.name.split(".")[1]) >= config.num_hidden_layers:
            continue  # what guesses ahead
        kept = {"tensors": {}}
        weights = _values(tensor)
        while weights.ndim > 1 and weights.shape[0] == 1:
            weights = weights[0]  # some writers give every tensor four dimensions
        ours = layers.split(tensor.name, weights, config)
        kept["tensors"].update(ours)
        made = GGUFTensor(weights, None, {}) if ours else processor.process(weights=weights, name=tensor.name, tensor_key_mapping=names, parsed_parameters=kept)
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
