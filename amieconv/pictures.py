"""A GGUF that reads pictures -> a Hugging Face snapshot -> one ExecuTorch program, in llm2pte's environment.

Such a model is two files: the language model's GGUF, and beside it the projector ("mmproj"), which has the part that looks at
a picture and the matrix that turns what it saw into tokens. [unpack] puts them together as the model transformers has for
them, [export] makes the program, by optimum's own task for such models. It has three methods:

    vision_encoder(pixels of one tile: 1, 3, side, side)  -> the tile as tokens: 1, tokens, width
    token_embedding(ids: 1, n)                            -> 1, n, width
    text_decoder(embeddings: 1, n, width; positions: n)   -> logits: 1, n, vocabulary

pictures.json beside the snapshot's config says how a picture is cut in tiles and what stands for one in the prompt.
Known so far: the projector "idefics3" (Granite Docling, SmolVLM). Another is refused by its name."""
import json
import re
from pathlib import Path

from amieconv import ggufs

KINDS = ("idefics3",)

#: Of a projector's tensors, those of a layer and those of none, as transformers names them
_LAYER = {"ln1": "layer_norm1", "ln2": "layer_norm2", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
          "attn_v": "self_attn.v_proj", "attn_out": "self_attn.out_proj"}
_ALONE = {"mm.model.fc": "model.connector.modality_projection.proj", "v.patch_embd": "model.vision_model.embeddings.patch_embedding",
          "v.position_embd": "model.vision_model.embeddings.position_embedding", "v.post_ln": "model.vision_model.post_layernorm"}


def _named(tensors: dict, wide: int) -> dict:
    """transformers' names of a projector's [tensors]. The two matrices of a layer's perceptron go by their shape ([wide]: its
    inner width): the converters of before 2025's middle wrote them under each other's names"""
    out = {}
    for name, value in tensors.items():
        stem, _, last = name.rpartition(".")
        layer = re.fullmatch(r"v\.blk\.(\d+)\.(\w+)", stem)
        if layer and layer[2] in ("ffn_up", "ffn_down"):
            to = f"model.vision_model.encoder.layers.{layer[1]}.mlp." + ("fc1" if tensors[f"{stem}.weight"].shape[0] == wide else "fc2")
        elif layer and layer[2] in _LAYER:
            to = f"model.vision_model.encoder.layers.{layer[1]}.{_LAYER[layer[2]]}"
        elif stem in _ALONE:
            to = _ALONE[stem]
        else:
            raise ValueError(f"the projector's {name} has no place in the model")
        out[f"{to}.{last}"] = value
    return out


def projector(source: str) -> dict:
    """The kind of [source], a projector's .gguf, and whether [unpack] reads it"""
    from gguf import GGUFReader
    fields = GGUFReader(source).fields
    kind = next((fields[k].contents() for k in ("clip.projector_type", "clip.vision.projector_type") if k in fields), "unknown")
    return {"kind": kind, "read": kind in KINDS}


def unpack(source: str, projector: str, folder: str) -> dict:
    """The language model [source] and its [projector], two .gguf files, as one snapshot in [folder]"""
    import numpy as np
    import torch
    from accelerate import init_empty_weights
    from gguf import GGUFReader
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import Idefics3Config, Idefics3ForConditionalGeneration
    reader = GGUFReader(projector)

    def said(name: str, other=None):
        field = reader.fields.get(f"clip.{name}")
        return other if field is None else field.contents()

    kind = said("projector_type") or said("vision.projector_type")
    if kind not in KINDS:
        raise ValueError(f"its projector is of the kind \"{kind}\"; the kinds read are {', '.join(KINDS)}")
    out = Path(folder)
    text = ggufs.unpack(source, folder)
    of_text = json.loads((out / "config.json").read_text())
    vocabulary = json.loads((out / "tokenizer.json").read_text())
    ids = {**vocabulary["model"]["vocab"], **{t["content"]: t["id"] for t in vocabulary["added_tokens"]}}
    needed = ("<image>", "<fake_token_around_image>", "<global-img>", "<row_1_col_1>")
    if absent := [t for t in needed if t not in ids]:
        raise ValueError(f"its vocabulary has no {', '.join(absent)}: the language model of another projector")
    side, patch, scale = int(said("vision.image_size")), int(said("vision.patch_size")), int(said("vision.projector.scale_factor"))
    wide = int(said("vision.feed_forward_length"))
    vision = dict(hidden_size=int(said("vision.embedding_length")), intermediate_size=wide, num_hidden_layers=int(said("vision.block_count")),
                  num_attention_heads=int(said("vision.attention.head_count")), image_size=side, patch_size=patch,
                  layer_norm_eps=float(said("vision.attention.layer_norm_epsilon")), hidden_act="gelu_pytorch_tanh")
    config = Idefics3Config(vision_config=vision, text_config=of_text, scale_factor=scale, image_token_id=ids["<image>"],
                            tie_word_embeddings=of_text.get("tie_word_embeddings", False), pad_token_id=of_text.get("pad_token_id"))
    with init_empty_weights():
        model = Idefics3ForConditionalGeneration(config)
    wanted = {n: tuple(p.shape) for n, p in model.named_parameters()}
    weights = {}
    for shard in sorted(out.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt") as f:
            for name in f.keys():
                weights[name if name.startswith("lm_head.") else "model.text_model." + name.removeprefix("model.")] = f.get_tensor(name)
    tensors = {t.name: np.asarray(ggufs._values(t)).reshape([int(d) for d in t.shape[::-1]]) for t in reader.tensors}
    for name, value in _named(tensors, wide).items():
        weights[name] = torch.from_numpy(np.array(value, dtype=np.float16))
    wrong = [f"{n} is {tuple(w.shape)}, and the model's {wanted.get(n)}" for n, w in weights.items() if tuple(w.shape) != wanted.get(n)]
    left = [n for n in wanted if n not in weights and not (n == "lm_head.weight" and config.tie_word_embeddings)]
    if wrong or left:
        raise ValueError(f"the two files aren't of one model: {(wrong or [f'no {n}' for n in left])[0]}")
    for old in out.glob("*.safetensors*"):
        old.unlink()
    save_file(weights, str(out / "model.safetensors"), metadata={"format": "pt"})
    config.architectures = ["Idefics3ForConditionalGeneration"]
    config.save_pretrained(folder)
    (out / "pictures.json").write_text(json.dumps(dict(
        kind=kind, side=side, longest=int(said("vision.preproc_image_size", 4 * side)), tokens=(side // patch // scale) ** 2,
        mean=[float(x) for x in said("vision.image_mean")], std=[float(x) for x in said("vision.image_std")], image=ids["<image>"])))
    return {**text, "path": folder, "parameters": text["parameters"] + sum(int(t.n_elements) for t in reader.tensors)}


def _look(self, pixel_values, pixel_attention_mask=None, **_):
    """What Idefics3's get_image_features gives for whole tiles, which is all a program gets: the library first looks at the values
    for padding, which torch.export refuses"""
    model = self.model if hasattr(self, "lm_head") else self
    vision = model.vision_model
    patches = vision.embeddings.patch_embedding(pixel_values.to(vision.embeddings.patch_embedding.weight.dtype)).flatten(2).transpose(1, 2)
    seen = patches + vision.embeddings.position_embedding.weight[None]
    for layer in vision.encoder.layers:
        seen = layer(seen, None)
        seen = seen[0] if isinstance(seen, tuple) else seen
    return model.connector(vision.post_layernorm(seen))


def export(source: str, output: str, max_seq_len: int = 2048, qlinear: str = "8da8w") -> dict:
    """[source], a snapshot of [unpack], as [output], a .pte with the three methods, its matrices in [qlinear]"""
    import shutil
    import time
    import torch
    from unittest import mock
    from optimum.exporters.executorch import integrations, main_export
    from transformers import Idefics3ForConditionalGeneration
    started, out = time.time(), Path(output)
    side = json.loads((Path(source) / "pictures.json").read_text())["side"]
    work = out.with_name(f".pictures-{out.stem}")
    shutil.rmtree(work, ignore_errors=True)
    try:
        with mock.patch.object(Idefics3ForConditionalGeneration, "get_image_features", _look), \
                mock.patch.object(integrations.VisionExportableModule, "prepare_export_inputs", lambda self: (torch.rand(1, 3, side, side), None)):
            main_export(source, task="image-text-to-text", recipe="xnnpack", output_dir=str(work), max_length=max_seq_len,
                        use_custom_sdpa=True, use_custom_kv_cache=True, qlinear=qlinear, qembedding="8w", qlinear_encoder=qlinear)
        next(work.glob("*.pte")).replace(out)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {"pte": str(out), "max_seq_len": max_seq_len, "qlinear": qlinear, "seconds": round(time.time() - started, 1)}


def asked(tokenizer, about: dict, text: str) -> list[int]:
    """The ids of [text] asked about a picture of one tile, in the model's own chat format"""
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}],
                                           tokenize=False, add_generation_prompt=True)
    if prompt.count("<image>") != 1:
        raise ValueError("its chat template has no place for a picture")
    around = "<fake_token_around_image>"
    tile = f"{around}<global-img>{'<image>' * about['tokens']}{around}"
    return tokenizer(prompt.replace("<image>", tile), add_special_tokens=False)["input_ids"]


def reference(source: str, text: str, pixels: str) -> dict:
    """The model in float32 on one tile and [text] about it: the tile's numbers, written to [pixels] (float32, 3 x side x side), the
    ids and the logits after the last of them: what [export]'s program is checked against"""
    import torch
    from transformers import AutoTokenizer, Idefics3ForConditionalGeneration
    about = json.loads((Path(source) / "pictures.json").read_text())
    side = about["side"]
    # Dark bars on white, as a line of print is
    rows, columns = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    tile = torch.where((rows % 64 < 24) & (columns % 23 < 9) & (columns > side // 8), -1.0, 1.0).expand(1, 3, side, side).contiguous()
    tile[0].numpy().tofile(pixels)
    ids = torch.tensor(asked(AutoTokenizer.from_pretrained(source), about, text))
    model = Idefics3ForConditionalGeneration.from_pretrained(source, dtype=torch.float32).eval()
    with torch.no_grad():
        embeddings = model.get_input_embeddings()(ids[None])
        embeddings[0, ids == about["image"]] = _look(model, tile)[0]
        logits = model(inputs_embeds=embeddings, use_cache=False).logits[0, -1]
    return {"ids": ids.tolist(), "image": about["image"], "logits": logits.tolist()}
