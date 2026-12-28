"""amieconv.pictures on a small model of two GGUFs made here. Run with llm2pte's environment."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from gguf import GGUFWriter, TokenType

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from amieconv import llm, pictures  # noqa: E402

WORDS = ["<s>", "</s>", "<image>", "<fake_token_around_image>", "<global-img>", "<row_1_col_1>", "h", "i", "hi"]
TEMPLATE = "{% for m in messages %}{% for c in m.content %}{% if c.type == 'image' %}<image>{% else %}{{ c.text }}{% endif %}{% endfor %}{% endfor %}"
SIDE, PATCH, SCALE, WIDTH, HEADS, INNER, TEXT = 64, 16, 2, 32, 4, 64, 32


def text(path, words=WORDS):
    rng, w = np.random.default_rng(1), GGUFWriter(str(path), "llama")
    w.add_context_length(256); w.add_embedding_length(TEXT); w.add_block_count(1); w.add_feed_forward_length(64)
    w.add_head_count(4); w.add_head_count_kv(2); w.add_layer_norm_rms_eps(1e-5); w.add_rope_freq_base(10000.0)
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("granite-docling"); w.add_token_list(words); w.add_token_merges(["h i"])
    w.add_token_types([TokenType.CONTROL] * (len(words) - 3) + [TokenType.NORMAL] * 3); w.add_bos_token_id(0); w.add_eos_token_id(1)
    w.add_chat_template(TEMPLATE)
    shapes = {"token_embd": (len(words), TEXT), "output_norm": (TEXT,), "blk.0.attn_norm": (TEXT,), "blk.0.ffn_norm": (TEXT,), "blk.0.attn_q": (TEXT, TEXT),
              "blk.0.attn_k": (16, TEXT), "blk.0.attn_v": (16, TEXT), "blk.0.attn_output": (TEXT, TEXT), "blk.0.ffn_gate": (64, TEXT), "blk.0.ffn_up": (64, TEXT), "blk.0.ffn_down": (TEXT, 64)}
    for name, shape in shapes.items():
        w.add_tensor(f"{name}.weight", (rng.normal(size=shape) * 0.1).astype(np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def projector(path, kind="idefics3", crossed=False, width=TEXT):
    """[crossed]: ffn_up and ffn_down under each other's names, as older converters have them"""
    rng, w, plain = np.random.default_rng(2), GGUFWriter(str(path), "clip"), {}
    w.add_string("clip.projector_type", kind); w.add_uint32("clip.vision.projector.scale_factor", SCALE)
    for key, value in dict(image_size=SIDE, patch_size=PATCH, embedding_length=WIDTH, feed_forward_length=INNER, block_count=1).items():
        w.add_uint32(f"clip.vision.{key}", value)
    w.add_uint32("clip.vision.attention.head_count", HEADS); w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
    w.add_array("clip.vision.image_mean", [0.5] * 3); w.add_array("clip.vision.image_std", [0.5] * 3)
    up, down = ("ffn_down", "ffn_up") if crossed else ("ffn_up", "ffn_down")
    shapes = {"mm.model.fc.weight": (width, WIDTH * SCALE ** 2), "v.patch_embd.weight": (WIDTH, 3, PATCH, PATCH), "v.patch_embd.bias": (WIDTH,),
              "v.position_embd.weight": ((SIDE // PATCH) ** 2, WIDTH), "v.post_ln.weight": (WIDTH,), "v.post_ln.bias": (WIDTH,),
              f"v.blk.0.{up}.weight": (INNER, WIDTH), f"v.blk.0.{up}.bias": (INNER,), f"v.blk.0.{down}.weight": (WIDTH, INNER), f"v.blk.0.{down}.bias": (WIDTH,)}
    for n in ("ln1", "ln2"):
        shapes |= {f"v.blk.0.{n}.weight": (WIDTH,), f"v.blk.0.{n}.bias": (WIDTH,)}
    for n in ("attn_q", "attn_k", "attn_v", "attn_out"):
        shapes |= {f"v.blk.0.{n}.weight": (WIDTH, WIDTH), f"v.blk.0.{n}.bias": (WIDTH,)}
    for name, shape in shapes.items():
        plain[name] = (rng.normal(size=shape) * 0.1).astype(np.float32)
        w.add_tensor(name, plain[name])
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return plain


@pytest.mark.parametrize("crossed", [False, True])
def test_the_two_files_are_one_model(tmp_path, crossed):
    from safetensors.torch import load_file
    text(tmp_path / "m.gguf"); plain = projector(tmp_path / "mmproj.gguf", crossed=crossed)
    said = pictures.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "mmproj.gguf"), str(tmp_path / "hf"))
    weights = load_file(tmp_path / "hf/model.safetensors")
    first = plain["v.blk.0.ffn_down.weight" if crossed else "v.blk.0.ffn_up.weight"]
    np.testing.assert_array_equal(weights["model.vision_model.encoder.layers.0.mlp.fc1.weight"].numpy(), first.astype(np.float16))
    np.testing.assert_array_equal(weights["model.connector.modality_projection.proj.weight"].numpy(), plain["mm.model.fc.weight"].astype(np.float16))
    about = json.loads((tmp_path / "hf/pictures.json").read_text())
    assert about == dict(kind="idefics3", side=64, longest=256, tokens=4, mean=[0.5] * 3, std=[0.5] * 3, image=2) and said["architecture"] == "llama"


def test_the_direct_look_is_the_librarys(tmp_path):
    from transformers import Idefics3ForConditionalGeneration
    text(tmp_path / "m.gguf"); projector(tmp_path / "mmproj.gguf")
    pictures.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "mmproj.gguf"), str(tmp_path / "hf"))
    model, tile = Idefics3ForConditionalGeneration.from_pretrained(tmp_path / "hf", dtype=torch.float32).eval(), torch.rand(1, 3, SIDE, SIDE)
    with torch.no_grad():
        seen = model.model.vision_model(pixel_values=tile, patch_attention_mask=torch.ones(1, 4, 4, dtype=torch.bool)).last_hidden_state
        torch.testing.assert_close(pictures._look(model, tile), model.model.connector(seen))


def test_files_not_of_one_model_and_other_projectors_are_refused(tmp_path):
    text(tmp_path / "m.gguf"); text(tmp_path / "plain.gguf", ["<s>", "</s>", "h", "i", "hi"])
    projector(tmp_path / "other.gguf", kind="glm4v"); projector(tmp_path / "wide.gguf", width=48); projector(tmp_path / "ok.gguf")
    for model, beside, why in (("m", "other", "glm4v"), ("m", "wide", "aren't of one model"), ("plain", "ok", "no <image>")):
        with pytest.raises(ValueError, match=why):
            pictures.unpack(str(tmp_path / f"{model}.gguf"), str(tmp_path / f"{beside}.gguf"), str(tmp_path / "hf"))


def test_the_program_answers_as_the_weights_do(tmp_path):
    text(tmp_path / "m.gguf"); projector(tmp_path / "mmproj.gguf")
    source = llm.unpack_pictures(str(tmp_path / "m.gguf"), str(tmp_path / "mmproj.gguf"), str(tmp_path / "hf"))["path"]
    llm.export_pictures(source, str(tmp_path / "m.pte"), max_seq_len=128)
    want = llm.reference_pictures(source, "hi h", str(tmp_path / "tile.bin"))
    assert cosine(str(tmp_path / "m.pte"), want, tmp_path / "tile.bin", SIDE) > 0.99
    assert not list(tmp_path.glob(".pictures*"))


def cosine(program, want, tile, side):
    from executorch.extension.pybindings.portable_lib import _load_for_executorch
    from executorch.kernels import quantized  # noqa: F401
    import executorch.extension.llm.custom_ops.custom_ops  # noqa: F401
    m = _load_for_executorch(program)
    seen = m.run_method("vision_encoder", (torch.from_numpy(np.fromfile(tile, np.float32)).reshape(1, 3, side, side),))[0]
    seen = seen.reshape(-1, seen.shape[-1]).clone()
    embeddings = m.run_method("token_embedding", (torch.tensor([want["ids"]]),))[0].clone()
    embeddings[0, torch.tensor(want["ids"]) == want["image"]] = seen
    got = m.run_method("text_decoder", (embeddings, torch.arange(len(want["ids"]))))[0].reshape(-1, len(want["logits"]))[-1]
    return float(torch.cosine_similarity(got, torch.tensor(want["logits"]), dim=0))
