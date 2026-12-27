"""amieconv.ggufs on small GGUFs made here. Run with llm2pte's environment."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from gguf import GGUFWriter, TokenType

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from amieconv import ggufs, llm  # noqa: E402

PIECES = ["<unk>", "<s>", "</s>", "<0x0A>", "\u2581", "h", "i", "a", "hi", "\u2581hi", "\u2581a"]
KINDS = [TokenType.UNKNOWN, TokenType.CONTROL, TokenType.CONTROL, TokenType.BYTE] + [TokenType.NORMAL] * 7


def llama(path, split=1, four=False, pooling=None, hidden=32, heads=4, kv=2, blocks=2, skip=(), more=None, rope=None, pre=None, theta=10000.0, arch="llama", unsaid=False):
    """A Llama of random weights, as llama.cpp's converter writes one: the heads of q and k permuted; the weights as they were"""
    rng, w, plain = np.random.default_rng(1), GGUFWriter(str(path), arch), {}
    w.add_context_length(256); w.add_embedding_length(hidden); w.add_block_count(blocks); w.add_feed_forward_length(64)
    w.add_head_count(heads); w.add_layer_norm_rms_eps(1e-5); w.add_rope_freq_base(theta); w.add_vocab_size(len(PIECES))
    if not unsaid:
        w.add_head_count_kv(kv)
    if pooling is not None:
        w.add_uint32(f"{arch}.pooling_type", pooling)
    if split > 1:
        w.add_uint16("split.count", split)
    if pre is None:
        w.add_tokenizer_model("llama"); w.add_token_list(PIECES); w.add_token_types(KINDS)
        w.add_token_scores([0.0, 0.0, 0.0, 0.0, -9.0, -8.0, -7.0, -6.0, -1.0, -2.0, -3.0])
    else:
        w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre(pre); w.add_token_list(PIECES); w.add_token_types(KINDS); w.add_token_merges(["h i"])
    w.add_bos_token_id(1); w.add_eos_token_id(2); w.add_chat_template("{{ messages }}")

    def tensor(name, *shape, heads_of=None):
        a = rng.normal(size=shape).astype(np.float32) * 0.1
        plain[name] = a
        if heads_of:
            a = a.reshape(heads_of, 2, shape[0] // heads_of // 2, shape[1]).swapaxes(1, 2).reshape(shape)
        if name not in skip:
            w.add_tensor(name, a.reshape((1,) * (4 - a.ndim) + a.shape) if four else a)

    each = hidden // heads
    tensor("token_embd.weight", len(PIECES), hidden); tensor("output_norm.weight", hidden); tensor("output.weight", len(PIECES), hidden)
    for b in range(blocks):
        tensor(f"blk.{b}.attn_q.weight", hidden, hidden, heads_of=heads); tensor(f"blk.{b}.attn_k.weight", each * kv, hidden, heads_of=kv)
        tensor(f"blk.{b}.attn_v.weight", each * kv, hidden); tensor(f"blk.{b}.attn_output.weight", hidden, hidden)
        tensor(f"blk.{b}.ffn_gate.weight", 64, hidden); tensor(f"blk.{b}.ffn_up.weight", 64, hidden); tensor(f"blk.{b}.ffn_down.weight", hidden, 64)
        tensor(f"blk.{b}.attn_norm.weight", hidden); tensor(f"blk.{b}.ffn_norm.weight", hidden)
    for name, a in (more or {}).items():
        w.add_tensor(name, a)
    if rope is not None:
        w.add_tensor("rope_freqs.weight", rope)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return plain


def test_a_header_without_its_key_value_heads_has_one_a_head(tmp_path):
    from transformers import AutoModelForCausalLM
    plain = llama(tmp_path / "m.gguf", kv=4, unsaid=True)
    ggufs.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))
    q = AutoModelForCausalLM.from_pretrained(str(tmp_path / "hf"), dtype=torch.float32).model.layers[0].self_attn
    assert np.allclose(q.q_proj.weight.detach().numpy(), plain["blk.0.attn_q.weight"]) and np.allclose(q.k_proj.weight.detach().numpy(), plain["blk.0.attn_k.weight"])


def test_the_weights_are_the_ones_it_was_made_of(tmp_path):
    plain = llama(tmp_path / "m.gguf")
    said = ggufs.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))
    assert said["architecture"] == "llama" and said["quantization"] == "F32"
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(tmp_path / "hf").state_dict()
    for ours, theirs in (("blk.1.attn_q", "layers.1.self_attn.q_proj"), ("blk.1.attn_k", "layers.1.self_attn.k_proj"), ("blk.0.ffn_down", "layers.0.mlp.down_proj")):
        np.testing.assert_array_equal(model[f"model.{theirs}.weight"].numpy(), plain[f"{ours}.weight"])


def test_a_tensor_written_with_four_dimensions_is_the_same_one(tmp_path):
    plain = llama(tmp_path / "m.gguf", four=True)
    ggufs.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(tmp_path / "hf").state_dict()
    np.testing.assert_array_equal(model["model.norm.weight"].numpy(), plain["output_norm.weight"])


def test_the_tokenizer_merges_by_score_and_begins_with_bos(tmp_path):
    from tokenizers import Tokenizer
    llama(tmp_path / "m.gguf")
    ggufs.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))
    t = Tokenizer.from_file(str(tmp_path / "hf/tokenizer.json"))
    # "hi" is made before the space joins it, and a newline, of no piece, is its byte
    assert t.encode("hi a").tokens == ["<s>", "\u2581hi", "\u2581a"]
    assert t.encode("a\n", add_special_tokens=False).tokens == ["\u2581a", "<0x0A>"]
    assert t.encode("</s>", add_special_tokens=False).ids[-1] == 2 and t.decode(t.encode("hi a").ids) == "hi a"


def test_what_is_left_out_or_unknown_is_refused(tmp_path):
    llama(tmp_path / "less.gguf", skip=("blk.1.ffn_up.weight",))
    with pytest.raises(ValueError, match="not in the GGUF"):
        ggufs.unpack(str(tmp_path / "less.gguf"), str(tmp_path / "a"))
    llama(tmp_path / "more.gguf", more={"blk.0.attn_q.bias": np.zeros(32, np.float32)})
    with pytest.raises(ValueError, match="no place in the model"):
        ggufs.unpack(str(tmp_path / "more.gguf"), str(tmp_path / "b"))
    for pooling, kind in ((3, "an embedding model"), (4, "a reranker")):
        llama(tmp_path / "vector.gguf", pooling=pooling)
        with pytest.raises(ValueError, match=kind):
            ggufs.unpack(str(tmp_path / "vector.gguf"), str(tmp_path / "e"))
    llama(tmp_path / "part.gguf", split=3)
    with pytest.raises(ValueError, match="one of 3 parts"):
        ggufs.unpack(str(tmp_path / "part.gguf"), str(tmp_path / "d"))
    llama(tmp_path / "cut.gguf", pre="unheard-of")
    with pytest.raises(ValueError, match="unheard-of"):
        ggufs.unpack(str(tmp_path / "cut.gguf"), str(tmp_path / "c"))


def test_llama_3s_rope_scaling_is_put_back(tmp_path):
    from transformers import AutoConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    config = AutoConfig.for_model("llama", hidden_size=32, num_attention_heads=4, rope_theta=500000.0, max_position_embeddings=131072,
                                  rope_scaling=dict(rope_type="llama3", factor=32.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=8192))
    scaled = ROPE_INIT_FUNCTIONS["llama3"](config, "cpu")[0].numpy()
    divisors = (1.0 / 500000.0 ** (np.arange(0, 8, 2) / 8)) / scaled
    llama(tmp_path / "m.gguf", rope=divisors.astype(np.float32), theta=500000.0)
    ggufs.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))
    read = AutoConfig.from_pretrained(tmp_path / "hf")
    np.testing.assert_allclose(ROPE_INIT_FUNCTIONS["llama3"](read, "cpu")[0].numpy(), scaled, rtol=1e-5)


def _whole_way(tmp_path, source, text, tokens):
    llm.export(source, str(tmp_path / "m.pt2"), max_seq_len=tokens, qlinear="8da8w")
    made = llm.lower(str(tmp_path / "m.pt2"), str(tmp_path / "m.pte"))
    assert made["ptd"] == [str(tmp_path / "m.ptd")]
    from executorch.extension.pybindings.portable_lib import _load_for_executorch
    from executorch.kernels import quantized  # noqa: F401
    import executorch.extension.llm.custom_ops.custom_ops  # noqa: F401
    want = llm.reference(source, text)
    ids = want["ids"]
    got = _load_for_executorch(str(tmp_path / "m.pte"), made["ptd"][0]).forward([torch.tensor([ids]), torch.arange(len(ids))])[0][0, -1]
    assert torch.cosine_similarity(got, torch.tensor(want["logits"]), dim=0) > 0.99


def test_a_gguf_through_pt2_answers_as_its_weights_do(tmp_path):
    llama(tmp_path / "m.gguf")
    _whole_way(tmp_path, llm.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))["path"], "hi a hi", 64)


def test_gemmas_words_as_a_bpe_cut_and_fall_back_as_sentencepiece_does(tmp_path):
    from tokenizers import Tokenizer
    llama(tmp_path / "m.gguf", pre="gemma4")
    ggufs.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))
    t = Tokenizer.from_file(str(tmp_path / "hf/tokenizer.json"))
    assert t.encode("hi hi\n").tokens == ["<s>", "hi", "\u2581", "hi", "<0x0A>"] and t.decode(t.encode("hi hi").ids) == "hi hi"


def test_a_rope_scaling_not_llama_3s_is_refused(tmp_path):
    llama(tmp_path / "m.gguf", rope=np.array([1, 2, 3, 4], np.float32), theta=500000.0)
    with pytest.raises(ValueError, match="rope_freqs"):
        ggufs.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))


def test_a_gpt2s_positions_are_as_many_as_it_has(tmp_path):
    rng, w, h = np.random.default_rng(1), GGUFWriter(str(tmp_path / "m.gguf"), "gpt2"), 32
    w.add_context_length(48); w.add_embedding_length(h); w.add_block_count(1); w.add_feed_forward_length(4 * h); w.add_head_count(4); w.add_layer_norm_eps(1e-5)
    words = ["<|endoftext|>", "h", "i", "hi"]
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("gpt-2"); w.add_token_list(words); w.add_token_types([TokenType.CONTROL] + [TokenType.NORMAL] * 3); w.add_token_merges(["h i"])
    w.add_bos_token_id(0); w.add_eos_token_id(0)
    for name, shape in {"token_embd.weight": (4, h), "position_embd.weight": (48, h), "output_norm.weight": (h,), "output_norm.bias": (h,),
                        "blk.0.attn_qkv.weight": (3 * h, h), "blk.0.attn_qkv.bias": (3 * h,), "blk.0.attn_output.weight": (h, h), "blk.0.attn_output.bias": (h,),
                        "blk.0.ffn_up.weight": (4 * h, h), "blk.0.ffn_up.bias": (4 * h,), "blk.0.ffn_down.weight": (h, 4 * h), "blk.0.ffn_down.bias": (h,),
                        "blk.0.attn_norm.weight": (h,), "blk.0.attn_norm.bias": (h,), "blk.0.ffn_norm.weight": (h,), "blk.0.ffn_norm.bias": (h,)}.items():
        w.add_tensor(name, rng.normal(size=shape).astype(np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    ggufs.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))
    from transformers import AutoModelForCausalLM
    assert AutoModelForCausalLM.from_pretrained(tmp_path / "hf").transformer.wpe.weight.shape == (48, h)
    # And it goes the whole way, on standard operators: its attention isn't told the positions the fast kernels need
    _whole_way(tmp_path, str(tmp_path / "hf"), "hi hi h", 48)


def test_what_cant_be_exported_is_refused_before_the_work(tmp_path):
    llama(tmp_path / "l.gguf", arch="lfm2")
    with pytest.raises(ValueError, match="can't trace yet"):
        ggufs.unpack(str(tmp_path / "l.gguf"), str(tmp_path / "hf"))
    w = GGUFWriter(str(tmp_path / "n.gguf"), "nemotron")
    w.add_tensor("encoder.weight", np.zeros((4, 4), np.float32)); w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    with pytest.raises(ValueError, match="nemotron.block_count"):
        ggufs.unpack(str(tmp_path / "n.gguf"), str(tmp_path / "hf"))


def test_llama_3_begins_a_text_though_its_header_doesnt_say(tmp_path):
    from tokenizers import Tokenizer
    for pre, first in (("llama-bpe", ["<s>", "hi"]), ("qwen2", ["hi"])):
        llama(tmp_path / f"{pre}.gguf", pre=pre)
        ggufs.unpack(str(tmp_path / f"{pre}.gguf"), str(tmp_path / pre))
        assert Tokenizer.from_file(str(tmp_path / pre / "tokenizer.json")).encode("hi").tokens == first


def _stored(files):
    """What .ptd files hold: each key's bytes"""
    from executorch.exir._serialize._cord import Cord
    from executorch.extension.flat_tensor.serialize.serialize import FlatTensorSerializer
    held = {}
    for file in files:
        payload = FlatTensorSerializer().deserialize(Cord(Path(file).read_bytes()))
        for key, entry in payload.named_data.items():
            assert key not in held, f"{key} is in two files"
            held[key] = bytes(payload.buffers[entry.buffer_index])
    return held


def test_traced_without_weights_and_cut_in_shards_it_is_the_same_program(tmp_path, monkeypatch):
    from amieconv import paged
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}")  # flatc is there
    llama(tmp_path / "m.gguf")
    ggufs.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))
    llm.export(str(tmp_path / "hf"), str(tmp_path / "a.pt2"), max_seq_len=64, qlinear="8da8w")
    llm.export(str(tmp_path / "hf"), str(tmp_path / "b.pt2"), max_seq_len=64, qlinear="8da8w", fake=False)
    whole, plain = llm.lower(str(tmp_path / "a.pt2"), str(tmp_path / "a.pte")), llm.lower(str(tmp_path / "b.pt2"), str(tmp_path / "b.pte"))
    held = _stored(whole["ptd"])
    assert held and held == _stored(plain["ptd"])
    monkeypatch.setattr(paged, "SHARD", 4096)
    monkeypatch.setattr(paged, "SMALL", 256)  # its weights are small: on pages all the same
    cut = llm._lower(str(tmp_path / "a.pt2"), str(tmp_path / "c.pte"))
    assert len(cut["ptd"]) > 2 and [Path(f).name for f in cut["ptd"][:2]] == ["c.ptd", "c.1.ptd"]
    again = _stored(cut["ptd"])
    assert set(held.values()) <= set(again.values()) and max(Path(f).stat().st_size for f in cut["ptd"]) < sum(map(len, held.values()))
    assert not list(tmp_path.glob(".*")), "nothing is left of its work"


def test_a_big_tensor_is_dequantized_in_slices_to_the_same_values(monkeypatch):
    from types import SimpleNamespace
    from gguf import GGMLQuantizationType as Q, dequantize, quantize
    values = np.random.default_rng(2).normal(size=(37, 64)).astype(np.float32)
    monkeypatch.setattr(ggufs, "SLICED", 512)
    for kind in (Q.Q8_0, Q.Q4_0, Q.F16, Q.BF16):
        data = quantize(values, kind)
        got = ggufs._values(SimpleNamespace(data=data, tensor_type=kind, n_elements=values.size))
        np.testing.assert_array_equal(got.astype(np.float16), dequantize(data, kind).astype(np.float16))
    data = quantize(values * 1e6, Q.Q8_0)  # past float16's largest
    np.testing.assert_array_equal(ggufs._values(SimpleNamespace(data=data, tensor_type=Q.Q8_0, n_elements=values.size)), dequantize(data, Q.Q8_0))
