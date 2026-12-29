"""amieconv.ggufs on small GGUFs made here. Run with llm2pte's environment."""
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
    llama(tmp_path / "bias.gguf", more={"blk.0.attn_q.bias": np.zeros(32, np.float32)})
    with pytest.raises(ValueError, match="7 weights of the model are not in the GGUF"):  # a Llama with biases, but only one of them
        ggufs.unpack(str(tmp_path / "bias.gguf"), str(tmp_path / "b0"))
    llama(tmp_path / "more.gguf", more={"blk.0.attn_extra.weight": np.zeros(32, np.float32)})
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
    program = _load_for_executorch(str(tmp_path / "m.pte"), made["ptd"][0])

    def last(*parts):
        for start, end in zip((0, *parts), (*parts, len(ids))):
            out = program.forward([torch.tensor([ids[start:end]]), torch.arange(start, end)])[0][0, -1].clone()
        return out
    # Whole, as a chat is read (all, then its last token), and a token at a time, which needs the ones before remembered
    for parts in ((), (len(ids) - 1,), range(1, len(ids))):
        assert torch.cosine_similarity(last(*parts), torch.tensor(want["logits"]), dim=0) > 0.99, parts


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


def _model(path, arch, shapes, words=("<s>", "</s>", "h", "i", "hi"), merges=("h i",), pre="qwen2", heads=4, kv=2, hidden=32, tensors=None, blocks=1, **said):
    """A GGUF of [shapes], random weights, with a byte-level vocabulary; [said]: more of its header, "__" for a dot"""
    rng, w = np.random.default_rng(1), GGUFWriter(str(path), arch)
    w.add_context_length(256); w.add_embedding_length(hidden); w.add_block_count(blocks); w.add_feed_forward_length(64)
    w.add_head_count(heads); w.add_head_count_kv(kv); w.add_layer_norm_rms_eps(1e-5); w.add_rope_freq_base(10000.0)
    for key, value in said.items():
        (w.add_bool if isinstance(value, bool) else w.add_string if isinstance(value, str) else w.add_float32 if isinstance(value, float) else w.add_uint32)(f"{arch}.{key.replace('__', '.')}", value)
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre(pre); w.add_token_list(list(words)); w.add_token_merges(list(merges))
    w.add_token_types([TokenType.CONTROL] * 2 + [TokenType.NORMAL] * (len(words) - 2)); w.add_bos_token_id(0); w.add_eos_token_id(1)
    plain = {n: (rng.normal(size=s) * 0.1).astype(np.float32) for n, s in {"token_embd.weight": (len(words), hidden), "output_norm.weight": (hidden,), **shapes}.items()}
    for name, a in {**plain, **(tensors or {})}.items():
        w.add_tensor(name, a)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return plain


def _qwen3(head, hidden=32, heads=4, kv=2):
    b = {"attn_q": (head * heads, hidden), "attn_k": (head * kv, hidden), "attn_v": (head * kv, hidden), "attn_output": (hidden, head * heads), "attn_q_norm": (head,),
         "attn_k_norm": (head,), "attn_norm": (hidden,), "ffn_norm": (hidden,), "ffn_gate": (64, hidden), "ffn_up": (64, hidden), "ffn_down": (hidden, 64)}
    return {f"blk.0.{n}.weight": s for n, s in b.items()}


@pytest.mark.parametrize("head,said", [(16, dict(attention__key_length=16)), (8, dict(attention__key_length=8)), (8, {})])
def test_a_head_is_of_the_size_the_header_says(tmp_path, head, said):
    # 128 is Qwen3's own, which transformers takes for every one; left out, it is the width over the heads
    from transformers import AutoModelForCausalLM
    plain = _model(tmp_path / "m.gguf", "qwen3", _qwen3(head), **said)
    ggufs.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))
    model = AutoModelForCausalLM.from_pretrained(tmp_path / "hf", dtype=torch.float32)
    assert model.config.head_dim == head
    np.testing.assert_array_equal(model.model.layers[0].self_attn.k_proj.weight.detach().numpy(), plain["blk.0.attn_k.weight"])
    _whole_way(tmp_path, str(tmp_path / "hf"), "hi hi h", 64)


def _phi3(hidden=32, kv=8, heads=4):
    b = {"attn_qkv": (hidden + 2 * kv * 2, hidden), "attn_output": (hidden, hidden), "attn_norm": (hidden,), "ffn_norm": (hidden,), "ffn_up": (128, hidden), "ffn_down": (hidden, 64)}
    return {f"blk.0.{n}.weight": s for n, s in b.items()}


def test_phi_4s_two_lists_of_rope_factors_are_put_back(tmp_path):
    from transformers import AutoConfig, AutoModelForCausalLM
    short, long = np.array([1.0, 1.1, 1.5], np.float32), np.array([1.0, 4.0, 40.0], np.float32)
    said = dict(rope__dimension_count=6, rope__scaling__original_context_length=128, rope__scaling__attn_factor=1.19)
    _model(tmp_path / "m.gguf", "phi3", _phi3(), pre="gpt-4o", tensors={"rope_factors_short.weight": short, "rope_factors_long.weight": long}, **said)
    source = llm.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))["path"]
    turns = AutoModelForCausalLM.from_pretrained(source).model.rotary_emb
    # Six of the eight numbers of a head turn, each frequency over its short divisor, and the waves are scaled
    np.testing.assert_allclose(turns.inv_freq.numpy(), 1 / (short * 10000.0 ** (np.arange(0, 6, 2) / 6)), rtol=1e-5)
    assert turns.attention_scaling == pytest.approx(1.19) and AutoConfig.from_pretrained(source).original_max_position_embeddings == 128
    _whole_way(tmp_path, source, "hi hi h", 128)
    with pytest.raises(RuntimeError, match="past 128"):
        llm.export(source, str(tmp_path / "long.pt2"), max_seq_len=200, qlinear="8da8w")
    _model(tmp_path / "one.gguf", "phi3", _phi3(), pre="gpt-4o", tensors={"rope_factors_long.weight": long}, **said)
    with pytest.raises(ValueError, match="only rope_factors_long"):
        ggufs.unpack(str(tmp_path / "one.gguf"), str(tmp_path / "one"))


def _cut(tmp_path, pre, text, words, merges=()):
    from tokenizers import Tokenizer
    _model(tmp_path / f"{pre}.gguf", "qwen3", _qwen3(8), words=("<s>", "</s>", *words), merges=merges, pre=pre, attention__key_length=8)
    ggufs.unpack(str(tmp_path / f"{pre}.gguf"), str(tmp_path / pre))
    return Tokenizer.from_file(str(tmp_path / pre / "tokenizer.json")).encode(text, add_special_tokens=False).tokens


def test_minicpm5_cuts_the_digits_first_and_takes_whole_words(tmp_path):
    digits = ["1", "2", "3", "4", "12", "123", "34"]
    merges = ["1 2", "12 3", "3 4"]
    assert _cut(tmp_path, "minicpm5", "1234", digits, merges) == ["123", "4"]
    # A word that is a token is that token, though no merge makes it; Qwen's kind has only its merges
    letters = ["a", "b", "c", "ab", "bc"]
    assert _cut(tmp_path, "minicpm5", "ab", letters, ["b c"]) == ["ab"] and _cut(tmp_path, "qwen2", "ab", letters, ["b c"]) == ["a", "b"]


def test_gpt_4os_words_end_where_capitals_begin(tmp_path):
    words, merges = ["a", "B", "c", "aB", "Bc", "/", "\u010a", "/\u010a"], ["a B", "B c", "/ \u010a"]
    assert _cut(tmp_path, "gpt-4o", "aBc/\n", words, merges) == ["a", "Bc", "/\u010a"]


def test_a_few_merges_of_no_piece_are_left_out_and_many_refused():
    vocab = {c: i for i, c in enumerate("abcdefghijklmnop")} | {a + b: 100 + i for i, (a, b) in enumerate((a, b) for a in "abcdefghijk" for b in "abcdefghijk")}
    good = [f"{a} {b}" for a in "abcdefghijk" for b in "abcdefghijk"]
    assert ggufs._merges([*good[:5], "o p", *good[5:]], vocab) == [tuple(m.split(" ")) for m in good]
    with pytest.raises(ValueError, match="2 of its tokenizer's 123 merges"):
        ggufs._merges([*good, "o p", "p o"], vocab)


def _with_an_extreme_layer(tmp_path):
    """A Llama whose second layer reads small values beside one 3,000 times theirs, which it has no use for, and answers loudly"""
    from transformers import AutoModelForCausalLM
    llama(tmp_path / "m.gguf", blocks=3)
    ggufs.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))
    model = AutoModelForCausalLM.from_pretrained(tmp_path / "hf", dtype=torch.float32)
    with torch.no_grad():
        mlp, norm = model.model.layers[1].mlp, model.model.layers[1].post_attention_layernorm
        norm.weight[0] = 3000 * norm.weight.abs().mean()
        mlp.gate_proj.weight[:, 0] = 0; mlp.up_proj.weight[:, 0] = 0
        mlp.gate_proj.weight *= 100; mlp.up_proj.weight *= 100; mlp.down_proj.weight *= 100
    for old in (tmp_path / "hf").glob("*.safetensors*"):
        old.unlink()
    model.save_pretrained(tmp_path / "hf")
    return str(tmp_path / "hf")


def test_the_matrices_that_cant_bear_rounded_inputs_are_found_and_left(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}")  # flatc is there
    source = _with_an_extreme_layer(tmp_path)
    found = llm._delicate(source)
    assert set(found["exact"]) == {"model.layers.1.mlp.gate_proj", "model.layers.1.mlp.up_proj"} and len(found["moved"]) == 3
    assert found["moved"][1] > 100 * max(found["moved"][0], found["moved"][2])
    # With them the program answers as the weights do; without a word of them it doesn't
    _whole_way(tmp_path, source, "hi a hi", 64)
    said = llm.export(source, str(tmp_path / "a.pt2"), max_seq_len=64, qlinear="8da8w")
    assert set(said["exact"]) == set(found["exact"])
    # The real weights put in after the trace are those a model with its weights is traced with
    llm.export(source, str(tmp_path / "b.pt2"), max_seq_len=64, qlinear="8da8w", fake=False)
    a, b = (_stored(llm.lower(str(tmp_path / f"{n}.pt2"), str(tmp_path / f"{n}.pte"))["ptd"]) for n in "ab")
    assert a and a == b


def test_an_ordinary_model_has_none_left_out(tmp_path):
    llama(tmp_path / "m.gguf")
    ggufs.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))
    found = llm._delicate(str(tmp_path / "hf"))
    assert found["exact"] == [] and max(found["moved"]) < llm.MOVED


def test_a_model_that_reads_both_ways_is_refused(tmp_path):
    for causal in (True, False):
        _model(tmp_path / f"{causal}.gguf", "qwen3", _qwen3(8), attention__key_length=8, attention__causal=causal)
    ggufs.unpack(str(tmp_path / "True.gguf"), str(tmp_path / "a"))
    with pytest.raises(ValueError, match="from both sides"):
        ggufs.unpack(str(tmp_path / "False.gguf"), str(tmp_path / "b"))


@pytest.mark.parametrize("tied", [False, True])
def test_the_head_of_a_4_bit_program_is_in_8(tmp_path, monkeypatch, tied):
    import executorch.extension.llm.custom_ops.custom_ops  # noqa: F401  the operators the .pt2 names
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}")  # flatc is there
    llama(tmp_path / "m.gguf", skip=("output.weight",) if tied else ())
    ggufs.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))
    source, held = str(tmp_path / "hf"), {}
    for name, fake in (("a", True), ("b", False)):
        llm.export(source, str(tmp_path / f"{name}.pt2"), max_seq_len=64, qlinear="8da4w", fake=fake)
        weights = {k: v for k, v in torch.export.load(str(tmp_path / f"{name}.pt2")).state_dict.items() if v.dtype == torch.int8}
        head = {k: v for k, v in weights.items() if "lm_head" in k}
        other = [v for k, v in weights.items() if "_proj" in k]
        # torchao keeps 4 bits in an int8: by what the values reach
        assert head and max(int(v.abs().max()) for v in head.values()) > 8 and other and max(int(v.abs().max()) for v in other) <= 8
        held[name] = _stored(llm.lower(str(tmp_path / f"{name}.pt2"), str(tmp_path / f"{name}.pte"))["ptd"])
    assert held["a"] and held["a"] == held["b"]


#: The common part of a small config, and of the header llama.cpp's converter writes of it
_SMALL = dict(vocab_size=5, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=256,
              bos_token_id=0, eos_token_id=1, pad_token_id=None)
_SCALED = dict(embedding_multiplier=12.0, residual_multiplier=0.25, logits_scaling=4.0)
_SAID = dict(embedding_scale=12.0, residual_scale=0.25, logit_scale=4.0)


def _swapped(a, heads):
    """llama.cpp's order of a head's rows, the halves of a turned pair next to each other"""
    return a.reshape(heads, 2, a.shape[0] // heads // 2, *a.shape[1:]).swapaxes(1, 2).reshape(a.shape)


@pytest.mark.parametrize("arch,kind,config,said,swaps", [
    ("granite", "granite", dict(_SCALED, attention_multiplier=0.02, num_key_value_heads=2), dict(_SAID, attention__scale=0.02), True),
    ("minicpm", "granite", dict(_SCALED, attention_multiplier=8 ** -0.5, num_key_value_heads=2), _SAID, True),
    ("olmo", "olmo", dict(num_key_value_heads=2, clip_qkv=0.2), dict(attention__clamp_kqv=0.2), True),
    ("ernie4_5", "ernie4_5", dict(num_key_value_heads=2, head_dim=16, tie_word_embeddings=False), dict(attention__key_length=16), False),
    ("exaone4", "exaone4", dict(num_key_value_heads=2, head_dim=8, sliding_window=None, layer_types=["full_attention"] * 2), {}, False),
    ("hunyuan-dense", "hunyuan_v1_dense", dict(num_key_value_heads=2, head_dim=16), dict(attention__key_length=16), False),
    ("gptneox", "gpt_neox", dict(rotary_pct=0.25), dict(rope__dimension_count=2, use_parallel_residual=True, attention__layer_norm_epsilon=1e-5), False),
    ("bloom", "bloom", dict(layer_norm_epsilon=1e-5, tie_word_embeddings=True), dict(attention__layer_norm_epsilon=1e-5), False),
    ("k2-horizon", "llama", dict(num_key_value_heads=2, head_dim=16, max_position_embeddings=256, rope_scaling=dict(rope_type="yarn", factor=4.0, original_max_position_embeddings=64, beta_fast=128.0, beta_slow=4.0, attention_factor=1.2)),
     dict(attention__key_length=16, rope__scaling__type="yarn", rope__scaling__factor=4.0, rope__scaling__original_context_length=64, rope__scaling__yarn_beta_fast=128.0, rope__scaling__yarn_beta_slow=4.0, rope__scaling__yarn_attn_factor=1.2), False),
    ("llama", "llama", dict(num_key_value_heads=2, attention_bias=True), {}, True),
    ("llama", "llama", dict(num_key_value_heads=2, rope_scaling=dict(rope_type="linear", factor=4.0)), dict(rope__scaling__type="linear", rope__scaling__factor=4.0), True),
    ("qwen2", "qwen2", dict(num_key_value_heads=2, max_position_embeddings=256, rope_scaling=dict(rope_type="yarn", factor=4.0, original_max_position_embeddings=64)),
     dict(rope__scaling__type="yarn", rope__scaling__factor=4.0, rope__scaling__original_context_length=64), False),
])
def test_an_architecture_comes_back_with_the_answers_it_had(tmp_path, arch, kind, config, said, swaps):
    """A model of transformers written as llama.cpp's converter does, and read back: the same logits"""
    from gguf import MODEL_ARCH_NAMES, get_tensor_name_map
    from transformers import AutoConfig, AutoModelForCausalLM
    torch.manual_seed(1)
    model = AutoModelForCausalLM.from_config(AutoConfig.for_model(kind, **{**_SMALL, "rms_norm_eps": 1e-5, "rope_theta": 10000.0, **config})).eval()
    names = get_tensor_name_map(next(k for k, v in MODEL_ARCH_NAMES.items() if v == {"k2-horizon": "llama"}.get(arch, arch)), 2)
    tied = bool(model.config.tie_word_embeddings)
    w = GGUFWriter(str(tmp_path / "m.gguf"), arch)
    w.add_context_length(256); w.add_embedding_length(32); w.add_block_count(2); w.add_feed_forward_length(64)
    w.add_head_count(4); w.add_layer_norm_rms_eps(1e-5); w.add_rope_freq_base(10000.0)
    if "num_key_value_heads" in config:
        w.add_head_count_kv(2)
    for key, value in said.items():
        {bool: w.add_bool, float: w.add_float32, int: w.add_uint32, str: w.add_string}[type(value)](f"{arch}.{key.replace('__', '.')}", value)
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("gpt-2"); w.add_token_list(["<s>", "</s>", "h", "i", "hi"]); w.add_token_merges(["h i"])
    w.add_token_types([TokenType.CONTROL] * 2 + [TokenType.NORMAL] * 3); w.add_bos_token_id(0); w.add_eos_token_id(1)
    for name, p in model.state_dict().items():
        a = p.detach().float().numpy()
        base, _, end = name.rpartition(".")
        if (to := names.get_name(base) or names.get_name(base.removeprefix("transformer."))) is None or tied and to == "output":
            continue
        if swaps and to.endswith(("attn_q", "attn_k")):
            a = _swapped(a, 4 if to.endswith("attn_q") else 2)
        if to.endswith("attn_qkv"):
            a = np.concatenate([a.reshape(4, 3, 8, *a.shape[1:])[:, i].reshape(32, *a.shape[1:]) for i in range(3)])
        w.add_tensor(f"{to}.{end}", np.ascontiguousarray(a))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    source = ggufs.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))["path"]
    back = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32).eval()
    ids = torch.tensor([[0, 2, 3, 4, 2, 2, 3, 4, 4, 3, 2, 4]])
    with torch.no_grad():
        np.testing.assert_allclose(back(ids).logits.numpy(), model(ids).logits.numpy(), atol=1e-5)
    if arch in ggufs._ADDED or arch == "bloom":
        _whole_way(tmp_path, source, "hi hi h", 64)


@pytest.mark.parametrize("layers,heads,scale", [(2, 4, 16), (62, 4, 8)])
def test_a_gemma_scales_by_its_head_and_the_27b_by_its_width(tmp_path, layers, heads, scale):
    # and its 4B and up have their far layers, not the near ones, turn eight times as slow
    from gguf import GGUFReader
    _model(tmp_path / "m.gguf", "gemma3", {}, heads=heads, attention__key_length=16, attention__sliding_window=8, rope__scaling__type="linear", rope__scaling__factor=8.0, blocks=layers)
    reader = GGUFReader(tmp_path / "m.gguf")
    config, _ = ggufs._config(str(tmp_path / "m.gguf"), reader, "gemma3")
    assert config.query_pre_attn_scalar == scale and config.head_dim == 16
    assert config.rope_parameters["full_attention"]["factor"] == 8.0 and config.rope_parameters["sliding_attention"]["rope_type"] == "default"


@pytest.mark.parametrize("arch,said", [("llama", {}), ("granitemoe", dict(_SAID, attention__scale=0.02))])
def test_a_mixture_of_experts_answers_as_transformers_own(tmp_path, arch, said):
    """Every expert run and weighed, against transformers' class, which runs those chosen"""
    from transformers import AutoConfig, AutoModelForCausalLM
    heads, many, inner, hidden = 4, 3, 64, 32
    b = {"attn_q": (hidden, hidden), "attn_k": (16, hidden), "attn_v": (16, hidden), "attn_output": (hidden, hidden), "attn_norm": (hidden,), "ffn_norm": (hidden,),
         "ffn_gate_inp": (many, hidden), "ffn_gate_exps": (many, inner, hidden), "ffn_up_exps": (many, inner, hidden), "ffn_down_exps": (many, hidden, inner)}
    plain = _model(tmp_path / "m.gguf", arch, {f"blk.0.{n}.weight": s for n, s in b.items()}, pre="gpt-2", expert_count=many, expert_used_count=2, **said)
    source = llm.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))["path"]
    config = dict(_SMALL, num_hidden_layers=1, num_key_value_heads=2, num_local_experts=many, num_experts_per_tok=2, rope_theta=10000.0, rms_norm_eps=1e-5, tie_word_embeddings=True)
    own = AutoModelForCausalLM.from_config(AutoConfig.for_model("granitemoe", **config, **_SCALED, attention_multiplier=0.02) if arch == "granitemoe" else AutoConfig.for_model("mixtral", **config)).eval()
    w = {n.removeprefix("blk.0.").removesuffix(".weight"): torch.from_numpy(a) for n, a in plain.items()}
    turned = lambda a, n: torch.from_numpy(np.ascontiguousarray(a.numpy().reshape(n, a.shape[0] // n // 2, 2, -1).swapaxes(1, 2).reshape(a.shape)))
    layer = own.model.layers[0]
    both = torch.cat([w["ffn_gate_exps"], w["ffn_up_exps"]], dim=1)
    part = layer.block_sparse_moe if arch == "granitemoe" else layer.mlp
    puts = [(own.model.embed_tokens.weight, w["token_embd"]), (own.model.norm.weight, w["output_norm"]), (layer.input_layernorm.weight, w["attn_norm"]),
            (layer.post_attention_layernorm.weight, w["ffn_norm"]), (layer.self_attn.q_proj.weight, turned(w["attn_q"], heads)), (layer.self_attn.k_proj.weight, turned(w["attn_k"], 2)),
            (layer.self_attn.v_proj.weight, w["attn_v"]), (layer.self_attn.o_proj.weight, w["attn_output"]),
            *([(part.router.layer.weight, w["ffn_gate_inp"]), (part.input_linear.weight, both), (part.output_linear.weight, w["ffn_down_exps"])] if arch == "granitemoe" else
              [(part.gate.weight, w["ffn_gate_inp"]), (part.experts.gate_up_proj, both), (part.experts.down_proj, w["ffn_down_exps"])])]
    ids = torch.tensor([[0, 2, 3, 4, 2, 2, 3]])
    with torch.no_grad():
        for to, value in puts:
            to.copy_(value)
        want = own(ids).logits
        model = llm._empty(source, AutoConfig.from_pretrained(source))
        stream = llm._Streamed(source, model)
        assert stream.layers()[0] == "model.layers"
        stream.load("", model)
        np.testing.assert_allclose(model.eval()(ids).logits.numpy(), want.numpy(), atol=1e-5)
    _whole_way(tmp_path, source, "hi hi h", 64)


def test_lfm2_remembers_the_tokens_before_and_forgets_them_at_a_new_text(tmp_path):
    from gguf import MODEL_ARCH_NAMES, get_tensor_name_map
    from transformers import AutoConfig, AutoModelForCausalLM, StaticCache
    torch.manual_seed(1)
    kinds = ["conv", "full_attention", "conv"]
    own = AutoModelForCausalLM.from_config(AutoConfig.for_model("lfm2", **dict(_SMALL, num_hidden_layers=3), num_key_value_heads=2, layer_types=kinds, conv_L_cache=3,
                                                                block_auto_adjust_ff_dim=False, norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True)).eval()
    names = get_tensor_name_map(next(k for k, v in MODEL_ARCH_NAMES.items() if v == "lfm2"), 3)
    w = GGUFWriter(str(tmp_path / "m.gguf"), "lfm2")
    w.add_context_length(256); w.add_embedding_length(32); w.add_block_count(3); w.add_feed_forward_length(64); w.add_head_count(4); w.add_head_count_kv([0, 2, 0])
    w.add_layer_norm_rms_eps(1e-5); w.add_rope_freq_base(10000.0); w.add_uint32("lfm2.shortconv.l_cache", 3); w.add_vocab_size(5)
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("lfm2"); w.add_token_list(["<s>", "</s>", "h", "i", "hi"]); w.add_token_merges(["h i"])
    w.add_token_types([TokenType.CONTROL] * 2 + [TokenType.NORMAL] * 3); w.add_bos_token_id(0); w.add_eos_token_id(1)
    for name, p in own.state_dict().items():
        base, _, end = name.rpartition(".")
        if base != "lm_head":
            a = p.numpy()
            w.add_tensor(f"{names.get_name(base)}.{end}", np.ascontiguousarray(a[:, 0] if a.ndim == 3 else a))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    source = llm.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))["path"]
    model = llm._empty(source, AutoConfig.from_pretrained(source))
    llm._Streamed(source, model).load("", model)
    one, two = torch.tensor([[0, 2, 3, 4, 2, 2, 3, 4]]), torch.tensor([[0, 4, 4, 3, 2]])
    cache = StaticCache(config=model.config, max_cache_len=32)
    with torch.no_grad():
        for ids in (one, two):
            want = own(ids, use_cache=False).logits
            np.testing.assert_allclose(model.eval()(ids, use_cache=False).logits.numpy(), want.numpy(), atol=1e-5)
            cache.reset()
            for start, end in ((0, 4), (4, 5), (5, ids.shape[1])):  # in parts, as a program reads: many, then one by one
                if end > start:
                    part = model(ids[:, start:end], past_key_values=cache, cache_position=torch.arange(start, end), use_cache=True).logits
                    np.testing.assert_allclose(part.numpy(), want[:, start:end].numpy(), atol=1e-5)
    _whole_way(tmp_path, source, "hi hi h", 64)


@pytest.mark.parametrize("joined", [False, True])
def test_qwen_35_answers_as_in_the_transformers_that_has_it(tmp_path, joined):
    """tests/data/qwen35.npz: a small Qwen 3.5 of random weights, by a GGUF's names, and its logits, made with transformers 5.27"""
    from transformers import AutoConfig, StaticCache
    data = dict(np.load(ROOT / "tests" / "data" / "qwen35.npz"))
    want, ids = data.pop("logits"), torch.from_numpy(data.pop("ids"))
    w = GGUFWriter(str(tmp_path / "m.gguf"), "qwen35")
    w.add_context_length(256); w.add_embedding_length(32); w.add_block_count(5 if joined else 4); w.add_feed_forward_length(64); w.add_head_count(4); w.add_head_count_kv(2)
    w.add_layer_norm_rms_eps(1e-6); w.add_rope_freq_base(10000.0); w.add_key_length(16)
    for key, value in {"rope.dimension_count": 4, "ssm.conv_kernel": 4, "ssm.state_size": 8, "ssm.group_count": 2, "ssm.time_step_rank": 4, "ssm.inner_size": 32}.items():
        w.add_uint32(f"qwen35.{key}", value)
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("qwen35"); w.add_token_list(["<s>", "</s>", "h", "i", "hi"]); w.add_token_merges(["h i"])
    w.add_token_types([TokenType.CONTROL] * 2 + [TokenType.NORMAL] * 3); w.add_eos_token_id(1)
    if joined:  # as newer files have it: matrices of the same input in one, and a layer more, that guesses ahead
        for block in range(3):
            for both, (above, below) in {"attn_qkv_gate": ("attn_qkv", "attn_gate"), "ssm_beta_alpha": ("ssm_beta", "ssm_alpha")}.items():
                data[f"blk.{block}.{both}.weight"] = np.concatenate([data.pop(f"blk.{block}.{n}.weight") for n in (above, below)])
        data["blk.4.attn_norm.weight"], data["blk.4.nextn.eh_proj.weight"] = np.ones(32, np.float32), np.ones((32, 64), np.float32)
        w.add_uint32("qwen35.nextn_predict_layers", 1)
    for name, a in data.items():
        w.add_tensor(name, a)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    source = llm.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))["path"]
    model = llm._empty(source, AutoConfig.from_pretrained(source))
    llm._Streamed(source, model).load("", model)
    cache = StaticCache(config=model.config, max_cache_len=32)
    with torch.no_grad():
        np.testing.assert_allclose(model.eval()(ids, use_cache=False).logits.numpy(), want, atol=1e-4)
        for _ in range(2):  # the second time after the first: a new text remembers nothing
            cache.reset()
            for start, end in ((0, 5), (5, 6), (6, 10)):
                part = model(ids[:, start:end], past_key_values=cache, cache_position=torch.arange(start, end), use_cache=True).logits
                np.testing.assert_allclose(part.numpy(), want[:, start:end], atol=1e-4)
    _whole_way(tmp_path, source, "hi hi h", 64)


_MAMBA2 = dict(mamba_d_state=8, mamba_d_conv=4, mamba_n_groups=2, mamba_n_heads=4, mamba_d_head=16, mamba_expand=2)


@pytest.mark.parametrize("arch,kind,config,said", [
    ("mamba", "mamba", dict(state_size=8, conv_kernel=4, expand=2, time_step_rank=3, layer_norm_epsilon=1e-5, tie_word_embeddings=True, use_mambapy=False),
     dict(rank=3, groups=None)),
    ("falcon-h1", "falcon_h1", dict(_MAMBA2, mamba_d_ssm=64, num_key_value_heads=2, head_dim=8, rms_norm_eps=1e-5, rope_theta=10000.0, mamba_rms_norm=False), dict(rank=4, groups=2, kv=2)),
    ("granitehybrid", "granitemoehybrid", dict(_MAMBA2 | dict(mamba_n_groups=1), **_SCALED, attention_multiplier=0.02, num_key_value_heads=2, rms_norm_eps=1e-5, num_local_experts=0, num_experts_per_tok=0,
                                               shared_intermediate_size=64, layer_types=["mamba", "attention"], position_embedding_type="nope", tie_word_embeddings=True),
     dict(rank=4, groups=1, kv=[0, 2])),
])
def test_a_running_state_answers_as_transformers_own(tmp_path, arch, kind, config, said):
    from transformers import AutoConfig, AutoModelForCausalLM, StaticCache
    torch.manual_seed(1)
    own = AutoModelForCausalLM.from_config(AutoConfig.for_model(kind, **{**_SMALL, **({"intermediate_size": 64} if arch != "mamba" else {}), **config})).eval()
    with torch.no_grad():
        for p in own.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    w = GGUFWriter(str(tmp_path / "m.gguf"), arch)
    w.add_context_length(256); w.add_embedding_length(32); w.add_block_count(2); w.add_feed_forward_length(0 if arch == "mamba" else 64)
    w.add_head_count(0 if arch == "mamba" else 4); w.add_layer_norm_rms_eps(1e-5); w.add_rope_freq_base(10000.0)
    if "kv" in said:
        w.add_head_count_kv(said["kv"]); w.add_key_length(8)
    for key, value in {"conv_kernel": 4, "inner_size": 64, "state_size": 8, "time_step_rank": said["rank"], "group_count": said["groups"]}.items():
        if value is not None:
            w.add_uint32(f"{arch}.ssm.{key}", value)
    if arch == "granitehybrid":
        w.add_rope_scaling_finetuned(False)
        for key, value in dict(_SAID, attention__scale=0.02).items():
            w.add_float32(f"{arch}.{key.replace('__', '.')}", value)
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("gpt-2"); w.add_token_list(["<s>", "</s>", "h", "i", "hi"]); w.add_token_merges(["h i"])
    w.add_token_types([TokenType.CONTROL] * 2 + [TokenType.NORMAL] * 3); w.add_bos_token_id(0); w.add_eos_token_id(1)
    names = {"in_proj": "ssm_in", "x_proj": "ssm_x", "dt_proj": "ssm_dt", "out_proj": "ssm_out", "conv1d": "ssm_conv1d", "norm": "attn_norm", "q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v",
             "o_proj": "attn_output", "gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down", "input_layernorm": "attn_norm", "pre_ff_layernorm": "ffn_norm",
             "post_attention_layernorm": "ffn_norm", "output_linear": "ffn_down"}
    for name, p in own.state_dict().items():
        a, parts = p.numpy(), name.split(".")
        if "layers" not in parts:
            if parts[0] == "lm_head" and arch != "falcon-h1":
                continue
            w.add_tensor("output.weight" if parts[0] == "lm_head" else "token_embd.weight" if "embed" in parts[-2] else "output_norm.weight", a)
            continue
        at, of = f"blk.{parts[parts.index('layers') + 1]}", parts[-2]
        if parts[-1] == "A_log":
            a = -np.exp(a)
            w.add_tensor(f"{at}.ssm_a", a if a.ndim == 2 else a[:, None])
        elif parts[-1] == "D":
            w.add_tensor(f"{at}.ssm_d", a if arch == "mamba" else a[:, None])
        elif parts[-1] == "dt_bias":
            w.add_tensor(f"{at}.ssm_dt.bias", a)
        elif of == "input_linear":
            w.add_tensor(f"{at}.ffn_gate.weight", np.ascontiguousarray(a[:64])); w.add_tensor(f"{at}.ffn_up.weight", np.ascontiguousarray(a[64:]))
        elif of == "norm" and parts[-3] == "mamba":
            w.add_tensor(f"{at}.ssm_norm.weight", a.reshape(said["groups"], -1))
        else:
            a = a[:, 0] if a.ndim == 3 else _swapped(a, 4 if of == "q_proj" else 2) if arch == "granitehybrid" and of in ("q_proj", "k_proj") else a
            w.add_tensor(f"{at}.ffn_norm" if arch == "falcon-h1" and of == "pre_ff_layernorm" else f"{at}.{names[of]}.{parts[-1]}", np.ascontiguousarray(a))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    source = llm.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))["path"]
    model = llm._empty(source, AutoConfig.from_pretrained(source))
    llm._Streamed(source, model).load("", model)
    ids, cache = torch.tensor([[0, 2, 3, 4, 2, 2, 3, 4, 4, 3]]), StaticCache(config=model.config, max_cache_len=32)
    with torch.no_grad():
        want = own(ids, use_cache=False).logits.numpy()
        np.testing.assert_allclose(model.eval()(ids, use_cache=False).logits.numpy(), want, atol=1e-4)
        for _ in range(2):
            cache.reset()
            for start, end in ((0, 5), (5, 6), (6, 10)):
                part = model(ids[:, start:end], past_key_values=cache, cache_position=torch.arange(start, end), use_cache=True).logits
                np.testing.assert_allclose(part.numpy(), want[:, start:end], atol=1e-4)
    _whole_way(tmp_path, source, "hi hi h", 64)


@pytest.mark.parametrize("merges,cut", [(["1 9"], ["19", "19"]), (["h i"], ["1", "9", "1", "9"])])
def test_a_cut_not_said_is_told_by_the_digits(tmp_path, merges, cut):
    """Qwen's words part every two digits, so a vocabulary that joins them was made with GPT-2's"""
    from types import SimpleNamespace
    from tokenizers import Tokenizer
    said = {"model": "gpt2", "pre": "default", "tokens": ["1", "9", "19", "h", "i", "hi"], "merges": merges, "token_type": [1] * 6}
    reader = SimpleNamespace(fields={f"tokenizer.ggml.{k}": SimpleNamespace(contents=lambda v=v: v) for k, v in said.items()})
    ggufs._tokenizer(reader, "qwen3", tmp_path)
    assert Tokenizer.from_file(str(tmp_path / "tokenizer.json")).encode("1919").tokens == cut


def _said_by(tmp_path, template, **more):
    from types import SimpleNamespace
    said = {"model": "gpt2", "pre": "gpt-2", "tokens": ["<s>", "</s>", "<U>", "<A>", "a"], "merges": [], "token_type": [3, 3, 3, 3, 1], "bos_token_id": 0, "eos_token_id": 1, "chat_template": template, **more}
    ggufs._tokenizer(SimpleNamespace(fields={f"tokenizer.{'' if k == 'chat_template' else 'ggml.'}{k}": SimpleNamespace(contents=lambda v=v: v) for k, v in said.items()}), "llama", tmp_path)
    return json.loads((tmp_path / "tokenizer_config.json").read_text()).get("chat_turns")


def test_what_a_chat_template_writes_around_a_message_is_kept(tmp_path):
    one = ("{% for m in messages %}{% if m.role == 'user' %}<U>{{ m.content }}{% elif m.role == 'assistant' %}<A>{{ m.content }}</s>{% else %}{{ raise_exception('no system') }}{% endif %}{% endfor %}"
           "{% if add_generation_prompt %}<A>{% if enable_thinking is defined and not enable_thinking %}<think></think>{% endif %}{% endif %}")
    assert _said_by(tmp_path, one) == {"begin": "<U>", "answer": "<A>", "ask": "</s><U>", "last": "<A><think></think>", "end": "</s>"}
    assert _said_by(tmp_path, one, add_bos_token=True)["begin"] == "<s><U>"
    two = one.replace("{{ raise_exception('no system') }}", "{{ m.content }}\n\n")
    assert _said_by(tmp_path, two)["system"] == ["", "\n\n<U>"]
    # One that writes the first turn otherwise than the next ones, one that says a message twice, one that can't be run
    assert _said_by(tmp_path, "{% for m in messages %}[{{ loop.index }}]{{ m.content }}{% endfor %}") is None
    assert _said_by(tmp_path, "{% for m in messages %}{{ m.content }}{{ m.content }}{% endfor %}") is None
    assert _said_by(tmp_path, "{% for %}") is None


def test_a_scaling_nobody_reads_is_refused(tmp_path):
    _model(tmp_path / "m.gguf", "qwen3", _qwen3(8), rope__scaling__type="su", rope__scaling__factor=4.0, attention__key_length=8)
    with pytest.raises(ValueError, match='the way of "su"'):
        ggufs.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))


def test_the_added_words_are_cut_as_their_own_tokenizers_do(tmp_path):
    letters = ["a", "b", "1", "2", "3", "4", "12", "123", "34", "ab", "."]
    merges = ["1 2", "12 3", "3 4", "a b"]
    assert _cut(tmp_path, "hunyuan-dense", "ab1234", letters, merges) == ["ab", "123", "4"]
    assert _cut(tmp_path, "deepseek-coder", "ab1234", letters, merges) == ["ab", "1", "2", "3", "4"]
    assert _cut(tmp_path, "bloom", "ab.1234", letters, merges) == ["ab", ".", "123", "4"]


def test_what_only_helps_another_model_and_a_k2_of_experts_are_refused_and_why(tmp_path):
    for arch, said, why in (("dflash", {}, "a drafter"), ("k2-horizon", dict(expert_count=4), "mixture of experts"), ("k2-horizon", dict(attention__group_norm_groups=8), "norms in groups")):
        _model(tmp_path / "m.gguf", arch, {}, **said)
        with pytest.raises(ValueError, match=why):
            ggufs.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))


@pytest.mark.parametrize("gated,tied", [(True, False), (False, True)])
def test_a_t5_reads_with_one_half_and_writes_with_the_other(tmp_path, gated, tied):
    """transformers' own T5, written as llama.cpp's converter does: Flan's (gated, a head of its own, SentencePiece's likeliest
    pieces) and the first T5's (tied, as many layers more on one side, here with a byte-level vocabulary)"""
    from amieconv import pairs
    from gguf import MODEL_ARCH, get_tensor_name_map
    from tokenizers import Tokenizer
    from transformers import AutoConfig, T5ForConditionalGeneration
    torch.manual_seed(1)
    words = ["<pad>", "</s>", "<unk>", "▁", "▁hi", "h", "i", "▁the", "the", *(f"<0x{b:02X}>" for b in range(256))] if gated else ["<pad>", "</s>", "<s>", "h", "i", "hi", "Ġ", "Ġhi", "x"]
    config = AutoConfig.for_model("t5", vocab_size=len(words), d_model=32, d_kv=16, d_ff=64, num_layers=2, num_decoder_layers=2 if gated else 1, num_heads=4, dropout_rate=0.0,
                                  feed_forward_proj="gated-gelu" if gated else "relu", tie_word_embeddings=tied, decoder_start_token_id=0, relative_attention_num_buckets=32)
    model = T5ForConditionalGeneration(config).eval()
    names, w = get_tensor_name_map(MODEL_ARCH.T5, 2), GGUFWriter(str(tmp_path / "m.gguf"), "t5")
    w.add_context_length(64); w.add_embedding_length(32); w.add_block_count(2); w.add_feed_forward_length(64); w.add_head_count(4); w.add_key_length(16); w.add_value_length(16)
    w.add_layer_norm_eps(1e-6); w.add_layer_norm_rms_eps(1e-6); w.add_relative_attn_buckets_count(32); w.add_decoder_start_token_id(0)
    if not gated:
        w.add_uint32("t5.decoder_block_count", 1)
    w.add_tokenizer_model("t5" if gated else "gpt2"); w.add_tokenizer_pre("default" if gated else "gpt-2"); w.add_token_list(words)
    w.add_token_types([TokenType.CONTROL, TokenType.CONTROL, TokenType.UNKNOWN if gated else TokenType.CONTROL] + [TokenType.BYTE if word.startswith("<0x") else TokenType.NORMAL for word in words[3:]])
    if gated:
        w.add_token_scores([0.0, 0.0, 0.0, -2.0, -3.0, -4.0, -4.0, -3.0, -5.0] + [0.0] * 256); w.add_unk_token_id(2); w.add_add_space_prefix(True); w.add_remove_extra_whitespaces(True)
    else:
        w.add_token_merges(["h i", "Ġ hi"]); w.add_bos_token_id(2); w.add_add_bos_token(True)
    w.add_eos_token_id(1); w.add_pad_token_id(0); w.add_add_eos_token(True)
    for name, p in model.state_dict().items():
        if name.endswith("embed_tokens.weight") or tied and name == "lm_head.weight":
            continue
        base, _, end = name.rpartition(".")
        w.add_tensor(f"{names.get_name(base)}.{end}", p.detach().float().numpy())
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    source = llm.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "hf"))["path"]
    cut = Tokenizer.from_file(source + "/tokenizer.json")
    ids = cut.encode("  hi  the" if gated else "hi hi").ids
    if gated:  # what the vocabulary lacks is written in bytes, and read back as it was
        assert cut.encode("hi é").ids == [4, 3, 9 + 0xC3, 9 + 0xA9, 1] and cut.decode([4, 3, 9 + 0xC3, 9 + 0xA9, 9 + 0x0A, 7]) == "hi é\n the"
    assert ids == ([4, 7, 1] if gated else [2, 5, 7, 1])
    back, start = pairs._model(source), torch.tensor([[0, 3, 4, 5]])
    with torch.no_grad():
        np.testing.assert_allclose(back(input_ids=torch.tensor([ids]), decoder_input_ids=start).logits.numpy(), model(input_ids=torch.tensor([ids]), decoder_input_ids=start).logits.numpy(), atol=1e-5)
    want, made = llm.reference_pair(source), llm.export_pair(source, str(tmp_path / "m.pte"), 32)
    assert len(want["written"]) == pairs.STEPS and want["written"][0] == 0
    from executorch.extension.pybindings.portable_lib import _load_for_executorch
    from executorch.kernels import quantized  # noqa: F401
    program = _load_for_executorch(made["pte"], *made["ptd"])
    # Twice: a second text is written as if the first had not been
    for _ in range(2):
        read = program.run_method("text_encoder", (torch.tensor([want["ids"]]),))[0].clone()
        for i, token in enumerate(want["written"]):
            logits = program.run_method("text_decoder", (torch.tensor([[token]]), read, torch.tensor([i])))[0].clone().view(-1)
        assert torch.cosine_similarity(logits, torch.tensor(want["logits"]), dim=0) > 0.99


def test_a_conversion_the_disk_has_no_room_for_is_refused_before_it_writes(tmp_path, monkeypatch):
    llama(tmp_path / "m.gguf")
    usage = ggufs.shutil.disk_usage(tmp_path)
    monkeypatch.setattr(ggufs.shutil, "disk_usage", lambda _: usage._replace(free=1000))
    with pytest.raises(ValueError, match="GB of disk while it runs"):
        ggufs.unpack(str(tmp_path / "m.gguf"), str(tmp_path / "out"))
    assert not list((tmp_path / "out").iterdir())
