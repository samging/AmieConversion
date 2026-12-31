"""amieconv.export and amieconv.digest on graphs that converters stumble on. Run with AOTI4onnx's environment."""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto as T, helper as oh, numpy_helper as nh

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "AOTI4onnx" / "onnx_aoti")]
from amieconv import digest  # noqa: E402
from amieconv.export import _pinned, example, onnx_to_program, torchscript_to_program  # noqa: E402


@pytest.mark.parametrize("cast", [False, True])
def test_a_bias_made_by_expand_is_a_weight(tmp_path, cast):
    nodes = [
        oh.make_node("Conv", ["x", "w"], ["h"], name="one"),
        *([oh.make_node("CastLike", ["b", "h"], ["c"], name="cast")] if cast else []),
        oh.make_node("Expand", ["c" if cast else "b", "s"], ["bias"], name="expand"),
        oh.make_node("Conv", ["h", "v", "bias"], ["y"], name="two"),
    ]
    weights = [
        nh.from_array(np.random.rand(4, 3, 3, 3).astype(np.float32), "w"), nh.from_array(np.random.rand(5, 4, 1, 1).astype(np.float32), "v"),
        nh.from_array(np.array(0.25, np.float64 if cast else np.float32), "b"), nh.from_array(np.array([5], np.int64), "s"),
    ]
    graph = oh.make_graph(nodes, "g", [oh.make_tensor_value_info("x", T.FLOAT, [1, 3, 8, 8])], [oh.make_tensor_value_info("y", T.FLOAT, [1, 5, 6, 6])], weights)
    path = tmp_path / "m.onnx"
    onnx.save(oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)], ir_version=8), path)
    spec = {"name": "x", "dtype": "float32", "shape": [1, 3, 8, 8], "fill": "pattern"}
    onnx_to_program(str(path), str(tmp_path / "m.pt2"), [spec])
    x = example(spec)
    got = torch.export.load(tmp_path / "m.pt2").module()(x)
    want = ort.InferenceSession(str(path)).run(None, {"x": x.numpy()})[0]
    np.testing.assert_allclose(got.detach().numpy(), want, atol=1e-5)


def test_a_batch_normalization_is_named_plainly(tmp_path):
    # Its weights take its name, and ExecuTorch's lowering finds none with a `/`
    ones = np.ones(3, np.float32)
    nodes = [oh.make_node("Sigmoid", ["x"], ["/a/s"]), oh.make_node("BatchNormalization", ["/a/s", "g", "z", "m", "v"], ["/a/norm.0/out"], name="/a/norm.0"), oh.make_node("Relu", ["/a/norm.0/out"], ["y"])]
    weights = [nh.from_array(a, n) for n, a in (("g", ones * 2), ("z", ones * 0.5), ("m", ones * 0.1), ("v", ones * 3))]
    graph = oh.make_graph(nodes, "g", [oh.make_tensor_value_info("x", T.FLOAT, [1, 3, 8, 8])], [oh.make_tensor_value_info("y", T.FLOAT, [1, 3, 8, 8])], weights)
    path = tmp_path / "m.onnx"
    onnx.save(oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)], ir_version=8), path)
    spec = {"name": "x", "dtype": "float32", "shape": [1, 3, 8, 8], "fill": "pattern"}
    onnx_to_program(str(path), str(tmp_path / "m.pt2"), [spec])
    program = torch.export.load(tmp_path / "m.pt2")
    assert sum(w.numel() for w in program.state_dict.values()) <= 4 * 3 + 1, "each weight is stored once"
    assert all("/" not in name for name in program.state_dict), list(program.state_dict)
    x = example(spec)
    np.testing.assert_allclose(program.module()(x).detach().numpy(), ort.InferenceSession(str(path)).run(None, {"x": x.numpy()})[0], atol=1e-5)


def test_a_weight_stored_in_integers_is_a_weight(tmp_path):
    nodes = [
        oh.make_node("DequantizeLinear", ["wq", "ws", "wz"], ["w"], name="weight", axis=0),
        oh.make_node("DequantizeLinear", ["bq", "bs"], ["b"], name="bias", axis=0),
        oh.make_node("Conv", ["x", "w", "b"], ["y"], name="conv"),
    ]
    rng = np.random.default_rng(0)
    weights = [
        nh.from_array(rng.integers(-128, 127, (4, 3, 3, 3), np.int8), "wq"), nh.from_array(np.array([0.01, 0.02, 0.03, 0.04], np.float32), "ws"),
        nh.from_array(np.array([0, 3, -5, 7], np.int8), "wz"), nh.from_array(np.array([100, -200, 300, 5], np.int32), "bq"), nh.from_array(np.array([0.001, 0.002, 0.003, 0.004], np.float32), "bs"),
    ]
    graph = oh.make_graph(nodes, "g", [oh.make_tensor_value_info("x", T.FLOAT, [1, 3, 8, 8])], [oh.make_tensor_value_info("y", T.FLOAT, [1, 4, 6, 6])], weights)
    path = tmp_path / "m.onnx"
    onnx.save(oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)], ir_version=8), path)
    spec = {"name": "x", "dtype": "float32", "shape": [1, 3, 8, 8], "fill": "pattern"}
    onnx_to_program(str(path), str(tmp_path / "m.pt2"), [spec])
    x = example(spec)
    got = torch.export.load(tmp_path / "m.pt2").module()(x)
    np.testing.assert_allclose(got.detach().numpy(), ort.InferenceSession(str(path)).run(None, {"x": x.numpy()})[0], atol=1e-4)


def test_a_padded_max_pool_has_no_infinity(tmp_path):
    # Its padding on one side only is a Pad of -inf in PyTorch, which no .pte can hold
    node = oh.make_node("MaxPool", ["x"], ["y"], name="pool", kernel_shape=[2, 2], strides=[2, 2], pads=[0, 0, 1, 1])
    graph = oh.make_graph([node], "g", [oh.make_tensor_value_info("x", T.FLOAT, [1, 3, 7, 7])], [oh.make_tensor_value_info("y", T.FLOAT, [1, 3, 4, 4])])
    path = tmp_path / "m.onnx"
    onnx.save(oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)], ir_version=8), path)
    spec = {"name": "x", "dtype": "float32", "shape": [1, 3, 7, 7], "fill": "pattern"}
    onnx_to_program(str(path), str(tmp_path / "m.pt2"), [spec])
    program = torch.export.load(tmp_path / "m.pt2")
    assert not any(isinstance(a, float) and np.isinf(a) for n in program.graph.nodes for a in n.args)
    x = -example(spec).abs() - 5  # below zero, where a padding of 0 would win
    np.testing.assert_allclose(program.module()(x).numpy(), ort.InferenceSession(str(path)).run(None, {"x": x.numpy()})[0])


def test_a_weight_is_stored_once(tmp_path):
    nodes = [oh.make_node("Conv", ["x", "w", "b"], ["h"], name="conv"), oh.make_node("MatMul", ["h", "m"], ["g"], name="mul"), oh.make_node("Add", ["g", "a"], ["y"], name="add")]
    weights = [nh.from_array(np.random.rand(*s).astype(np.float32), n) for n, s in (("w", (4, 3, 3, 3)), ("b", (4,)), ("m", (6, 5)), ("a", (5,)))]
    graph = oh.make_graph(nodes, "g", [oh.make_tensor_value_info("x", T.FLOAT, [1, 3, 8, 8])], [oh.make_tensor_value_info("y", T.FLOAT, [1, 4, 6, 5])], weights)
    path = tmp_path / "m.onnx"
    onnx.save(oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)], ir_version=8), path)
    spec = {"name": "x", "dtype": "float32", "shape": [1, 3, 8, 8], "fill": "pattern"}
    onnx_to_program(str(path), str(tmp_path / "m.pt2"), [spec])
    program = torch.export.load(tmp_path / "m.pt2")
    held = [v for v in (*program.state_dict.values(), *program.constants.values()) if isinstance(v, torch.Tensor)]
    assert sum(v.numel() for v in held) == 4 * 3 * 3 * 3 + 4 + 6 * 5 + 5
    x = example(spec)
    np.testing.assert_allclose(program.module()(x).detach().numpy(), ort.InferenceSession(str(path)).run(None, {"x": x.numpy()})[0], atol=1e-5)


def test_a_copy_of_a_tensor_in_use_goes():
    from amieconv.export import _lowerable

    class Copies(torch.nn.Module):
        def forward(self, x):
            y = x * 2 + 1
            return torch.cumsum(y, 1) + torch.cumsum(y.clone(), 2), y.to(torch.float64), y.clone()

    x = torch.randn(1, 4, 8)
    program = torch.export.export(Copies(), (x,))
    want = program.module()(x)
    made = _lowerable(program)
    names = [str(n.target) for n in made.graph.nodes if n.op == "call_function"]
    # The one that is an answer stays, and so does a change of type
    assert names.count("aten.clone.default") == 1 and names.count("aten.to.dtype") == 1, names
    for got, was in zip(made.module()(x), want):
        assert got.dtype == was.dtype and torch.equal(got, was)


def test_a_copy_written_in_place_stays():
    from amieconv.export import _lowerable

    class Writes(torch.nn.Module):
        def forward(self, x):
            y = x * 2
            z = y.clone()
            z.add_(1)
            return y + z

    x = torch.randn(2, 3)
    program = torch.export.export(Writes(), (x,))
    want = Writes()(x)
    made = _lowerable(program)
    assert any(str(n.target) == "aten.clone.default" for n in made.graph.nodes)
    assert torch.equal(made.module()(x), want)


def test_what_a_program_gives_is_read_from_its_trace():
    from amieconv import tensors
    from amieconv.export import _answers

    class Three(torch.nn.Module):
        def forward(self, x):
            return x @ x.transpose(1, 2), x.argmax(-1), {"half": x[:, :1].half()}

    x = torch.randn(1, 4, 8)
    want = tensors.outputs(Three()(x))
    got = _answers(torch.export.export(Three(), (x,)))
    assert [(t.dtype, t.shape) for t in got] == [(t.dtype, t.shape) for t in want]


def decoder(path, contrib: bool, vocab=11, heads=2, size=16):
    """One layer that writes text, with its cache in and out: ONNX Runtime's own attention, or the plain operators"""
    rng = np.random.default_rng(1)
    hidden = heads * size

    def weight(name, *shape):
        return nh.from_array(rng.normal(size=shape).astype(np.float32) * 0.3, name)

    def number(name, value, kind=np.int64):
        return nh.from_array(np.array(value, kind), name)
    weights = [weight("words", vocab, hidden), *(weight(n, hidden, hidden) for n in ("wq", "wk", "wv", "wo")), weight("head", hidden, vocab), number("one", 1), number("ones", [1])]
    nodes = [oh.make_node("Gather", ["words", "input_ids"], ["x"]), *(oh.make_node("MatMul", ["x", f"w{n}"], [n]) for n in "qkv")]
    cache = ["past_key_values.0.key", "past_key_values.0.value"]
    if contrib:
        nodes += [
            oh.make_node("ReduceSum", ["attention_mask", "ones"], ["count"], keepdims=0), oh.make_node("Sub", ["count", "one"], ["ends"]), oh.make_node("Cast", ["ends"], ["ends32"], to=T.INT32),
            oh.make_node("Shape", ["attention_mask"], ["ms"]), oh.make_node("Gather", ["ms", "one"], ["total"], axis=0), oh.make_node("Cast", ["total"], ["total32"], to=T.INT32),
            oh.make_node("GroupQueryAttention", ["q", "k", "v", *cache, "ends32", "total32"], ["seen", "present.0.key", "present.0.value"], domain="com.microsoft", num_heads=heads, kv_num_heads=heads),
        ]
    else:
        weights += [number("split", [0, 0, heads, size]), number("joined", [0, 0, hidden]), number("two", 2), number("scale", size ** 0.5, np.float32), number("no", -1e9, np.float32), number("zero", 0)]
        for n in "qkv":
            nodes += [oh.make_node("Reshape", [n, "split"], [f"{n}s"]), oh.make_node("Transpose", [f"{n}s"], [f"{n}h"], perm=[0, 2, 1, 3])]
        nodes += [
            oh.make_node("Concat", [cache[0], "kh"], ["present.0.key"], axis=2), oh.make_node("Concat", [cache[1], "vh"], ["present.0.value"], axis=2),
            # How long the past is: a decoder's positions and mask start there
            oh.make_node("Shape", [cache[0]], ["ps"]), oh.make_node("Gather", ["ps", "two"], ["past"], axis=0), oh.make_node("Shape", ["input_ids"], ["is"]), oh.make_node("Gather", ["is", "one"], ["now"], axis=0),
            oh.make_node("Add", ["past", "now"], ["end"]), oh.make_node("Range", ["zero", "end", "one"], ["columns"]), oh.make_node("Range", ["past", "end", "one"], ["at"]), oh.make_node("Unsqueeze", ["at", "ones"], ["rows"]),
            oh.make_node("Greater", ["columns", "rows"], ["later"]), oh.make_node("Cast", ["later"], ["laterf"], to=T.FLOAT), oh.make_node("Mul", ["laterf", "no"], ["mask"]),
            oh.make_node("Transpose", ["present.0.key"], ["kt"], perm=[0, 1, 3, 2]), oh.make_node("MatMul", ["qh", "kt"], ["raw"]), oh.make_node("Div", ["raw", "scale"], ["scaled"]), oh.make_node("Add", ["scaled", "mask"], ["masked"]),
            oh.make_node("Softmax", ["masked"], ["share"], axis=-1), oh.make_node("MatMul", ["share", "present.0.value"], ["each"]), oh.make_node("Transpose", ["each"], ["et"], perm=[0, 2, 1, 3]), oh.make_node("Reshape", ["et", "joined"], ["seen"]),
        ]
    nodes += [oh.make_node("MatMul", ["seen", "wo"], ["out"]), oh.make_node("Add", ["x", "out"], ["h"]), oh.make_node("MatMul", ["h", "head"], ["logits"])]
    kept = [oh.make_tensor_value_info(n, T.FLOAT, ["batch", heads, "past", size]) for n in cache]
    inputs = [oh.make_tensor_value_info("input_ids", T.INT64, ["batch", "sequence"]), oh.make_tensor_value_info("attention_mask", T.INT64, ["batch", "total"]), *kept]
    outputs = [oh.make_tensor_value_info("logits", T.FLOAT, ["batch", "sequence", vocab]), *(oh.make_tensor_value_info(f"present.0.{n}", T.FLOAT, ["batch", heads, "total", size]) for n in ("key", "value"))]
    opsets = [oh.make_opsetid("", 18), oh.make_opsetid("com.microsoft", 1)]
    onnx.save(oh.make_model(oh.make_graph(nodes, "g", inputs, outputs, weights), opset_imports=opsets, ir_version=8), path)


@pytest.mark.parametrize("contrib", [True, False])
@pytest.mark.parametrize("batch", [1, 2])
def test_a_decoder_is_converted_without_its_cache(tmp_path, contrib, batch):
    path = tmp_path / "m.onnx"
    decoder(path, contrib)
    said = digest.onnx(str(path))
    assert [i["name"] for i in said["inputs"]] == ["input_ids", "attention_mask"] and [o["name"] for o in said["outputs"]] == ["logits"]
    assert said["cache"] == ["past_key_values.0.key", "past_key_values.0.value"] and said["unhandled"] == {}
    specs = [{"name": "input_ids", "dtype": "int64", "shape": [batch, 6], "fill": "ids", "high": 11}, {"name": "attention_mask", "dtype": "int64", "shape": [batch, 6], "fill": "ones"}]
    onnx_to_program(str(path), str(tmp_path / "m.pt2"), specs)
    program, session = torch.export.load(tmp_path / "m.pt2").module(), ort.InferenceSession(str(path))
    empty = {f"past_key_values.0.{n}": np.zeros((batch, 2, 0, 16), np.float32) for n in ("key", "value")}
    ids = example(specs[0])
    want = session.run(["logits"], {"input_ids": ids.numpy(), "attention_mask": np.ones((batch, 6), np.int64), **empty})[0]
    got = program(ids, torch.ones(batch, 6, dtype=torch.int64)).detach().numpy()
    # Of one text the last token's alone, of several all of them
    np.testing.assert_allclose(got, want[:, -1:] if batch == 1 else want, atol=1e-5)
    if batch == 1:  # a text of 4 filled up to 6
        mask = torch.tensor([[1, 1, 1, 1, 0, 0]])
        short = session.run(["logits"], {"input_ids": ids.numpy()[:, :4], "attention_mask": np.ones((1, 4), np.int64), **empty})[0]
        np.testing.assert_allclose(program(ids * mask, mask).detach().numpy(), short[:, -1:], atol=1e-5)


def test_operators_without_a_converter_are_named(tmp_path):
    nodes = [oh.make_node("FastGelu", ["x"], ["h"], domain="com.microsoft"), oh.make_node("Other", ["h"], ["y"], domain="my.own")]
    graph = oh.make_graph(nodes, "g", [oh.make_tensor_value_info("x", T.FLOAT, [1, 4])], [oh.make_tensor_value_info("y", T.FLOAT, [1, 4])])
    onnx.save(oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18), oh.make_opsetid("com.microsoft", 1), oh.make_opsetid("my.own", 1)], ir_version=8), tmp_path / "m.onnx")
    assert digest.onnx(str(tmp_path / "m.onnx"))["unhandled"] == {"com.microsoft": ["FastGelu"], "my.own": ["Other"]}


def test_a_size_a_trace_divided_is_a_number(tmp_path):
    class Halves(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.words = torch.nn.Embedding(11, 8)

        def forward(self, input_ids):
            x = self.words(input_ids)
            half = x.shape[-1] // 2
            return torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    ids = torch.tensor([[1, 2, 3, 4]])
    torch.jit.save(torch.jit.trace(Halves().eval(), (ids,)), str(tmp_path / "m.pt"))
    torchscript_to_program(str(tmp_path / "m.pt"), str(tmp_path / "m.pt2"), [{"name": "input_ids", "dtype": "int64", "shape": [1, 4], "fill": "ids", "high": 11}])
    program = torch.export.load(tmp_path / "m.pt2")
    assert not [n for n in program.graph.nodes if "scalar_dense" in str(n.target)]
    assert all(isinstance(d, int) for n in program.graph.nodes if isinstance(n.meta.get("val"), torch.Tensor) for d in n.meta["val"].shape)
    torch.testing.assert_close(program.module()(ids), torch.jit.load(str(tmp_path / "m.pt"))(ids))


def test_weights_in_a_file_beside_the_model(tmp_path):
    whole, apart = tmp_path / "whole.onnx", tmp_path / "apart"
    decoder(whole, contrib=True)
    apart.mkdir()
    onnx.save(onnx.load(whole), apart / "model.onnx", save_as_external_data=True, location="model.onnx_data", size_threshold=0)
    inputs = [{"name": n, "dtype": "int64", "shape": [1, 6], "fill": "ones"} for n in ("input_ids", "attention_mask")]
    pinned = []
    for source in (whole, apart / "model.onnx"):
        work = tmp_path / f"work-{source.stem}"
        work.mkdir()
        pinned.append(onnx.load(_pinned(str(source), inputs, work)))
        # Neither the copy it is slimmed from nor its weights are left
        assert {f.name for f in work.iterdir()} <= {"pinned.onnx", "pinned.onnx.data"}
    one, other = ({t.name: nh.to_array(t) for t in m.graph.initializer} for m in pinned)
    assert one.keys() == other.keys() and all((one[k] == other[k]).all() for k in one)
