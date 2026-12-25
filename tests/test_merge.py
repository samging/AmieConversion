"""amieconv.merge against the models run one after the other in ONNX Runtime. Run with AOTI4onnx's environment."""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import helper as oh, numpy_helper as nh, TensorProto as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from amieconv import merge as merging  # noqa: E402
from amieconv.merge import merge  # noqa: E402

R = np.random.default_rng(0)


def linear(path, n_in, n_out, x="x", y="y", opset=17, notes=None):
    """x @ w + b, its tensors named as every other's so that a merge has to rename them."""
    nodes = [oh.make_node("MatMul", [x, "w"], ["h"], name="matmul"), oh.make_node("Add", ["h", "b"], [y], name="add")]
    weights = [nh.from_array(R.random((n_in, n_out), np.float32), "w"), nh.from_array(R.random(n_out, np.float32), "b")]
    graph = oh.make_graph(nodes, "g", [oh.make_tensor_value_info(x, T.FLOAT, ["batch", n_in])], [oh.make_tensor_value_info(y, T.FLOAT, ["batch", n_out])], weights)
    model = oh.make_model(graph, opset_imports=[oh.make_opsetid("", opset)], ir_version=8)
    oh.set_model_props(model, notes or {})
    onnx.save(model, path)
    return str(path)


def run(path, *inputs):
    s = ort.InferenceSession(str(path))
    return s.run(None, dict(zip([i.name for i in s.get_inputs()], inputs)))


def test_a_chain_answers_as_its_models_in_turn(tmp_path):
    a, b, c = linear(tmp_path / "a.onnx", 4, 5), linear(tmp_path / "b.onnx", 5, 3), linear(tmp_path / "c.onnx", 3, 2)
    out = tmp_path / "abc.onnx"
    r = merge([a, b, c], str(out))
    x = R.random((2, 4), np.float32)
    np.testing.assert_allclose(run(out, x)[0], run(c, run(b, run(a, x)[0])[0])[0], rtol=1e-6)
    assert len(r["connections"]) == 2 and len(r["inputs"]) == 1 and len(r["outputs"]) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.onnx", "abc.onnx", "b.onnx", "c.onnx"]


def test_side_by_side_with_and_without_shared_inputs(tmp_path):
    a, b = linear(tmp_path / "a.onnx", 4, 5), linear(tmp_path / "b.onnx", 4, 3)
    x, z = R.random((2, 4), np.float32), R.random((2, 4), np.float32)
    merge([a, b], str(tmp_path / "two.onnx"), parallel=True)
    merge([a, b], str(tmp_path / "one.onnx"), parallel=True, share_inputs=True)
    for got, want in ((run(tmp_path / "two.onnx", x, z), (run(a, x)[0], run(b, z)[0])), (run(tmp_path / "one.onnx", x), (run(a, x)[0], run(b, x)[0]))):
        assert len(got) == 2
        for g, w in zip(got, want):
            np.testing.assert_allclose(g, w, rtol=1e-6)


def test_models_of_two_opsets_and_clashing_notes(tmp_path):
    a = linear(tmp_path / "a.onnx", 4, 5, opset=13, notes={"names": "cat"})
    b = linear(tmp_path / "b.onnx", 5, 3, opset=17, notes={"names": "dog"})
    out = tmp_path / "ab.onnx"
    merge([a, b], str(out))
    x = R.random((1, 4), np.float32)
    np.testing.assert_allclose(run(out, x)[0], run(b, run(a, x)[0])[0], rtol=1e-6)
    m = onnx.load(out)
    assert {p.key: p.value for p in m.metadata_props} == {"names": "cat", "m2.names": "dog"} and m.opset_import[0].version == 17


def test_what_feeds_what_is_asked_when_it_is_not_clear(tmp_path):
    a, b = linear(tmp_path / "a.onnx", 4, 4, y="u"), linear(tmp_path / "b.onnx", 4, 4, y="v")
    both = str(tmp_path / "both.onnx")
    merge([a, b], both, parallel=True, share_inputs=True)
    c = linear(tmp_path / "c.onnx", 4, 2, x="z")
    outs = [o.name for o in ort.InferenceSession(both).get_outputs()]
    with pytest.raises(ValueError, match="isn't clear"):
        merge([both, c], str(tmp_path / "no.onnx"))
    merge([both, c], str(tmp_path / "yes.onnx"), connect=[[outs[1], "z"]])
    x = R.random((1, 4), np.float32)
    left, answer = run(tmp_path / "yes.onnx", x)
    np.testing.assert_allclose(left, run(a, x)[0], rtol=1e-6)
    np.testing.assert_allclose(answer, run(c, run(b, x)[0])[0], rtol=1e-6)


def test_what_does_not_fit_is_refused_and_nothing_written(tmp_path):
    a, b = linear(tmp_path / "a.onnx", 4, 5), linear(tmp_path / "b.onnx", 6, 3)
    out = tmp_path / "ab.onnx"
    with pytest.raises(ValueError, match="shapes differ"):
        merge([a, b], str(out))
    with pytest.raises(ValueError, match="names no output"):
        merge([a, b], str(out), connect=[["nope", "x"]])
    assert not out.exists()
    out.write_text("mine")
    with pytest.raises(FileExistsError):
        merge([a, linear(tmp_path / "c.onnx", 5, 3)], str(out))
    with pytest.raises(ValueError, match="one of the models"):
        merge([a, b], a, overwrite=True)
    assert out.read_text() == "mine"


def test_big_weights_go_beside_the_model(tmp_path, monkeypatch):
    a, b = linear(tmp_path / "a.onnx", 64, 64), linear(tmp_path / "b.onnx", 64, 3)
    monkeypatch.setattr(merging, "_INLINE_LIMIT", 1000)
    out = tmp_path / "ab.onnx"
    assert merge([a, b], str(out))["files"] == ["ab.onnx", "ab.onnx_data"]
    x = R.random((1, 64), np.float32)
    np.testing.assert_allclose(run(out, x)[0], run(b, run(a, x)[0])[0], rtol=1e-5)


def test_what_became_of_each_model_is_said_under_its_key(tmp_path):
    a, b, c = linear(tmp_path / "a.onnx", 4, 5), linear(tmp_path / "b.onnx", 5, 3), linear(tmp_path / "c.onnx", 3, 2)
    out = tmp_path / "abc.onnx"
    models = merge([a, b, c], str(out), keys=["one", "two", "three"])["models"]
    assert list(models) == ["one", "two", "three"]
    assert models["one"]["outputs"]["y"]["to"] == [{"model": "two", "input": "x"}] and models["one"]["outputs"]["y"]["name"] is None
    assert models["three"]["inputs"]["x"]["from"] == {"model": "two", "output": "y"}
    graph = onnx.load(out).graph
    assert [i.name for i in graph.input] == [models["one"]["inputs"]["x"]["name"]]
    assert [o.name for o in graph.output] == [models["three"]["outputs"]["y"]["name"]]
    for m in models.values():
        own = graph.node[m["nodes"]["first"]:m["nodes"]["first"] + m["nodes"]["count"]]
        assert [n.name for n in own] == [m["prefix"] + "matmul", m["prefix"] + "add"]
    shared = merge([a, a], str(tmp_path / "aa.onnx"), parallel=True, share_inputs=True, keys=["l", "r"])["models"]
    assert shared["r"]["inputs"]["x"]["name"] == "x" and shared["r"]["inputs"]["x"]["shared"]
    with pytest.raises(ValueError, match="key of its own"):
        merge([a, a], str(tmp_path / "no.onnx"), parallel=True)


def picture(path, notes=None):
    """A convolution over an image of any size, its input named as every other's."""
    graph = oh.make_graph([oh.make_node("Conv", ["pixels", "w"], ["y"])], "g", [oh.make_tensor_value_info("pixels", T.FLOAT, ["n", 3, "h", "w"])],
                          [oh.make_tensor_value_info("y", T.FLOAT, ["n", 2, "p", "q"])], [nh.from_array(R.random((2, 3, 3, 3), np.float32), "w")])
    model = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)], ir_version=8)
    oh.set_model_props(model, notes or {})
    onnx.save(model, path)
    return str(path)


def noted(path) -> dict:
    return {p.key: p.value for p in onnx.load(path).metadata_props}


def test_each_input_keeps_its_image_size(tmp_path):
    a, b = picture(tmp_path / "a.onnx", {"imgsz": "[640, 640]"}), picture(tmp_path / "b.onnx")
    two, three = tmp_path / "two.onnx", tmp_path / "three.onnx"
    merge([a, b], str(two), parallel=True, image_sizes=[{"pixels": [256, 256]}, {"pixels": [224, 160]}])
    assert json.loads(noted(two)[merging.IMAGE_SIZES]) == {"pixels": [256, 256], "m2_pixels": [224, 160]}
    # Different sizes whose dimensions share their names
    assert [y.shape[2:] for y in run(two, np.zeros((1, 3, 256, 256), np.float32), np.zeros((1, 3, 224, 160), np.float32))] == [(254, 254), (222, 158)]
    # A merge of a merge: the one note says it all, by the new names
    merge([b, str(two)], str(three), parallel=True, image_sizes=[{}, {"pixels": [256, 256], "m2_pixels": [224, 160]}])
    assert json.loads(noted(three)[merging.IMAGE_SIZES]) == {"m2_pixels": [256, 256], "m2_m2_pixels": [224, 160]}
    assert sum(merging.IMAGE_SIZES in k for k in noted(three)) == 1
    merge([a, b], str(tmp_path / "plain.onnx"), parallel=True)
    assert merging.IMAGE_SIZES not in noted(tmp_path / "plain.onnx")
