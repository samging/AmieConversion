"""Models the Kotlin tests convert, made in AOTI4onnx's environment through the worker (amieconv/worker.py)."""
import numpy as np
import onnx
from pathlib import Path
import torch
import torch.nn as nn
from onnx import TensorProto, helper, numpy_helper


def small_cnn(path: str) -> str:
    """A small CNN, input [1, 3, 16, 16] -> [1, 4]."""
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(8 * 8 * 8, 4),
    ).eval()
    torch.onnx.export(model, (torch.randn(1, 3, 16, 16),), path,
                      input_names=["input"], output_names=["output"], opset_version=17, dynamo=False)
    return path


def text_encoder(path: str, vocab: int = 50, hidden: int = 8, half: bool = True, external: bool = False) -> str:
    """Like a text embedding model: input_ids and attention_mask (int64, [batch, sequence] open), an embedding table,
    a mask applied to it, LayerNormalization (opset 17+), float16 weights and output: last_hidden_state [batch, sequence, hidden]."""
    rng = np.random.default_rng(0)
    ftype = TensorProto.FLOAT16 if half else TensorProto.FLOAT
    np_f = np.float16 if half else np.float32
    table = numpy_helper.from_array(rng.normal(size=(vocab, hidden)).astype(np_f), "embeddings")
    weight = numpy_helper.from_array(rng.normal(size=(hidden, hidden)).astype(np_f) * np_f(0.3), "dense")
    scale = numpy_helper.from_array(np.ones(hidden, dtype=np_f), "ln_scale")
    bias = numpy_helper.from_array(np.zeros(hidden, dtype=np_f), "ln_bias")
    axes = numpy_helper.from_array(np.array([-1], dtype=np.int64), "axes")
    nodes = [
        helper.make_node("Gather", ["embeddings", "input_ids"], ["embedded"]),
        helper.make_node("Unsqueeze", ["attention_mask", "axes"], ["mask3"]),
        helper.make_node("Cast", ["mask3"], ["maskf"], to=ftype),
        helper.make_node("Mul", ["embedded", "maskf"], ["masked"]),
        helper.make_node("MatMul", ["masked", "dense"], ["projected"]),
        helper.make_node("LayerNormalization", ["projected", "ln_scale", "ln_bias"], ["last_hidden_state"], axis=-1),
    ]
    graph = helper.make_graph(
        nodes, "text_encoder",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "sequence"]),
         helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch", "sequence"])],
        [helper.make_tensor_value_info("last_hidden_state", ftype, ["batch", "sequence", hidden])],
        [table, weight, scale, bias, axes],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], producer_name="modelrt-tests")
    model.ir_version = 10
    onnx.checker.check_model(model)
    if external:
        onnx.save(model, path, save_as_external_data=True, location=Path(path).name + "_data", size_threshold=0)
    else:
        onnx.save(model, path)
    return path


def custom_domain(path: str) -> str:
    """A model with an operator of com.microsoft (as ONNX Runtime's optimizer writes them), which no converter here takes."""
    node = helper.make_node("FastGelu", ["x"], ["y"], domain="com.microsoft")
    graph = helper.make_graph([node], "custom", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)])
    onnx.save(model, path)
    return path


def unconvertible(path: str) -> str:
    """A valid ONNX model whose operator (Det) AOTI4onnx has no handler for: the digest passes, the converter refuses."""
    node = helper.make_node("Det", ["x"], ["y"])
    graph = helper.make_graph([node], "det", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 3])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path


def fail(message: str) -> None:
    raise KeyError(message)


def image_model(path: str, channels: int = 1, last: bool = False, group: int = 1, quantized: bool = False) -> str:
    """A convolution over an image whose every size is open; [last]: channels last, transposed inside; [quantized]: an 8-bit weight"""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    weight = np.ones((2 * group, channels // group, 3, 3), np.uint8 if quantized else np.float32)
    nodes, image = [], "pixels"
    if last:
        nodes.append(helper.make_node("Transpose", [image], ["first"], perm=[0, 3, 1, 2]))
        image = "first"
    if quantized:
        nodes.append(helper.make_node("DynamicQuantizeLinear", [image], ["q", "s", "z"]))
        nodes.append(helper.make_node("ConvInteger", ["q", "w", "z"], ["y"], group=group))
    else:
        nodes.append(helper.make_node("Conv", [image, "w"], ["y"], group=group))
    graph = helper.make_graph(
        nodes, "image", [helper.make_tensor_value_info("pixels", TensorProto.FLOAT, ["n", "a", "b", "c"])],
        [helper.make_tensor_value_info("y", TensorProto.INT32 if quantized else TensorProto.FLOAT, None)], [numpy_helper.from_array(weight, "w")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, path)
    return path


def torchscript(path: str, kind: str = "image") -> str:
    """TorchScript as torch.jit.save writes it. image: a scripted CNN that normalizes its input and has an argument with a
    default; text: a traced encoder of token ids and a mask; weights: a pickle with no graph, as torch.save writes"""
    torch.manual_seed(0)

    class Image(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv, self.norm, self.head = nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.Linear(8, 4)

        def forward(self, pixels: torch.Tensor, times: int = 2):
            x = torch.relu(self.norm(self.conv((pixels - 0.5) / 0.25))).mean((2, 3))
            for _ in range(times):
                x = torch.tanh(x)
            return torch.softmax(self.head(x), -1)

    class Text(nn.Module):
        def __init__(self):
            super().__init__()
            self.words, self.dense = nn.Embedding(50, 8), nn.Linear(8, 8)

        def forward(self, input_ids, attention_mask):
            return self.dense(self.words(input_ids) * attention_mask.unsqueeze(-1).float())

    if kind == "weights":
        torch.save(Text().state_dict(), path)
        return path
    ones = torch.ones(1, 6, dtype=torch.long)
    torch.jit.save(torch.jit.script(Image().eval()) if kind == "image" else torch.jit.trace(Text().eval(), (ones, ones)), path)
    return path


def decoder(path: str, vocab: int = 5) -> str:
    """A text generator of one layer with ONNX Runtime's own attention, its keys and values in and out"""
    rng = np.random.default_rng(1)
    weights = [numpy_helper.from_array(rng.normal(size=s).astype(np.float32) * np.float32(0.3), n) for n, s in (("words", (vocab, 32)), ("dense", (32, 32)), ("head", (32, vocab)))]
    weights += [numpy_helper.from_array(np.array(v, np.int64), n) for n, v in (("one", 1), ("ones", [1]))]
    cache = ["past_key_values.0.key", "past_key_values.0.value"]
    nodes = [
        helper.make_node("Gather", ["words", "input_ids"], ["x"]), helper.make_node("MatMul", ["x", "dense"], ["q"]),
        helper.make_node("ReduceSum", ["attention_mask", "ones"], ["count"], keepdims=0), helper.make_node("Sub", ["count", "one"], ["ends"]), helper.make_node("Cast", ["ends"], ["ends32"], to=TensorProto.INT32),
        helper.make_node("Shape", ["attention_mask"], ["ms"]), helper.make_node("Gather", ["ms", "one"], ["total"], axis=0), helper.make_node("Cast", ["total"], ["total32"], to=TensorProto.INT32),
        helper.make_node("GroupQueryAttention", ["q", "x", "x", *cache, "ends32", "total32"], ["seen", "present.0.key", "present.0.value"], domain="com.microsoft", num_heads=2, kv_num_heads=2),
        helper.make_node("Add", ["x", "seen"], ["h"]), helper.make_node("MatMul", ["h", "head"], ["logits"]),
    ]
    ids = [helper.make_tensor_value_info(n, TensorProto.INT64, ["batch", d]) for n, d in (("input_ids", "sequence"), ("attention_mask", "total"))]
    kept = [helper.make_tensor_value_info(n, TensorProto.FLOAT, ["batch", 2, d, 16]) for n, d in ((cache[0], "past"), (cache[1], "past"), ("present.0.key", "total"), ("present.0.value", "total"))]
    graph = helper.make_graph(nodes, "decoder", ids + kept[:2], [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", "sequence", vocab]), *kept[2:]], weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("com.microsoft", 1)])
    model.ir_version = 10
    onnx.save(model, path)
    return path
