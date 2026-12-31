"""The conversion initModelOptimized makes, on a model of a few weights: setupEnvs.sh runs it once the environments are made.

    AOTI4onnx/.venv/bin/python selfTest.py export <folder>     a grayscale ONNX with a constant Gather -> program.pt2
    pt2Topte/.venv/bin/python  selfTest.py lower <folder>      program.pt2 -> model.pte + model.ptd
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
root = Path(__file__).resolve().parent
sys.path[:0] = [str(root), str(root / "AOTI4onnx" / "onnx_aoti"), str(root / "pt2Topte")]


def export(work: Path) -> None:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    from amieconv.export import onnx_to_program

    weights = [
        numpy_helper.from_array(np.full((4, 1, 3, 3), 0.1, np.float32), "w"),
        numpy_helper.from_array(np.array([1, 4, -1], np.int64), "shape"),
        numpy_helper.from_array(np.array(0, np.int64), "first"),
    ]
    nodes = [
        helper.make_node("Conv", ["pixels", "w"], ["c"]),
        helper.make_node("Reshape", ["c", "shape"], ["r"]),
        helper.make_node("Gather", ["r", "first"], ["y"], axis=2),
    ]
    graph = helper.make_graph(nodes, "small", [helper.make_tensor_value_info("pixels", TensorProto.FLOAT, ["n", 1, 8, 8])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", 4])], weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(work / "small.onnx"))
    onnx_to_program(str(work / "small.onnx"), str(work / "program.pt2"), [{"name": "pixels", "dtype": "float32", "shape": [1, 1, 8, 8], "fill": "pattern"}])


def lower(work: Path) -> None:
    from amieconv.lower import program_to_pte

    made = program_to_pte(str(work / "program.pt2"), str(work / "model.pte"))
    if not Path(made["pte"]).is_file():
        raise SystemExit("no .pte was written")


if __name__ == "__main__":
    {"export": export, "lower": lower}[sys.argv[1]](Path(sys.argv[2]))
