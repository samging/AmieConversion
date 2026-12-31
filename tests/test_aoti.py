"""AOTInductor packages load wherever the conversion was started. Run with AOTI4onnx's environment."""
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto as T, helper as oh, numpy_helper as nh

ROOT = Path(__file__).resolve().parents[1]
CONVERT = """
import sys
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/AOTI4onnx/onnx_aoti"]
from amieconv.export import onnx_to_aoti, onnx_to_program
from amieconv.lower import program_to_aoti
source, folder = sys.argv[2:]
inputs = [{"name": "x", "dtype": "float32", "shape": [1, 4]}]
onnx_to_aoti(source, folder + "/onnx.pt2", inputs)
onnx_to_program(source, folder + "/program.pt2", inputs)
program_to_aoti(folder + "/program.pt2", folder + "/lowered.pt2")
"""
SHELLS = [[]] + ([["/usr/bin/arch", f"-{a}"] for a in ("arm64", "x86_64")] if (platform.system(), platform.machine()) == ("Darwin", "arm64") else [])


@pytest.mark.parametrize("arch", SHELLS, ids=lambda a: a[-1][1:] if a else "this shell")
def test_a_package_loads_whatever_shell_it_was_made_from(tmp_path, arch):
    # A terminal under Rosetta has clang prefer x86_64, whatever the Python that starts it is
    if arch and subprocess.run([*arch, "/usr/bin/true"], capture_output=True).returncode:
        pytest.skip("no Rosetta on this Mac")
    weight = np.random.rand(4, 3).astype(np.float32)
    graph = oh.make_graph([oh.make_node("MatMul", ["x", "w"], ["y"])], "g", [oh.make_tensor_value_info("x", T.FLOAT, [1, 4])], [oh.make_tensor_value_info("y", T.FLOAT, [1, 3])], [nh.from_array(weight, "w")])
    source = tmp_path / "m.onnx"
    onnx.save(oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)], ir_version=8), source)
    subprocess.run([*arch, "/bin/sh", "-c", '"$0" "$@"', sys.executable, "-c", CONVERT, str(ROOT), str(source), str(tmp_path)], check=True)
    x = torch.rand(1, 4)
    for made in ("onnx.pt2", "lowered.pt2"):
        got = torch._inductor.aoti_load_package(str(tmp_path / made))(x)
        got = got[0] if isinstance(got, (list, tuple)) else got
        np.testing.assert_allclose(got.detach().numpy(), x.numpy() @ weight, atol=1e-5)
