"""program_to_mlpackage, run on CoreML (macOS). Run with pt2ToMlmodel's environment."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "pt2ToMlmodel")]
from amieconv import lower  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="CoreML runs on macOS")


def off(tmp_path, forward, x) -> float:
    """How far CoreML's answer is from PyTorch's, at most"""
    import coremltools as ct

    class Model(torch.nn.Module):
        def forward(self, x):
            return forward(x)

    torch.export.save(torch.export.export(Model(), (x,)), tmp_path / "m.pt2")
    lower.program_to_mlpackage(str(tmp_path / "m.pt2"), str(tmp_path / "m.mlpackage"))
    model = ct.models.MLModel(str(tmp_path / "m.mlpackage"))
    said = next(iter(model.predict({model.get_spec().description.input[0].name: x.numpy()}).values()))
    return (torch.from_numpy(said) - Model()(x)).abs().max().item()


# Values this large are computed in float32, where the two forms of GELU can be told apart
LARGE = torch.cat([torch.linspace(-6, 6, 4000), torch.tensor([90000.0])])[None]


@pytest.mark.parametrize("approximate", ["tanh", "none"])
def test_both_forms_of_gelu(tmp_path, approximate):
    def forward(x):
        return torch.nn.functional.gelu(x, approximate=approximate).clamp(max=10) + 0 * x

    assert off(tmp_path, forward, LARGE) < 1e-5


def test_rms_norm_of_one_large_value_among_small_ones(tmp_path):
    x = torch.linspace(-0.01, 0.01, 640)[None].clone()
    x[0, 3] = 80000.0
    # What is small beside the large one is what the next layer reads
    assert off(tmp_path, lambda x: torch.nn.functional.rms_norm(x, (640,), None, 1e-6), x) < 1e-3
    small = torch.linspace(-0.01, 0.01, 640)[None]
    assert off(tmp_path, lambda x: torch.nn.functional.rms_norm(x, (640,), None, 1e-6), small) < 2e-2
