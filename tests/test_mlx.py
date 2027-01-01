"""amieconv.mlx: programs for the GPU of a Mac with Apple silicon, in llm2mlx's environment. What they answer is checked by modelrt's
MlxRuntimeTest, on the runtime that runs them: these are about what is written"""
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
mlx = pytest.importorskip("amieconv.mlx")
if not mlx.available()["ok"]:
    pytest.skip(mlx.available()["why"], allow_module_level=True)
import tiny_mlx


@pytest.mark.parametrize("kind", ["llama", "gemma", "qwen3"])
def test_it_is_all_on_the_gpu_and_turns_its_keys_with_one_operator(kind, tmp_path):
    said = tiny_mlx.write(kind, tmp_path)
    assert said["fused_rotation"] and said["dtype"] == "bf16"
    assert (tmp_path / f"{kind}.pte").stat().st_size > 10_000
    assert not list(tmp_path.glob(".*"))  # nothing of the work is left


def test_a_gemma_is_never_in_float16():
    assert mlx._kind_of_float("gemma3_text", "fp16") == "bf16"
    assert mlx._kind_of_float("qwen3", "fp16") == "fp16"
    assert mlx._kind_of_float("qwen3", None) == "bf16"
    with pytest.raises(ValueError, match="fp32"):
        mlx._kind_of_float("qwen3", "fp32")


def test_the_rotation_of_the_model_is_put_back(tmp_path):
    model = tiny_mlx.model("llama")
    written = sys.modules[type(model).__module__]
    before = written.apply_rotary_pos_emb
    with mlx._fused_rotation(model) as start:
        assert start is not None and written.apply_rotary_pos_emb is not before
    assert written.apply_rotary_pos_emb is before


def test_a_rotation_written_otherwise_is_left_as_it_is():
    from transformers import AutoModelForCausalLM, GPTNeoXConfig
    model = AutoModelForCausalLM.from_config(GPTNeoXConfig(vocab_size=64, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64))
    with mlx._fused_rotation(model) as start:
        # Turned in part only (rotary_pct): MLX's operator would turn all of it
        assert start is None


def test_the_versions_are_the_same_everywhere():
    root = Path(mlx.__file__).resolve().parent.parent
    asked = (root / "llm2mlx/requirements.txt").read_text()
    built = (root / "runtime/mlx/CMakeLists.txt").read_text()
    kotlin = (root / "kotlin/src/main/kotlin/modelrt/runtime/MlxRuntime.kt").read_text()
    for package, name, cmake in (("executorch", "EXECUTORCH", "executorch_version"), ("mlx-metal", "MLX", "mlx_version")):
        version = next(line.split("==")[1] for line in asked.splitlines() if line.startswith(f"{package}=="))
        assert f"set({cmake} {version})" in built
        assert f'{name}: String = "{version}"' in kotlin
