"""Tiny models with random weights and their programs for MLX, for test_mlx.py and modelrt's MlxRuntimeTest: tiny_mlx.py <kind> <folder>
writes <folder>/<kind>/ (the snapshot), <kind>.pte and <kind>.json, the original's best next word after each word of two texts"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

COMMON = dict(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
              head_dim=32, max_position_embeddings=512, tie_word_embeddings=True)


def model(kind: str):
    import torch
    from transformers import AutoModelForCausalLM, Gemma3TextConfig, LlamaConfig, Qwen3Config
    config = {"llama": lambda: LlamaConfig(**COMMON), "qwen3": lambda: Qwen3Config(**COMMON),
              # A window shorter than the texts, so what slides out of it counts
              "gemma": lambda: Gemma3TextConfig(**COMMON, query_pre_attn_scalar=32, sliding_window=16,
                                                layer_types=["sliding_attention", "sliding_attention", "full_attention"])}[kind]()
    torch.manual_seed(1)
    return AutoModelForCausalLM.from_config(config).eval()


def write(kind: str, folder: Path, dtype: str | None = None) -> dict:
    import torch
    from amieconv import mlx
    folder.mkdir(parents=True, exist_ok=True)
    original = model(kind)
    original.save_pretrained(folder / kind)
    said = mlx.export(str(folder / kind), str(folder / f"{kind}.pte"), 128, "8w", dtype)
    texts = []
    for seed in (2, 3):
        torch.manual_seed(seed)
        ids = torch.randint(0, 256, (1, 40))
        with torch.no_grad():
            texts.append({"ids": ids[0].tolist(), "logits": original(ids).logits[0].tolist()})
    (folder / f"{kind}.json").write_text(json.dumps(texts))
    return said


if __name__ == "__main__":
    print(write(sys.argv[1], Path(sys.argv[2])))
