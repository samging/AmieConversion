"""T5 and its kind: a model of two halves, one that reads a text and one that writes another of it (a translation, a summary, a
corrected sentence). [ggufs.unpack] makes its snapshot, and here it becomes one .pte with two methods:

    text_encoder(ids: 1, n)                                  -> what it read: 1, n, width
    text_decoder(id: 1, 1; what was read; position: 1)       -> logits: 1, 1, vocabulary

The first token a text is written from is the config's decoder_start_token_id, at position 0. What was written before is kept in
the program, as a language model's is, and position 0 begins anew."""
import json
import shutil
import time
from pathlib import Path

#: The most tokens of a text read
READ = 1024
#: What a program is checked on: a text to read, and so many tokens written of it
PROBE, STEPS = "summarize: The committee met again on Monday. She go to the shop and buyed two apple for their mother.", 6


def _model(source: str):
    import torch
    from transformers import AutoModelForSeq2SeqLM
    return AutoModelForSeq2SeqLM.from_pretrained(source, dtype=torch.float32, attn_implementation="eager").eval()


def _halves(model, max_seq_len: int):
    import torch
    from transformers import DynamicCache, EncoderDecoderCache, StaticCache

    class Passing(DynamicCache):
        """Keeps nothing of what was read: it is looked at whole each time. Kept, it would have the length of the longest text"""

        def update(self, key_states, value_states, *_, **__):
            return key_states, value_states

    class Reader(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = model.get_encoder()

        def forward(self, input_ids):
            return self.encoder(input_ids).last_hidden_state

    class Writer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            c = model.config
            self.decoder, self.head = model.get_decoder(), model.lm_head
            self.scale = c.d_model ** -0.5 if c.tie_word_embeddings else 1.0
            self.kept = StaticCache(config=c.get_text_config(decoder=True), max_cache_len=max_seq_len)
            self.kept.early_initialization(1, c.num_heads, c.d_kv, torch.float32, "cpu")
            for i, layer in enumerate(self.kept.layers):
                self.register_buffer(f"keys_{i}", layer.keys, persistent=False)
                self.register_buffer(f"values_{i}", layer.values, persistent=False)

        def forward(self, input_ids, read, position):
            for i, layer in enumerate(self.kept.layers):
                layer.keys, layer.values = getattr(self, f"keys_{i}"), getattr(self, f"values_{i}")  # the program's own, not copies
            out = self.decoder(input_ids=input_ids, encoder_hidden_states=read, past_key_values=EncoderDecoderCache(self.kept, Passing()),
                               use_cache=True, cache_position=position)
            return self.head(out.last_hidden_state * self.scale)

    return Reader().eval(), Writer().eval()


def _programs(model, max_seq_len: int) -> dict:
    import torch
    reader, writer = _halves(model, max_seq_len)
    ids, one = torch.ones((1, 10), dtype=torch.long), torch.zeros((1, 1), dtype=torch.long)
    n = torch.export.Dim("n", min=2, max=READ)
    with torch.no_grad():
        read = reader(ids)
        return {
            "text_encoder": torch.export.export(reader, (ids,), dynamic_shapes={"input_ids": {1: n}}, strict=False),
            "text_decoder": torch.export.export(writer, (one, read, torch.zeros(1, dtype=torch.long)),
                                                dynamic_shapes={"input_ids": None, "read": {1: n}, "position": None}, strict=False)}


def export(source: str, output: str, max_seq_len: int = 512, qlinear: str = "8da8w") -> dict:
    """[source], a snapshot of [ggufs.unpack], as [output], a .pte with the two methods, its matrices in [qlinear], and its weights
    in .ptd files beside it"""
    import torch
    import torchao.quantization  # noqa: F401
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, to_edge_transform_and_lower
    from executorch.exir.passes import MemoryPlanningPass
    from optimum.executorch.passes.remove_padding_idx_embedding_pass import RemovePaddingIdxEmbeddingPass
    from optimum.exporters.executorch.quantization import quantize_model_
    from .llm import _data
    from .paged import outside, paged, sharded
    started, out = time.time(), Path(output)
    work = out.with_name(f".pair-{out.stem}")
    shutil.rmtree(work, ignore_errors=True)
    try:
        with paged(work / "pages"), sharded(), torch.no_grad():
            model = _model(source)
            quantize_model_(model, qlinear_config=qlinear, qembedding_config="8w")
            model.requires_grad_(False)  # or the lowering traces a training step
            made = to_edge_transform_and_lower(
                _programs(model, max_seq_len), partitioner=[XnnpackPartitioner()],
                compile_config=EdgeCompileConfig(_check_ir_validity=False, _skip_dim_order=True),
                constant_methods={"get_max_seq_len": max_seq_len, "get_max_read_len": READ}, transform_passes=[RemovePaddingIdxEmbeddingPass()])
            del model
            made = made.to_executorch(config=ExecutorchBackendConfig(
                extract_delegate_segments=True, external_constants=outside, do_quant_fusion_and_const_prop=True,
                memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False)))
            part = out.with_name(f".{out.name}.part")
            with open(part, "wb") as f:
                made.write_to_file(f)
            part.replace(out)
            made.write_tensor_data_to_file(str(work))
        data = _data(work, out)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {"pte": str(out), "ptd": data, "max_seq_len": max_seq_len, "qlinear": qlinear, "seconds": round(time.time() - started, 1)}


def reference(source: str) -> dict:
    """The model in float32: what it writes of [PROBE], [STEPS] tokens, and the logits after the last of them, for [export]'s program"""
    import torch
    from transformers import AutoTokenizer
    model = _model(source)
    ids = AutoTokenizer.from_pretrained(source)(PROBE)["input_ids"]
    written = [int(json.loads((Path(source) / "config.json").read_text())["decoder_start_token_id"])]
    with torch.no_grad():
        read = model.get_encoder()(torch.tensor([ids])).last_hidden_state
        while True:
            logits = model(encoder_outputs=(read,), decoder_input_ids=torch.tensor([written]), use_cache=False).logits[0, -1]
            if len(written) == STEPS:
                return {"ids": ids, "written": written, "logits": logits.tolist()}
            written.append(int(logits.argmax()))
