# Conversions: from → to

Every conversion passes through one shared format: the **ExportedProgram** `.pt2`, which is what
`torch.export.save` writes. Anything that becomes an ExportedProgram can become an ExecuTorch `.pte`, a
CoreML `.mlpackage` or an AOTInductor package. ONNX, TorchScript `.pt`, a GGUF and a PyTorch model all do.

```
 PyTorch nn.Module ──torch.export.save──┐
 TorchScript .pt ──TS2EPConverter───────┤
 model.gguf ──llm2pte───────────────────┤
                                        ▼
 model.onnx ──AOTI4onnx──▶ ExportedProgram .pt2 ──pt2Topte─────▶ model.pte + model.ptd ──▶ C++ runtime / Kotlin
     │                                    └────pt2ToMlmodel──▶ model.mlpackage (CoreML, macOS)
     │                                    └────AOTInductor───┐
     └──AOTI4onnx (--aoti) ──────────────────────────────────┴▶ AOTInductor .pt2 ──▶ libaoti_runtime (libtorch) / Kotlin
```

## At a glance

| From | To | One command | Converter(s), each in its own venv |
|---|---|---|---|
| `.onnx` | ExportedProgram `.pt2` | `./convert.sh model.onnx program.pt2 --shape 1,3,224,224` | AOTI4onnx |
| `.onnx` | `.pte` + `.ptd` | `./convert.sh model.onnx model.pte --shape 1,3,224,224` | AOTI4onnx → pt2Topte |
| `.onnx` | `.mlpackage` | `./convert.sh model.onnx model.mlpackage --shape 1,3,224,224` | AOTI4onnx → pt2ToMlmodel |
| `.onnx` | AOTInductor `.pt2` | `./convert.sh model.onnx compiled.pt2 --aoti --shape 1,3,224,224` | AOTI4onnx |
| ExportedProgram `.pt2` | `.pte` + `.ptd` | `./convert.sh program.pt2 model.pte` | pt2Topte |
| ExportedProgram `.pt2` | `.mlpackage` | `./convert.sh program.pt2 model.mlpackage` | pt2ToMlmodel |
| ExportedProgram `.pt2` | AOTInductor `.pt2` | `./convert.sh program.pt2 compiled.pt2 --aoti` | AOTI4onnx's PyTorch |
| TorchScript `.pt` | `.pt2`, `.pte` + `.ptd`, `.mlpackage`, AOTInductor `.pt2` | `./convert.sh model.pt model.pte --shape 1,3,224,224` | AOTI4onnx's PyTorch → as from a `.pt2` |
| language model `.gguf` | `.mlpackage`, AOTInductor `.pt2` | `./convert.sh model.gguf model.mlpackage --tokens 512`, or Kotlin: `languageModels` (`unpack`, `exportPlain`) | llm2pte → pt2ToMlmodel, AOTI4onnx |
| language model `.gguf` | ExportedProgram `.pt2`, `.pte` | Kotlin: `pipeline.languageModels` (`unpack`, `exportProgram`, `lower`) | llm2pte |
| language model `.gguf` with its projector `mmproj.gguf` (Granite Docling, SmolVLM) | `.pte` that reads pictures | Kotlin: `pipeline.languageModels` (`unpackPictures`, `exportPictures`, `referencePictures`) | llm2pte |
| PyTorch model | ExportedProgram `.pt2` | `torch.export.save(torch.export.export(model, example_inputs), "program.pt2")` | your own code |
| `.pte` (+ `.ptd`) | outputs | `runtime/dist/<os>-<arch>/pte_run model.pte model.ptd`, or Kotlin | C++ runtime |
| `.mlpackage` | outputs | Kotlin: `pipeline.loadCoreML(path)` | CoreML runtime (macOS) |
| AOTInductor `.pt2` | outputs | Kotlin: `pipeline.loadAoti(path)` | AOTI runtime (libtorch) |

Converting **out of** a `.pte`, `.mlpackage` or AOTInductor `.pt2` is not possible. Those are compiled
formats with no graph left to convert. Keep the `.onnx`, the `.pt`, the GGUF or the ExportedProgram as your source.

**TorchScript** says no shapes. They are read from the weights an input first goes into: the channels of a convolution, the
width of a matrix, an embedding's ids. Height and width come from the configs beside the file, else 224, or give `--shape`.
A `.pt` written by `torch.save` holds weights or a pickled object, no graph, and is refused.

**A GGUF** becomes two kinds of program. The `.pt2` and `.pte` use ExecuTorch's LLM kernels, 8 or 4 bit weights and a cache
kept inside. CoreML and AOTInductor have none of those kernels: theirs is `forward(input_ids [1, n], position_ids [1, n])` in float,
which gives the logits after the last token and reads the whole text again for each one. Good for a small model; Vektor
takes up to 1.5B parameters there. A T5 and a model that reads pictures are `.pte` only (the latter converts as a text model).

**An ONNX text generator** (a decoder with `past_key_values.*` inputs) converts without its cache: the program reads the whole
text at each run and gives the logits after the last token. ONNX Runtime's own operators in it (`GroupQueryAttention`,
`RotaryEmbedding`, `SimplifiedLayerNormalization`, `SkipSimplifiedLayerNormalization`) have converters; `MatMulNBits`, of the
4-bit files, has none.

**GELU and RMS norm.** XNNPACK and coremltools take GELU's tanh form for the exact one, and coremltools scales an RMS norm's
input without its epsilon. Both are written out in plain operators before the lowering, so a Gemma answers as its source does.
CoreML computes in float16; when a run on the example inputs has values that float16 can't hold, all but the operators with
the weights compute in float32.

`convert.sh` chooses the converter from the two file extensions and runs each one in that converter's own
environment. Progress goes to stderr. The last lines on stdout are the files it wrote. When the input is ONNX and
the output is a `.pte` or `.mlpackage`, the intermediate ExportedProgram is kept next to the output as
`<name>.program.pt2`.

### `convert.sh` options

| Option | Applies to | Meaning |
|---|---|---|
| `--shape 1,3,224,224` | `.onnx`, `.pt` input | Static input shape. Default: the model's own shape, with dynamic dimensions set to 1. Pass it whenever the model has dynamic dimensions. |
| `--backend xnnpack\|portable` | `.pte` output | `xnnpack` (default) hands supported ops to XNNPACK, which is fast on CPU. `portable` uses only ExecuTorch's own kernels. |
| `--weights external\|embedded` | `.pte` output | `external` (default) puts the weights in `<name>.ptd` next to the `.pte`. `embedded` keeps them inside the `.pte`. |
| `--verify` | `.pte` output | Runs the result in ExecuTorch's Python runtime and compares it with the ExportedProgram. |
| `--tokens 512` | `.gguf`, `.pt` input, an `.onnx` text generator | How long a text is, with its answer. Default: 512 for CoreML, AOTInductor and an ONNX, 1024 for ExecuTorch from a GGUF, 128 for a `.pt`. |
| `--aoti` | any → `.pt2` | Writes an AOTInductor package, compiled for libtorch, instead of an ExportedProgram. |

## Before the first conversion

```sh
./setupEnvs.sh        # AOTI4onnx/.venv, pt2Topte/.venv, pt2ToMlmodel/venv (uv, Python 3.12, torch 2.11.0)
runtime/build.sh      # only for running .pte files: builds runtime/dist/<os>-<arch>/libpte_runtime + pte_run
```

## Each step by hand

The commands below are what `convert.sh` runs. They are run from the repository root. Each converter's environment
is used directly, so nothing is installed globally and no converter sees another's packages.

### ONNX → ExportedProgram `.pt2` (AOTI4onnx)

```sh
AOTI4onnx/.venv/bin/python AOTI4onnx/onnx_aoti/onnx_aoti.py \
    --input model.onnx --output compiled.pt2 --program program.pt2 --input-shape 1,3,224,224 [--dtype float32|float16|bfloat16]
```

The ONNX graph is converted to PyTorch (`onnx2pytorch`, plus the checked op handlers in `onnx_op_handler.py`),
exported with `torch.export`, and saved. The input and output shapes are stored inside the archive as
`model_meta.json`. Supported: single-output models with static shapes. Not supported: ops whose output shape
depends on values (`NonZero`, `Unique`, `NonMaxSuppression`, `Loop`, `If`). `AOTI4onnx/onnx_aoti/documentation.html`
has the details. `--output` is the compiled AOTInductor package, `--program` the ExportedProgram; `convert.sh` writes a program without
compiling (`amieconv.export`).

### ExportedProgram `.pt2` → ExecuTorch `.pte` + `.ptd` (pt2Topte)

```sh
(source pt2Topte/.venv/bin/activate && python pt2Topte/main.py \
    --input program.pt2 --output out/model.pte [--backend xnnpack|portable] [--weights external|embedded] [--verify])
```

This writes `out/model.pte` (the program) and `out/model.ptd` (the weights). Activating the environment matters:
executorch calls the `flatc` binary that is installed in `pt2Topte/.venv/bin`. The last stdout line is JSON:
`{"pte": ..., "ptd": [...], "backend": ..., "inputs": [...]}`.

### ExportedProgram `.pt2` → CoreML `.mlpackage` (pt2ToMlmodel)

```sh
./seqPipeline.sh program.pt2 out/model.mlpackage
# or: pt2ToMlmodel/venv/bin/python pt2ToMlmodel/main.py --input program.pt2 --output out/model.mlpackage
```

coremltools 9.0 warns that torch 2.11 is untested (it was tested up to 2.7). The small test CNN still converts
and predicts within 2.3e-4 of PyTorch. CoreML computes in float16 by default.

### PyTorch model → ExportedProgram `.pt2`

```python
import torch
program = torch.export.export(model.eval(), (torch.randn(1, 3, 224, 224),))
torch.export.save(program, "program.pt2")   # optional: extra_files={"model_meta.json": json.dumps({...})}
```

Use torch 2.11 (any of the converter environments has it), so pt2Topte and pt2ToMlmodel can load the file.
`pt2Topte/helper/createptTwo.py` is a complete example.

## Running a `.pte`

| How | Command |
|---|---|
| C++ smoke test | `runtime/dist/macos-aarch64/pte_run model.pte model.ptd` (feeds 0.5 to every float32 input) |
| Kotlin | `pipeline.loadPte(Path.of("model.pte"), listOf(Path.of("model.ptd")))`, see the README |
| Python | `(source pt2Topte/.venv/bin/activate && python pt2Topte/runtime.py model.pte model.ptd)` |

If no `.ptd` is given, the Kotlin library loads `<name>.ptd` and `<name>.1.ptd`, `<name>.2.ptd`... from next to the `.pte`, as many
as there are; the C++ runtime `<name>.ptd`.

## The same conversions from Kotlin

`ModelPipeline` (package `modelrt`) uses the same converters in the same environments, as Python modules called
through one worker per environment (`amieconv`), never as command lines. It digests a model first, and its rules
choose every input's static shape and example (`Shapes`: batch, sequence, named dimensions); a model the rules rule out
is refused before Python converts anything. Every result is cached by content in `~/.cache/modelrt`
(`MODELRT_CACHE_DIR`), so a second call starts no Python.

| What | Kotlin (`val pipeline = ModelPipeline()`) |
|---|---|
| what a file is | `pipeline.digest(path)`: format version, opsets, inputs and outputs, operators |
| where it can go | `pipeline.plan(onnx, shapes)`: a `Route.Open` or `Route.Closed` (with the reasons) per `Target` |
| `.onnx` → ExportedProgram | `pipeline.programFromOnnx(onnx, shapes)` |
| `.onnx` → `.pte` + `.ptd` | `pipeline.pteFromOnnx(onnx, shapes, backend)` |
| `.onnx` → loaded model | `pipeline.loadOnnx(onnx, shapes, backend)` |
| TorchScript `.pt` → ExportedProgram | `pipeline.programFromTorchScript(pt, shapes)`; `writePte`, `writeMlpackage`, `writeAoti` and `writeProgram` take it too |
| ExportedProgram → `.pte` + `.ptd` | `pipeline.pteFromProgram(program, backend, externalWeights)` |
| ExportedProgram → loaded model | `pipeline.loadProgram(program, backend)` |
| `.onnx` → `.mlpackage` | `pipeline.mlpackageFromOnnx(onnx, shapes)` (cached), `pipeline.coreMLFromOnnx(onnx, output)` |
| `.onnx` → AOTInductor `.pt2` | `pipeline.aotiFromOnnx(onnx, shapes)` (cached) |
| any compiled file → loaded model | `pipeline.load(path)`, `pipeline.loadCoreML(path)`, `pipeline.loadAoti(path)` |
| ExportedProgram → `.mlpackage` | `pipeline.mlpackageFromProgram(program)` (cached), `pipeline.coreMLFromProgram(program, output)` |
| written where you keep models | `pipeline.writePte(source, output, shapes, backend)`, `writeMlpackage`, `writeAoti`, `writeProgram`: the last step written to `output` and not cached (the ExportedProgram before it is) |
| a conversion checked | `pipeline.verify(source, model, shapes)`: against ONNX Runtime (ONNX) or PyTorch (`.pt2`, TorchScript) |
| language model → `.pte` | `pipeline.languageModels`: `download(repo)`, `export(source, output, maxSeqLen, qlinear)`, `reference(source)`, and `LanguageModels.check(logits, reference)`: cosine at least 0.95 to the float32 original and the same next token among its best 5. The program's `forward(input_ids [1, n], cache_position [n])` keeps its cache between runs. HF_TOKEN for a gated repo |
| language model `.gguf` → `.pt2` → `.pte` | `languageModels.unpack(gguf, folder)`: its config, tokenizer and weights as a source, with its architecture and parameters; `exportProgram(source, "m.pt2", maxSeqLen, qlinear)`; `lower("m.pt2", "m.pte")`. Architectures: llama, mistral, qwen2, qwen3, gemma2, gemma3, phi3, gpt2, starcoder2, stablelm and others transformers builds as a causal language model |

`inputShape` (a `LongArray`) is still taken for a single-input model: it pins the first input.

For uncached conversions to paths you choose, use `Converters(layout)`: `onnxToProgram`, `torchScriptToProgram`, `programToPte`,
`programToCoreML` and `programToAoti`.

## Versions that must agree

| What | Where it is pinned | Why |
|---|---|---|
| torch 2.11.0 | `AOTI4onnx/requirements.txt`, `pt2Topte/requirements.txt`, `pt2ToMlmodel/requirements.txt`, `llm2pte/requirements.txt` | An ExportedProgram saved by one torch version may not load in another. |
| executorch 1.2.0 | `pt2Topte/requirements.txt`, `llm2pte/requirements.txt` | They write the same `.pte` format. |
| ExecuTorch 1.7.0 | `ET_VERSION` in `runtime/build.sh` | The runtime must not be older than the converters: ExecuTorch reads the `.pte` files of earlier versions. |

After changing either version, run `./setupEnvs.sh` and `runtime/build.sh --clean` again. Also delete
`~/.cache/modelrt`: the cache key covers converter sources and requirements, but not what is installed in the
environments.
