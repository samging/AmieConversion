# Conversions: from → to

Every conversion passes through one shared format: the **ExportedProgram** `.pt2`, which is what
`torch.export.save` writes. Anything that becomes an ExportedProgram can become an ExecuTorch `.pte` or a
CoreML `.mlpackage`.

```
 PyTorch nn.Module ──torch.export.save──┐
                                        ▼
 model.onnx ──AOTI4onnx──▶ ExportedProgram .pt2 ──pt2Topte─────▶ model.pte + model.ptd ──▶ C++ runtime / Kotlin
     │                                    └────pt2ToMlmodel──▶ model.mlpackage (CoreML, macOS)
     └──AOTI4onnx (--aoti) ───▶ AOTInductor .pt2 ──▶ libaoti_runtime (libtorch) / Kotlin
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
| language model `.gguf` | ExportedProgram `.pt2`, `.pte` | Kotlin: `pipeline.languageModels` (`unpack`, `exportProgram`, `lower`) | llm2pte |
| language model `.gguf` with its projector `mmproj.gguf` (Granite Docling, SmolVLM) | `.pte` that reads pictures | Kotlin: `pipeline.languageModels` (`unpackPictures`, `exportPictures`, `referencePictures`) | llm2pte |
| PyTorch model | ExportedProgram `.pt2` | `torch.export.save(torch.export.export(model, example_inputs), "program.pt2")` | your own code |
| `.pte` (+ `.ptd`) | outputs | `runtime/dist/<os>-<arch>/pte_run model.pte model.ptd`, or Kotlin | C++ runtime |
| `.mlpackage` | outputs | Kotlin: `pipeline.loadCoreML(path)` | CoreML runtime (macOS) |
| AOTInductor `.pt2` | outputs | Kotlin: `pipeline.loadAoti(path)` | AOTI runtime (libtorch) |

Converting **out of** a `.pte`, `.mlpackage` or AOTInductor `.pt2` is not possible. Those are compiled
formats with no graph left to convert. Keep the `.onnx` or the ExportedProgram as your source.

`convert.sh` chooses the converter from the two file extensions and runs each one in that converter's own
environment. Progress goes to stderr. The last lines on stdout are the files it wrote. When the input is ONNX and
the output is a `.pte` or `.mlpackage`, the intermediate ExportedProgram is kept next to the output as
`<name>.program.pt2`.

### `convert.sh` options

| Option | Applies to | Meaning |
|---|---|---|
| `--shape 1,3,224,224` | `.onnx` input | Static input shape. Default: the model's own shape, with dynamic dimensions set to 1. Pass it whenever the model has dynamic dimensions. |
| `--backend xnnpack\|portable` | `.pte` output | `xnnpack` (default) hands supported ops to XNNPACK, which is fast on CPU. `portable` uses only ExecuTorch's own kernels. |
| `--weights external\|embedded` | `.pte` output | `external` (default) puts the weights in `<name>.ptd` next to the `.pte`. `embedded` keeps them inside the `.pte`. |
| `--verify` | `.pte` output | Runs the result in ExecuTorch's Python runtime and compares it with the ExportedProgram. |
| `--aoti` | `.onnx` → `.pt2` | Writes an AOTInductor package, compiled for libtorch, instead of an ExportedProgram. |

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

For uncached conversions to paths you choose, use `Converters(layout)`: `onnxToProgram`, `programToPte` and
`programToCoreML`.

## Versions that must agree

| What | Where it is pinned | Why |
|---|---|---|
| torch 2.11.0 | `AOTI4onnx/requirements.txt`, `pt2Topte/requirements.txt`, `pt2ToMlmodel/requirements.txt`, `llm2pte/requirements.txt` | An ExportedProgram saved by one torch version may not load in another. |
| executorch 1.2.0 | `pt2Topte/requirements.txt` and `ET_VERSION` in `runtime/build.sh` | The runtime must read the `.pte` format the converter writes. |

After changing either version, run `./setupEnvs.sh` and `runtime/build.sh --clean` again. Also delete
`~/.cache/modelrt`: the cache key covers converter sources and requirements, but not what is installed in the
environments.
