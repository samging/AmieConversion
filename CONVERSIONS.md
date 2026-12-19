# Conversions: from → to

Every conversion passes through one shared format: the **ExportedProgram** `.pt2`, which is what
`torch.export.save` writes. Anything that becomes an ExportedProgram can become an ExecuTorch `.pte` or a
CoreML `.mlpackage`.

```
 PyTorch nn.Module ──torch.export.save──┐
                                        ▼
 model.onnx ──AOTI4onnx──▶ ExportedProgram .pt2 ──pt2Topte─────▶ model.pte + model.ptd ──▶ C++ runtime / Kotlin
     │                                    └────pt2ToMlmodel──▶ model.mlpackage (CoreML, macOS)
     └──AOTI4onnx --format aoti──▶ AOTInductor .pt2 (libtorch only; not an input to anything here)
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
| PyTorch model | ExportedProgram `.pt2` | `torch.export.save(torch.export.export(model, example_inputs), "program.pt2")` | your own code |
| `.pte` (+ `.ptd`) | outputs | `runtime/dist/<os>-<arch>/amie_run model.pte model.ptd`, or Kotlin | C++ runtime |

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
runtime/build.sh      # only for running .pte files: builds runtime/dist/<os>-<arch>/libamie_runtime + amie_run
```

## Each step by hand

The commands below are what `convert.sh` runs. They are run from the repository root. Each converter's environment
is used directly, so nothing is installed globally and no converter sees another's packages.

### ONNX → ExportedProgram `.pt2` (AOTI4onnx)

```sh
AOTI4onnx/.venv/bin/python AOTI4onnx/onnx_aoti/onnx_aoti.py \
    --input model.onnx --output program.pt2 --input-shape 1,3,224,224 [--dtype float32|float16|bfloat16]
```

The ONNX graph is converted to PyTorch (`onnx2pytorch`, plus the checked op handlers in `onnx_op_handler.py`),
exported with `torch.export`, and saved. The input and output shapes are stored inside the archive as
`model_meta.json`. Supported: single-output models with static shapes. Not supported: ops whose output shape
depends on values (`NonZero`, `Unique`, `NonMaxSuppression`, `Loop`, `If`). `AOTI4onnx/onnx_aoti/documentation.html`
has the details, and `--format aoti` compiles an AOTInductor package instead.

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
| C++ smoke test | `runtime/dist/macos-aarch64/amie_run model.pte model.ptd` (feeds 0.5 to every float32 input) |
| Kotlin | `amie.loadPte(Path.of("model.pte"), listOf(Path.of("model.ptd")))`, see the README |
| Kotlin CLI | `cd kotlin && ./gradlew run --args="run model.pte model.ptd"` |
| Python | `(source pt2Topte/.venv/bin/activate && python pt2Topte/runtime.py model.pte model.ptd)` |

If no `.ptd` is given, the runtime loads `<name>.ptd` from next to the `.pte` when that file exists.

## The same conversions from Kotlin

`Amie` runs the same converters in the same environments. It also caches every result by content in
`~/.cache/amie` (`AMIE_CACHE_DIR`), so a second call starts no Python.

| From → to | Kotlin | Kotlin CLI (`cd kotlin && ./gradlew run --args="..."`) |
|---|---|---|
| `.onnx` → ExportedProgram | `amie.programFromOnnx(onnx, inputShape)` | |
| `.onnx` → `.pte` + `.ptd` | `amie.pteFromOnnx(onnx, inputShape, backend)` | `pte model.onnx --shape 1,3,224,224 [--portable]` |
| `.onnx` → loaded model | `amie.loadOnnx(onnx, inputShape, backend)` | `onnx model.onnx --shape 1,3,224,224` |
| ExportedProgram → `.pte` + `.ptd` | `amie.pteFromProgram(program, backend, externalWeights)` | `pte program.pt2` |
| ExportedProgram → loaded model | `amie.loadProgram(program, backend)` | `program program.pt2` |
| `.onnx` → `.mlpackage` | `amie.coreMLFromOnnx(onnx, output, inputShape)` | `coreml model.onnx out.mlpackage --shape ...` |
| ExportedProgram → `.mlpackage` | `amie.coreMLFromProgram(program, output)` | `coreml program.pt2 out.mlpackage` |

For uncached conversions to paths you choose, use `Converters(layout)`: `onnxToProgram`, `programToPte` and
`programToCoreML`. CLI paths are relative to the repository root.

## Versions that must agree

| What | Where it is pinned | Why |
|---|---|---|
| torch 2.11.0 | `AOTI4onnx/requirements.txt`, `pt2Topte/requirements.txt`, `setupEnvs.sh` (pt2ToMlmodel) | An ExportedProgram saved by one torch version may not load in another. |
| executorch 1.2.0 | `pt2Topte/requirements.txt` and `ET_VERSION` in `runtime/build.sh` | The runtime must read the `.pte` format the converter writes. |

After changing either version, run `./setupEnvs.sh` and `runtime/build.sh --clean` again. Also delete
`~/.cache/amie`: the cache key covers converter sources and requirements, but not what is installed in the
environments.
