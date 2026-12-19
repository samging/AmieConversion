# AmieConversion

Converts models to ExecuTorch and runs them from Kotlin through a C++ runtime.

**How to convert from one format to another: [CONVERSIONS.md](CONVERSIONS.md).** In short:

```sh
./convert.sh model.onnx model.pte --shape 1,3,224,224     # also: .onnx -> .pt2 / .mlpackage, .pt2 -> .pte / .mlpackage
```

```
model.onnx ──AOTI4onnx──▶ program.pt2 ──pt2Topte────▶ model.pte + model.ptd ──▶ runtime/ (C++, ExecuTorch) ──▶ kotlin/
                          (ExportedProgram)  └─pt2ToMlmodel─▶ model.mlpackage (CoreML)
```

| Part | What it is | Runs in |
|---|---|---|
| `AOTI4onnx/` | ONNX → `torch.export` ExportedProgram (`--format aoti`: AOTInductor package) | `AOTI4onnx/.venv` |
| `pt2Topte/` | ExportedProgram → ExecuTorch `.pte`, weights in a `.ptd` (XNNPACK or portable kernels) | `pt2Topte/.venv` |
| `pt2ToMlmodel/` | ExportedProgram → CoreML `.mlpackage` (unchanged; also `seqPipeline.sh`) | `pt2ToMlmodel/venv` |
| `runtime/` | `libamie_runtime`: ExecuTorch 1.2 built from source, linked statically, a few C functions | native |
| `kotlin/` | The `amie` API: tensors and models on the runtime, conversions, a content-addressed cache | JVM 22+ |
| `convert.sh` | Any supported from → to conversion, in one command, in the right environments | shell |

The ExportedProgram is the format the converters share. Every converter is Python, in its own uv environment;
torch is pinned to 2.11.0 in all three so a program written by one loads in the others.

## Set up

```sh
./setupEnvs.sh          # one isolated venv per converter (uv, Python 3.12)
runtime/build.sh        # fetches ExecuTorch v1.2.0 (only the submodules it needs) and builds the runtime
cd kotlin && ./gradlew test   # end-to-end tests: converters, runtime, CoreML (JDK 22+)
```

The repository holds only sources. `runtime/build.sh` downloads ExecuTorch into `runtime/third_party/` and writes
`runtime/dist/<os>-<arch>/libamie_runtime.{dylib,so}` and `amie_run`, a smoke test:
`runtime/dist/macos-aarch64/amie_run model.pte model.ptd`. All three folders are ignored by git; rebuild them on
each machine. The Gradle build bundles the library into the jar when `runtime/dist` exists.
ExecuTorch's version (`ET_VERSION` in `runtime/build.sh`) must match `executorch` in `pt2Topte/requirements.txt`.

## Kotlin

```kotlin
val amie = Amie()   // finds the converters (amie.root / AMIE_ROOT / working directory / ~/.local/share/amie/addOn)

// ONNX -> ExportedProgram -> .pte + .ptd, each step converted once and cached in ~/.cache/amie (AMIE_CACHE_DIR)
amie.loadOnnx(Path.of("model.onnx"), inputShape = longArrayOf(1, 3, 224, 224)).use { model ->
    println(model.signature())                     // inputs / outputs: dtype and shape
    Tensor.full(0.5f, 1, 3, 224, 224).use { x ->
        model.forward(x).forEach { y -> println(y.toFloatArray().take(5)); y.close() }
    }
}

amie.loadProgram(Path.of("program.pt2"))           // from an ExportedProgram
amie.loadPte(Path.of("model.pte"), listOf(Path.of("model.ptd")))   // a .pte you already have
amie.coreMLFromOnnx(Path.of("model.onnx"), Path.of("model.mlpackage"))
```

Lower level: `ExecuTorchRuntime.default().load(pte, ptd)` for the engine only, `Converters(layout)` for the converters
without the cache. The CLI is the same API: `./gradlew run --args="onnx model.onnx --shape 1,3,224,224"` (see `amie.cli`).

- **Isolation.** Each conversion runs `<converter>/<venv>/bin/python -E -s` from the converter's directory, with
  `PYTHON*` and conda variables removed and the venv's `bin/` first on `PATH` (executorch calls its `flatc` there).
- **Cache.** An entry's key covers the source file's content, the options, and the converter's sources and
  `requirements.txt`. Entries are built in a temporary directory and renamed into place, so concurrent processes
  are safe.
- **Threads.** One model can be used from several threads. Calls on one model run one at a time, because an
  ExecuTorch method reuses its memory. Load one model per thread for parallel runs.
- **Native access.** Run the JVM with `--enable-native-access=ALL-UNNAMED`. The jar's manifest and the Gradle tasks
  already set it.

## Runtime C API

`runtime/include/amie_runtime.h`. These are the only symbols the library exports. ExecuTorch, XNNPACK and flatbuffers
stay hidden, so they can't clash with other native libraries in the JVM. A `.pte` loaded without a `.ptd` picks up
`<name>.ptd` next to it. An XNNPACK program whose weights are missing is refused with a message, because ExecuTorch's
XNNPACK delegate would otherwise dereference a null pointer.
