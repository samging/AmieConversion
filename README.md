# Model conversion and ExecuTorch runtime

Converts models to ExecuTorch with Python, runs them with a C++ runtime behind a C API, and exposes both to the
JVM as a Kotlin library.

**How to convert from one format to another: [CONVERSIONS.md](CONVERSIONS.md).** In short:

```sh
./convert.sh model.onnx model.pte --shape 1,3,224,224     # also: .onnx -> .pt2 / .mlpackage, .pt2 -> .pte / .mlpackage
```

```
model.onnx ──AOTI4onnx──▶ program.pt2 ──pt2Topte────▶ model.pte + model.ptd ──▶ runtime/ (C++, C API) ──▶ kotlin/ (library)
                          (ExportedProgram)  └─pt2ToMlmodel─▶ model.mlpackage (CoreML)
```

| Part | What it is | Runs in |
|---|---|---|
| `AOTI4onnx/` | ONNX → `torch.export` ExportedProgram (`--format aoti`: AOTInductor package) | `AOTI4onnx/.venv` |
| `pt2Topte/` | ExportedProgram → ExecuTorch `.pte`, weights in a `.ptd` (XNNPACK or portable kernels) | `pt2Topte/.venv` |
| `pt2ToMlmodel/` | ExportedProgram → CoreML `.mlpackage` (also `seqPipeline.sh`) | `pt2ToMlmodel/venv` |
| `runtime/` | `libpte_runtime`: ExecuTorch 1.2 built from source, linked statically, behind the C API in `pte_runtime.h` | native |
| `kotlin/` | The `modelrt` library: tensors and models on the C API, conversions, a content-addressed cache | JVM 22+ |
| `convert.sh` | Any supported from → to conversion, in one command, in the right environments | shell |
| `testConverters.sh` | Each converter's pytest suite with line coverage (fails below 50%) | each converter's env |

The ExportedProgram is the format the converters share. Every converter is Python, in its own uv environment;
torch is pinned to 2.11.0 in all three so a program written by one loads in the others.

## Set up

```sh
./setupEnvs.sh          # one isolated venv per converter (uv, Python 3.12), with pytest and pytest-cov
runtime/build.sh        # fetches ExecuTorch v1.2.0 (only the submodules it needs) and builds the runtime
./testConverters.sh     # converter unit tests with coverage
cd kotlin && ./gradlew test   # end-to-end tests: converters, runtime, CoreML (JDK 22+)
```

The repository holds only sources. `runtime/build.sh` downloads ExecuTorch into `runtime/third_party/` and writes
`runtime/dist/<os>-<arch>/libpte_runtime.{dylib,so}` and `pte_run`, a smoke test of the C API:
`runtime/dist/macos-aarch64/pte_run model.pte model.ptd`. All three folders are ignored by git; rebuild them on
each machine. The Gradle build bundles the library into the jar when `runtime/dist` exists.
ExecuTorch's version (`ET_VERSION` in `runtime/build.sh`) must match `executorch` in `pt2Topte/requirements.txt`.

## Kotlin library

There is no command line on the JVM side: the Kotlin module is a library for other projects to call. Install it
in the local Maven repository and depend on it:

```sh
cd kotlin && ./gradlew publishToMavenLocal      # modelrt:modelrt:0.1.0, with the native library bundled
```

```kotlin
// build.gradle.kts of the calling project
repositories { mavenLocal() }
dependencies { implementation("modelrt:modelrt:0.1.0") }
```

```kotlin
import modelrt.ModelPipeline
import modelrt.runtime.Tensor

val pipeline = ModelPipeline()   // finds the converters (modelrt.root / MODELRT_ROOT / working directory / ~/.local/share/modelrt/addOn)

// ONNX -> ExportedProgram -> .pte + .ptd, each step converted once and cached in ~/.cache/modelrt (MODELRT_CACHE_DIR)
pipeline.loadOnnx(Path.of("model.onnx"), inputShape = longArrayOf(1, 3, 224, 224)).use { model ->
    println(model.signature())                     // inputs / outputs: dtype and shape
    Tensor.full(0.5f, 1, 3, 224, 224).use { x ->
        model.forward(x).forEach { y -> println(y.toFloatArray().take(5)); y.close() }
    }
}

pipeline.loadProgram(Path.of("program.pt2"))           // from an ExportedProgram
pipeline.loadPte(Path.of("model.pte"), listOf(Path.of("model.ptd")))   // a .pte you already have
pipeline.coreMLFromOnnx(Path.of("model.onnx"), Path.of("model.mlpackage"))
```

| Package | Public API |
|---|---|
| `modelrt` | `ModelPipeline`: conversions (cached) and loading, in one object |
| `modelrt.runtime` | `ExecuTorchRuntime` (the engine only), `Model`, `Tensor`, `DType`, `MethodSignature`, `NativeRuntimeException` |
| `modelrt.convert` | `Converters` (uncached), `ConversionCache`, `ConverterLayout`, `PythonEnv`, `PteBackend`, `ExportDType`, `ConversionException` |

The module is compiled in Kotlin's explicit API mode, so every public declaration is marked `public` on purpose.

- **Isolation.** Each conversion runs `<converter>/<venv>/bin/python -E -s` from the converter's directory, with
  `PYTHON*` and conda variables removed and the venv's `bin/` first on `PATH` (executorch calls its `flatc` there).
- **Cache.** An entry's key covers the source file's content, the options, and the converter's sources and
  `requirements.txt` (tests excluded). Entries are built in a temporary directory and renamed into place, so
  concurrent processes are safe.
- **Threads.** One model can be used from several threads. Calls on one model run one at a time, because an
  ExecuTorch method reuses its memory. Load one model per thread for parallel runs.
- **Native access.** Run the JVM with `--enable-native-access=ALL-UNNAMED`. The jar's manifest and the Gradle test
  task already set it.
- **Runtime library.** Found at `-Dmodelrt.runtime.lib` / `MODELRT_RUNTIME_LIB`, else the copy bundled in the jar,
  else `runtime/dist/<os>-<arch>/` under the converters' root.

## Runtime C API

`runtime/include/pte_runtime.h`: `pte_model_load`, `pte_model_run`, `pte_outputs_get`, `pte_last_error` and the
rest. These are the only symbols `libpte_runtime` exports. ExecuTorch, XNNPACK and flatbuffers stay hidden, so they
can't clash with other native libraries in the same process. Any language with a C FFI can call it; the Kotlin
library does so through `java.lang.foreign`. `cmake --install runtime/build --prefix <dir>` installs the library,
the header and `pte_run`.

A `.pte` loaded without a `.ptd` picks up `<name>.ptd` next to it. An XNNPACK program whose weights are missing is
refused with a message, because ExecuTorch's XNNPACK delegate would otherwise dereference a null pointer.

## Converter tests

`./testConverters.sh [AOTI4onnx] [pt2Topte] [pt2ToMlmodel]` runs each converter's suite in its own environment and
reports line coverage of the converter's code (`COVERAGE_MIN`, default 50).

| Converter | Tests | Covers |
|---|---|---|
| AOTI4onnx | `onnx_aoti/tests/` (`test_converter.py`, `test_ops.py`, `test_op_handler.py`) | graph rewrites, export, metadata, command line, 87 ONNX ops against ONNX Runtime |
| pt2Topte | `tests/` | example inputs, XNNPACK / portable lowering, `.ptd` weights, verification, command line, `runtime.py`, helpers |
| pt2ToMlmodel | `tests/` | ExportedProgram and TorchScript to CoreML, prediction against PyTorch, command line (macOS) |
