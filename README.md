# Model conversion and native runtimes

Converts models to ExecuTorch, CoreML and AOTInductor with Python, runs all three with native runtimes behind C APIs,
and exposes both to the JVM as a Kotlin library.

**How to convert from one format to another: [CONVERSIONS.md](CONVERSIONS.md).** In short:

```sh
./convert.sh model.onnx model.pte --shape 1,3,224,224     # from .onnx, .pt2, .pt or .gguf to .pte, .pt2, .mlpackage or --aoti
```

```
model.onnx ──AOTI4onnx──▶ program.pt2 ──pt2Topte────▶ model.pte + model.ptd ──▶ libpte_runtime (ExecuTorch)  ─┐
     │                    (ExportedProgram)  └─pt2ToMlmodel─▶ model.mlpackage ──▶ libpte_runtime (CoreML, macOS) ├─▶ kotlin/ (library)
     └──AOTI4onnx (--aoti) ───▶ compiled.pt2 ─────────────────────────────▶ libaoti_runtime (libtorch)     ─┘
```

| Part | What it is | Runs in |
|---|---|---|
| `AOTI4onnx/` | ONNX → `torch.export` ExportedProgram (`convert.sh --aoti`: AOTInductor package) | `AOTI4onnx/.venv` |
| `pt2Topte/` | ExportedProgram → ExecuTorch `.pte`, weights in a `.ptd` (XNNPACK or portable kernels) | `pt2Topte/.venv` |
| `pt2ToMlmodel/` | ExportedProgram → CoreML `.mlpackage` (also `seqPipeline.sh`) | `pt2ToMlmodel/venv` |
| `llm2pte/` | A causal language model's Hugging Face weights → ExecuTorch `.pte` with its KV cache inside, int4 linear layers on XNNPACK, no custom operators (optimum-executorch). For models whose ONNX is an ONNX Runtime GenAI build of 4-bit weights (`MatMulNBits`), which has no ONNX route; a full-precision ONNX decoder has one, without its cache. A `.gguf` takes it too: unpacked to those weights, then `.pt2`, then `.pte` | `llm2pte/.venv` |
| `llm2mlx/` | The same weights, or a `.gguf`, → a `.pte` for the GPU of a Mac with Apple silicon, on ExecuTorch's MLX backend (`amieconv/mlx.py`): 8-bit linear layers up to 1.5 billion parameters, 4-bit above, its KV cache kept by the runtime. Any operator MLX has not is refused: nothing falls back to the CPU unseen | `llm2mlx/.venv` |
| `runtime/` | `libpte_runtime`: ExecuTorch 1.2 built from source (XNNPACK, the optimized kernels, and the LLM and quantized kernels language models use), linked statically, behind `pte_runtime.h`; on macOS also CoreML, behind `coreml_runtime.h`. `libaoti_runtime`: AOTInductor packages on libtorch, behind `aoti_runtime.h`. `libpte_mlx_runtime` (`runtime/mlx/`): a `.pte` on MLX, below | native |
| `amieconv/` | AmieConversion's own Python: digests models, and calls the three converters **as libraries**, through one long-lived worker per environment (`worker.py`, JSON over stdin/stdout). The converters only convert; nothing here decides | each converter's env |
| `kotlin/` | The `modelrt` library: digest, rules and plan, conversions, checks, tensors and models on the C API, a content-addressed cache | JVM 22+ |
| `convert.sh` | Any supported from → to conversion, in one command, in the right environments | shell |
| `testConverters.sh` | Each converter's pytest suite with line coverage (fails below 50%) | each converter's env |

The ExportedProgram is the format the converters share. Every converter is Python, in its own uv environment;
torch is pinned to 2.11.0 in all three so a program written by one loads in the others.

## MLX, on Apple silicon

```
./setupEnvs.sh llm2mlx     # makes llm2mlx/.venv: executorch 1.7.0, and MLX as Apple publishes it (mlx-metal 0.32.5)
runtime/build.sh           # builds libpte_mlx_runtime too when that environment is there; needs the Command Line Tools, no Xcode
```

No environment variable has to be set. `libpte_mlx_runtime` is ExecuTorch's MLX delegate alone; at run time `MlxRuntime` links it to
`libexecutorch.dylib`, `libmlx.dylib` and `mlx.metallib` of `llm2mlx/.venv`. Elsewhere than on a Mac with Apple silicon
`MlxRuntime.unsupported()` says so and nothing is loaded; without the environment `MlxRuntime.unavailable(layout)` names the command above.

MLX chooses its kernels by the chip. What differs between generations:

| Chip | Numbers | Its GPU |
|---|---|---|
| M1, M2 | float16 (no bfloat16 in hardware; Gemma, which overflows float16, stays bfloat16) | the kernels for `applegpu_g13`, `g14` |
| M3, M4 | bfloat16 | the kernels for `applegpu_g15`, `g16` |
| M5 | bfloat16 | the neural accelerators in its GPU cores, from macOS 26.2: a prompt is read 2.4 times as fast |

MLX comes from `mlx-metal` and not from the ExecuTorch wheel because that one's copy is built for an older macOS, without the M5's kernels.

| To change, when needed | |
|---|---|
| `MODELRT_MLX_LIB`, `-Dmodelrt.mlx.lib` | another `libpte_mlx_runtime.dylib` |
| `MLX_METAL_GPU_ARCH` | MLX's own: the kernels of another chip, `applegpu_g13g` for an M1, to test them |
| `PTE_MLX_ENV`, `EXECUTORCH_SOURCE_DIR` | for `runtime/build.sh`: another environment, sources that are already there |

## Digest, plan, convert, check

The JVM never builds a command line for a converter. Every model goes through the same four steps:

```
digest   amieconv.digest: the format and its version (ONNX IR, opsets), inputs and outputs with their dtypes and open
         dimensions, operators, weight types, which integer inputs index a table (token ids and its vocabulary size)
plan     modelrt.plan.Rules: for each target (.pt2, .pte, .mlpackage, AOTI) a Route.Open with its steps or a
         Route.Closed with the reasons: operators the converter has no handler for, an opset the converter's onnx doesn't know, operators
         whose shapes depend on values, string inputs, a runtime missing here, a conversion that failed before.
         Every input is given a static shape (batch 1, a token input's sequence, a named dimension's size) and an
         example (token ids inside the vocabulary, a mask of ones, ...); float16 is promoted to float32
convert  amieconv.export / amieconv.lower, called as functions in the converter's worker with the plan's inputs;
         each step cached by content; a converter's refusal is remembered and closes that route until something changes
check    modelrt.verify: the converted model and its source (ONNX on ONNX Runtime, a .pt2 or TorchScript in PyTorch)
         get the same inputs, and every output must agree within the rules' tolerance (relative to the output's
         scale where the source or the runtime computes in float16)
```

The caller decides with a `when`:

```kotlin
val plan = pipeline.plan(onnx, Shapes(sequence = 128))
when (val route = plan.route(Target.PTE)) {
    is Route.Open -> pipeline.loadPte(pipeline.pteFromOnnx(onnx, plan.shapes)).use { model ->
        check(pipeline.verify(onnx, model, plan.shapes).passed)
    }
    is Route.Closed -> println("not on ExecuTorch: ${route.reasons}")
}
```

## Set up

```sh
./setupEnvs.sh          # installs the converters side by side, each in its own venv (uv, Python 3.12) with pytest
./setupEnvs.sh --check  # only says whether they work: a small model, onnx -> pt2 -> pte
runtime/build.sh        # fetches ExecuTorch v1.7.0 (only the submodules it needs) and builds the runtime
./testConverters.sh     # converter unit tests with coverage
cd kotlin && ./gradlew test   # end-to-end tests: converters, runtime, CoreML (JDK 22+)
```

Each converter's `installer.txt` names the script that installs it, a line `script<downloadNCONV_A.sh>`; the script is a file
of the converter's own folder, runs from anywhere, and takes its packages from `requirements.txt`. `setupEnvs.sh` runs them
at the same time, says which worked, and exits with 1 when one didn't, with the end of its log
(`installLogs/<converter>.log`). `AOTI4onnx`'s also builds its C++ library (`libaoti_ffi`, on LibTorch) where `LIBTORCH`, cmake
and kotlinc are there.

`installerGlobal.json` says where each converter, its environment and its install script are, relative to its own folder. It is
what modelrt, and so vektor, finds the converters by, and what vektor reads again when it changes. `setupEnvs.sh` and vektor's
`sharedLibrariesImport.sh` keep it true to the disk with `updateGlobalPaths.py --sync`; a converter kept elsewhere is named by
its absolute path: `python3 updateGlobalPaths.py --parentKey pt2Topte --childKey path --parameter /elsewhere/pt2Topte`.

The repository holds only sources. `runtime/build.sh` downloads ExecuTorch into `runtime/third_party/` and writes
`runtime/dist/<os>-<arch>/libpte_runtime.{dylib,so}` (with CoreML on macOS), `libaoti_runtime.{dylib,so}` (when
AOTI4onnx's environment has torch; it links that libtorch, from where it is, so it is not bundled in the jar) and
`pte_run`, a smoke test of the C API:
`runtime/dist/macos-aarch64/pte_run model.pte model.ptd`. All three folders are ignored by git; rebuild them on
each machine. The Gradle build bundles the library into the jar when `runtime/dist` exists.
ExecuTorch's version (`ET_VERSION` in `runtime/build.sh`) must not be older than `executorch` in `pt2Topte/requirements.txt`.
On a Mac the build takes two things otherwise than ExecuTorch does by itself, both for speed: attention's matrices go to
Apple's Accelerate, and the thread pool is a newer pthreadpool (`pthreadpool_commit`) whose workers spin longer before they
sleep, which costs some CPU time while a model runs and none when it doesn't.

### Image inputs, checks and merging

- **Open sizes** (`digest/ImageHints.kt`). Channels come from the weights of the first convolution an input reaches (1, 3
  or 4, first or last), then `num_channels`; height and width from the exporter's `imgsz` note, `preprocessor_config.json`,
  then `config.json`; else 3 and 224.
- **Detectors** (`verify/Detections.kt`). Rows with nearly the same score may come in another order: they are matched one
  to one, box, score and class together. At most 1% of them, at the cut end of the list, may be others.
- **Limits.** Where both sides compute in float32 and a model misses its limit by little, the source is run again with ONNX Runtime's
  optimizations off. The limit becomes twice what the source differs from itself by, never over ten times the usual.
- **Merging** (`amieconv/merge.py`, `Converters.mergeOnnx`). ONNX graphs in a chain or side by side, names kept apart
  by a key per model.

## Kotlin library

There is no command line on the JVM side: the Kotlin module is a library for other projects to call. Install it
in the local Maven repository and depend on it:

```sh
cd kotlin && ./gradlew publishToMavenLocal      # modelrt:modelrt:0.3.8, with libpte_runtime bundled
```

```kotlin
// build.gradle.kts of the calling project
repositories { mavenLocal() }
dependencies { implementation("modelrt:modelrt:0.3.8") }
```

```kotlin
import modelrt.ModelPipeline
import modelrt.runtime.Tensor

val pipeline = ModelPipeline()   // finds the converters (modelrt.root / MODELRT_ROOT / working directory / ~/.local/share/modelrt/addOn)

// ONNX -> ExportedProgram -> .pte + .ptd, each step converted once and cached in ~/.cache/modelrt (MODELRT_CACHE_DIR)
pipeline.loadOnnx(Path.of("model.onnx"), Shapes(dims = mapOf("height" to 224, "width" to 224))).use { model ->
    println(model.signature())                     // inputs / outputs: dtype and shape
    Tensor.full(0.5f, 1, 3, 224, 224).use { x ->
        model.forward(x).forEach { y -> println(y.toFloatArray().take(5)); y.close() }
    }
}

pipeline.loadProgram(Path.of("program.pt2"))           // from an ExportedProgram
pipeline.loadPte(Path.of("model.pte"), listOf(Path.of("model.ptd")))   // a .pte you already have
pipeline.coreMLFromOnnx(Path.of("model.onnx"), Path.of("model.mlpackage"))

// CoreML (macOS) and AOTInductor, converted (cached) and run on their own runtimes
pipeline.loadCoreML(pipeline.mlpackageFromOnnx(Path.of("model.onnx"), longArrayOf(1, 3, 224, 224)))
pipeline.loadAoti(pipeline.aotiFromOnnx(Path.of("model.onnx"), longArrayOf(1, 3, 224, 224)))

// Any compiled file on the runtime of its kind: .pte, .mlpackage / .mlmodel / .mlmodelc, an AOTInductor .pt2
pipeline.load(path).use { model: RuntimeModel -> println("${model.runtime}: ${model.inputs} -> ${model.outputs}") }
```

Every loaded model is a `RuntimeModel`: `runtime` ("executorch", "coreml", "aoti"), `inputs` and `outputs` (name,
dtype, shape), `forward(vararg tensors)`. `ModelKind.of(path)` says what a file is, and tells an AOTInductor `.pt2`
from an ExportedProgram by its content.

| Package | Public API |
|---|---|
| `modelrt` | `ModelPipeline`: digest, plan, conversions (cached), loading and checks, in one object; `ModelKind` |
| `modelrt.digest` | `ModelDigest`, `TensorDigest`, `Dim` |
| `modelrt.plan` | `Rules`, `ModelPlan`, `Route`, `Target`, `Shapes`, `InputPlan`, `Fill`, `Tolerance` |
| `modelrt.verify` | `Verifier`, `Verification`, `OnnxReference` (ONNX Runtime), `TorchReference` (PyTorch, in the worker) |
| `modelrt.python` | `PythonWorker`, `PythonCallException` (the Python type, message and traceback of what a converter raised) |
| `modelrt.runtime` | `RuntimeModel`, `TensorSpec`; `ExecuTorchRuntime` and `Model`; `CoreMLRuntime`, `CoreMLModel` and `ComputeUnits`; `AotiRuntime` and `AotiModel`; `Tensor`, `DType`, `MethodSignature`, `NativeRuntimeException` |
| `modelrt.convert` | `Converters` (uncached worker calls), `ConversionCache`, `ConverterLayout`, `PythonEnv`, `PteBackend`, `ExportDType`, `ConversionException` |

The module is compiled in Kotlin's explicit API mode, so every public declaration is marked `public` on purpose.

- **Workers.** Each environment has one worker, `<converter>/<venv>/bin/python -E -s amieconv/worker.py`, started on
  the first call and kept: it imports the converter's modules and runs `module.function(**kwargs)` per JSON request,
  one at a time. What libraries print goes to its stderr (the last lines come with an error). A call that outlives
  its timeout stops the worker; the next call starts another. `PYTHON*` and conda variables are removed and the
  venv's `bin/` is first on `PATH` (executorch calls its `flatc` there).
- **Names.** A `.pte` has no input names; the conversion writes them beside it as `<name>.meta.json` (and into an
  AOTI package as `model_meta.json`), and the runtime reads them back.
- **Cache.** An entry's key covers the source file's content, the options (the plan's inputs), and the sources and
  `requirements.txt` (tests excluded) of the converter and of `amieconv`. Digests are cached the same way. Entries are built in a temporary directory and renamed into place, so
  concurrent processes are safe.
- **Threads.** One model can be used from several threads. Calls on one model run one at a time, because an
  ExecuTorch method reuses its memory. Load one model per thread for parallel runs. A `.pte` runs on the CPU threads it is
  loaded with, `runtime.load(pte, threads = 4)`, else on as many as the processor has fast cores, and on a Mac whose slow
  cores ExecuTorch takes for fast ones on half as many again as the fast ones.
- **Native access.** Run the JVM with `--enable-native-access=ALL-UNNAMED`. The jar's manifest and the Gradle test
  task already set it.
- **Runtime library.** Found at `-Dmodelrt.runtime.lib` / `MODELRT_RUNTIME_LIB`, else the copy bundled in the jar,
  else `runtime/dist/<os>-<arch>/` under the converters' root. CoreML is in the same library. The AOTI library is found
  at `-Dmodelrt.aoti.lib` / `MODELRT_AOTI_LIB`, else `runtime/dist/<os>-<arch>/`; it is never bundled.
- **CoreML.** Inputs and outputs are the model's features, in sorted name order; `run(mapOf(name to tensor))` takes
  them by name. An `.mlpackage` is compiled on load into a temporary `.mlmodelc`, deleted on `close`. A float16 output
  comes back as float32. `ComputeUnits` picks CPU, GPU or the Neural Engine.
- **AOTI.** The inputs and outputs (names, dtypes, shapes) are the ones the conversion stores in the package's
  `model_meta.json`; an input of another shape is refused before the call.

## Runtime C API

`runtime/include/pte_runtime.h`: `pte_model_load`, `pte_model_run`, `pte_outputs_get`, `pte_last_error` and the
rest. `runtime/include/coreml_runtime.h` (macOS): `coreml_model_load`, `coreml_model_run`, … in the same library.
These are the only symbols `libpte_runtime` exports. `runtime/include/aoti_runtime.h`: `aotirt_model_load`,
`aotirt_model_run`, … are the only ones `libaoti_runtime` exports. ExecuTorch, XNNPACK and flatbuffers stay hidden, so they
can't clash with other native libraries in the same process. Any language with a C FFI can call it; the Kotlin
library does so through `java.lang.foreign`. `cmake --install runtime/build --prefix <dir>` installs the library,
the header and `pte_run`.

A `.pte` loaded without a `.ptd` picks up `<name>.ptd` next to it, and `<name>.1.ptd`, `<name>.2.ptd`... of a language model past 1 GB.
While a `.pte` is made its weights are on the disk, not in memory (`amieconv/paged.py`). An XNNPACK program whose weights are missing is
refused with a message, because ExecuTorch's XNNPACK delegate would otherwise dereference a null pointer.

## Converter tests

`./testConverters.sh [AOTI4onnx] [pt2Topte] [pt2ToMlmodel]` runs each converter's suite in its own environment and
reports line coverage of the converter's code (`COVERAGE_MIN`, default 50).

| Converter | Tests | Covers |
|---|---|---|
| AOTI4onnx | `onnx_aoti/tests/` (`test_converter.py`, `test_ops.py`, `test_op_handler.py`) | graph rewrites, export, metadata, command line, 87 ONNX ops against ONNX Runtime |
| pt2Topte | `tests/` | example inputs, XNNPACK / portable lowering, `.ptd` weights, verification, command line, `runtime.py`, helpers |
| pt2ToMlmodel | `tests/` | ExportedProgram and TorchScript to CoreML, prediction against PyTorch, command line (macOS) |
