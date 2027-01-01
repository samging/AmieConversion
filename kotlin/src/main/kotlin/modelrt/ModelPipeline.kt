package modelrt

import modelrt.convert.ConversionCache
import modelrt.convert.ConversionException
import modelrt.convert.ConverterLayout
import modelrt.convert.Converters
import modelrt.convert.ExportDType
import modelrt.convert.PteBackend
import modelrt.convert.PteFiles
import modelrt.digest.ImageHints
import modelrt.digest.ModelDigest
import modelrt.plan.InputPlan
import modelrt.plan.ModelPlan
import modelrt.plan.Route
import modelrt.plan.Rules
import modelrt.plan.Shapes
import modelrt.plan.Target
import modelrt.python.Json
import modelrt.python.PythonCallException
import modelrt.runtime.AotiModel
import modelrt.runtime.AotiRuntime
import modelrt.runtime.ComputeUnits
import modelrt.runtime.CoreMLModel
import modelrt.runtime.CoreMLRuntime
import modelrt.runtime.ExecuTorchRuntime
import modelrt.runtime.MlxRuntime
import modelrt.runtime.Model
import modelrt.runtime.RuntimeModel
import modelrt.verify.OnnxReference
import modelrt.verify.TorchReference
import modelrt.verify.Verification
import modelrt.verify.Verifier
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.atomic.AtomicInteger

/**
 * Digests, plans, conversions, runtimes and checks behind one object:
 *
 * ```
 * digest(model)  what the file is: its format's version, inputs, outputs, operators
 *   -> plan(model, shapes)  the rules' answer for each target: Route.Open (with the steps) or Route.Closed (with why)
 *     -> when (plan.route(Target.PTE)) { is Route.Open -> pteFromOnnx(...); is Route.Closed -> ... }
 *       -> verify(model, converted)  the converted model next to its source on ONNX Runtime or PyTorch
 * ```
 * Conversions are cached by content (see [ConversionCache]), so later loads, in this process or a new one, go
 * straight to the runtime without starting Python. A conversion the converter refused is remembered, and its route
 * is closed with that reason until the model, the options or a converter change, or [forgetFailures] is called.
 */
public class ModelPipeline(
    public val layout: ConverterLayout = ConverterLayout.discover(),
    public val cache: ConversionCache = ConversionCache.default(),
    runtime: ExecuTorchRuntime? = null,
) : AutoCloseable {
    public val converters: Converters = Converters(layout)

    /** Language models from their Hugging Face weights to ExecuTorch, with their check */
    public val languageModels: LanguageModels by lazy { LanguageModels(layout) }

    /** The runtime is loaded on first use, so conversions work without it being built. */
    public val runtime: ExecuTorchRuntime by lazy { runtime ?: ExecuTorchRuntime.default(layout.root) }

    /** The CoreML engine (macOS), in the same library as [runtime], loaded on first use. */
    public val coreml: CoreMLRuntime by lazy { CoreMLRuntime.default(layout.root) }

    /** ExecuTorch on a Mac's GPU, on MLX, loaded on first use; [MlxRuntime.unavailable] says whether it can be */
    public val mlx: MlxRuntime by lazy { MlxRuntime.default(layout) }

    /** The AOTInductor engine, libaoti_runtime on libtorch, loaded on first use. */
    public val aoti: AotiRuntime by lazy { AotiRuntime.default(layout.root) }

    private val conversionCount = AtomicInteger()

    /** How many conversions this object ran, as opposed to found in the cache. */
    public val conversionsRun: Int get() = conversionCount.get()

    // ---- What a model is, and where it can go ----

    /**
     * What [path] is. ONNX, an ExportedProgram and TorchScript are read by amieconv.digest (cached by content); a
     * `.pte`, an `.mlpackage` and an AOTInductor package are loaded on their runtime and asked.
     */
    public fun digest(path: Path): ModelDigest {
        val kind = ModelKind.of(path) ?: throw IllegalArgumentException("$path is no model file this library knows")
        return when (kind) {
            ModelKind.ONNX, ModelKind.PROGRAM, ModelKind.TORCHSCRIPT -> {
                val key = ConversionCache.key("digest", cache.contentHash(path), cache.sourcesHash(layout.library))
                @Suppress("UNCHECKED_CAST")
                val json = Json.parse(cache.text(key, "digest.json") { Json.write(converters.digest(path)) }) as Map<String, Any?>
                // Beside the cached digest, not in it: the configs beside a model can change while its file doesn't
                ModelDigest.of(kind, path, json).let { if (kind != ModelKind.PROGRAM) it.copy(images = ImageHints.of(path)) else it }
            }
            ModelKind.PTE, ModelKind.COREML, ModelKind.AOTI -> load(path).use { ModelDigest.of(kind, it) }
        }
    }

    /** Why a model of [kind] can't run on this machine, null when it can */
    public fun unavailable(kind: ModelKind): String? = when (kind) {
        ModelKind.PTE -> runCatching { runtime; null }.getOrElse { "no ExecuTorch runtime: ${it.message}" }
        ModelKind.COREML ->
            if (!CoreMLRuntime.supported) "CoreML runs on macOS only"
            else runCatching { coreml; null }.getOrElse { "no CoreML runtime: ${it.message}" }
        ModelKind.AOTI -> runCatching { aoti; null }.getOrElse { "no AOTI runtime: ${it.message}" }
        ModelKind.ONNX, ModelKind.PROGRAM, ModelKind.TORCHSCRIPT -> "$kind is a source: it is converted, not run here"
    }

    /**
     * Where [source] can go, target by target, decided by the [Rules] from its digest with [shapes], [dtype] and
     * [backend]: a route is closed by the rules, by a runtime this machine lacks, or by a conversion that failed before.
     */
    public fun plan(source: Path, shapes: Shapes = Shapes(), dtype: ExportDType = ExportDType.FLOAT32, backend: PteBackend = PteBackend.XNNPACK): ModelPlan {
        val digest = digest(source)
        val (inputs, inputsProblem) = try {
            Rules.inputs(digest, shapes, dtype) to null
        } catch (e: IllegalArgumentException) {
            null to e.message
        }
        val routeOf = { target: Target ->
            val reasons = Rules.problems(digest, target).toMutableList()
            if (reasons.isEmpty() && digest.kind != ModelKind.PROGRAM && inputs == null) reasons += "no inputs can be chosen: $inputsProblem"
            if (reasons.isEmpty() && digest.kind == ModelKind.TORCHSCRIPT && dtype != ExportDType.FLOAT32) reasons += TORCHSCRIPT_DTYPE
            if (reasons.isEmpty()) {
                when (target) {
                    Target.PTE -> unavailable(ModelKind.PTE)
                    Target.COREML -> unavailable(ModelKind.COREML)
                    Target.AOTI -> unavailable(ModelKind.AOTI)
                    Target.PROGRAM -> null
                }?.let { reasons += it }
            }
            if (reasons.isEmpty()) cache.failure(routeKey(target, source, inputs, dtype, backend))?.let { reasons += "it failed to convert before: $it" }
            if (reasons.isEmpty()) Route.Open(target, steps(digest.kind, target, backend)) else Route.Closed(target, reasons)
        }
        return ModelPlan(digest, shapes, inputs, inputsProblem, routeOf)
    }

    private fun steps(kind: ModelKind, target: Target, backend: PteBackend): List<String> = buildList {
        if (kind == ModelKind.ONNX && target != Target.AOTI) add("onnx -> pt2 (AOTI4onnx)")
        if (kind == ModelKind.TORCHSCRIPT) add("pt -> pt2 (PyTorch, TS2EPConverter)")
        when (target) {
            Target.PROGRAM -> {}
            Target.PTE -> add("pt2 -> pte + ptd (pt2Topte, ${backend.cliName})")
            Target.COREML -> add("pt2 -> mlpackage (pt2ToMlmodel)")
            Target.AOTI -> add(if (kind == ModelKind.ONNX) "onnx -> aoti package (AOTI4onnx, AOTInductor)" else "pt2 -> aoti package (AOTInductor)")
        }
    }

    /** Forgets every remembered failed conversion, so each is tried again. */
    public fun forgetFailures(): Int =
        cache.directory.resolve("failures").toFile().listFiles()?.count { it.delete() } ?: 0

    // ---- Conversions, each cached ----

    /** ONNX -> ExportedProgram (.pt2) with the inputs the rules choose for [shapes], cached. */
    public fun programFromOnnx(onnx: Path, shapes: Shapes = Shapes(), dtype: ExportDType = ExportDType.FLOAT32): Path {
        val inputs = inputsOf(onnx, Target.PROGRAM, shapes, dtype)
        val key = ConversionCache.key(
            "onnx->program", sourceHash(onnx), inputsKey(inputs), "dtype=${dtype.cliName}",
            cache.sourcesHash(layout.onnxConverter), cache.sourcesHash(layout.library),
        )
        return remembering(routeKey(Target.PROGRAM, onnx, inputs, dtype, null)) {
            cached(key) { converters.onnxToProgram(onnx, it.resolve(PROGRAM), inputs, dtype) }.first.resolve(PROGRAM)
        }
    }

    /** [inputShape] pins the first input; the rest are the rules' */
    public fun programFromOnnx(onnx: Path, inputShape: LongArray?, dtype: ExportDType = ExportDType.FLOAT32): Path =
        programFromOnnx(onnx, Shapes.of(inputShape), dtype)

    /** TorchScript (`.pt`) -> ExportedProgram (.pt2) with the inputs the rules choose for [shapes], cached. */
    public fun programFromTorchScript(torchscript: Path, shapes: Shapes = Shapes()): Path {
        val inputs = inputsOf(torchscript, Target.PROGRAM, shapes, ExportDType.FLOAT32)
        val key = ConversionCache.key("torchscript->program", sourceHash(torchscript), inputsKey(inputs), cache.sourcesHash(layout.library))
        return remembering(routeKey(Target.PROGRAM, torchscript, inputs, ExportDType.FLOAT32, null)) {
            cached(key) { converters.torchScriptToProgram(torchscript, it.resolve(PROGRAM), inputs) }.first.resolve(PROGRAM)
        }
    }

    /** The ExportedProgram [source] is converted by: made from ONNX or TorchScript (cached), or [source] itself when it is one */
    public fun programFrom(source: Path, shapes: Shapes = Shapes(), dtype: ExportDType = ExportDType.FLOAT32): Path = when (val kind = ModelKind.of(source)) {
        ModelKind.ONNX -> programFromOnnx(source, shapes, dtype)
        ModelKind.TORCHSCRIPT -> if (dtype == ExportDType.FLOAT32) programFromTorchScript(source, shapes) else throw ConversionException("${source.fileName}: $TORCHSCRIPT_DTYPE")
        ModelKind.PROGRAM -> source
        else -> throw ConversionException("$source is $kind: models are converted from ONNX, an ExportedProgram or TorchScript")
    }

    /** ExportedProgram -> .pte + .ptd, cached. */
    public fun pteFromProgram(program: Path, backend: PteBackend = PteBackend.XNNPACK, externalWeights: Boolean = true): PteFiles {
        val key = ConversionCache.key(
            "program->pte", cache.contentHash(program), "backend=${backend.cliName}", "external=$externalWeights",
            cache.sourcesHash(layout.pteConverter), cache.sourcesHash(layout.library),
        )
        val dir = remembering(routeKey(Target.PTE, program, null, null, backend)) {
            cached(key) { converters.programToPte(program, it.resolve(PTE), backend, externalWeights) }.first
        }
        val ptd = dir.resolve(PTD)
        return PteFiles(dir.resolve(PTE), listOfNotNull(ptd.takeIf { Files.isRegularFile(it) }))
    }

    /** ONNX -> ExportedProgram -> .pte + .ptd, each step cached. */
    public fun pteFromOnnx(
        onnx: Path,
        shapes: Shapes = Shapes(),
        backend: PteBackend = PteBackend.XNNPACK,
        dtype: ExportDType = ExportDType.FLOAT32,
    ): PteFiles {
        val inputs = inputsOf(onnx, Target.PTE, shapes, dtype)
        return remembering(routeKey(Target.PTE, onnx, inputs, dtype, backend)) { pteFromProgram(programFromOnnx(onnx, shapes, dtype), backend) }
    }

    public fun pteFromOnnx(onnx: Path, inputShape: LongArray?, backend: PteBackend = PteBackend.XNNPACK, dtype: ExportDType = ExportDType.FLOAT32): PteFiles =
        pteFromOnnx(onnx, Shapes.of(inputShape), backend, dtype)

    /** ONNX -> AOTInductor package, cached. */
    public fun aotiFromOnnx(onnx: Path, shapes: Shapes = Shapes(), dtype: ExportDType = ExportDType.FLOAT32): Path {
        val inputs = inputsOf(onnx, Target.AOTI, shapes, dtype)
        val key = ConversionCache.key(
            "onnx->aoti", sourceHash(onnx), inputsKey(inputs), "dtype=${dtype.cliName}",
            cache.sourcesHash(layout.onnxConverter), cache.sourcesHash(layout.library),
        )
        return remembering(routeKey(Target.AOTI, onnx, inputs, dtype, null)) {
            cached(key) { converters.onnxToAoti(onnx, it.resolve(AOTI), inputs, dtype) }.first.resolve(AOTI)
        }
    }

    public fun aotiFromOnnx(onnx: Path, inputShape: LongArray?, dtype: ExportDType = ExportDType.FLOAT32): Path =
        aotiFromOnnx(onnx, Shapes.of(inputShape), dtype)

    /** ExportedProgram -> CoreML .mlpackage, cached (pt2ToMlmodel, macOS). */
    public fun mlpackageFromProgram(program: Path): Path {
        val key = ConversionCache.key(
            "program->mlpackage", cache.contentHash(program), cache.sourcesHash(layout.coremlConverter), cache.sourcesHash(layout.library),
        )
        return remembering(routeKey(Target.COREML, program, null, null, null)) {
            cached(key) { converters.programToCoreML(program, it.resolve(MLPACKAGE)) }.first.resolve(MLPACKAGE)
        }
    }

    /** ONNX -> ExportedProgram -> CoreML .mlpackage, each step cached. */
    public fun mlpackageFromOnnx(onnx: Path, shapes: Shapes = Shapes()): Path {
        val inputs = inputsOf(onnx, Target.COREML, shapes, ExportDType.FLOAT32)
        return remembering(routeKey(Target.COREML, onnx, inputs, ExportDType.FLOAT32, null)) { mlpackageFromProgram(programFromOnnx(onnx, shapes)) }
    }

    public fun mlpackageFromOnnx(onnx: Path, inputShape: LongArray?): Path = mlpackageFromOnnx(onnx, Shapes.of(inputShape))

    /** ExportedProgram -> CoreML .mlpackage at [output] (pt2ToMlmodel, macOS). Not cached: the output is yours. */
    public fun coreMLFromProgram(program: Path, output: Path): Path = converters.programToCoreML(program, output)

    /** ONNX -> ExportedProgram (cached) -> CoreML .mlpackage at [output]. */
    public fun coreMLFromOnnx(onnx: Path, output: Path, inputShape: LongArray? = null): Path =
        coreMLFromProgram(programFromOnnx(onnx, inputShape), output)

    // ---- Conversions written where the caller keeps its models ----
    // The last step writes straight to the output, so nothing is kept twice; the ExportedProgram it is made from is
    // cached. A converter's refusal is remembered as in the cached conversions.

    /**
     * [source] (ONNX, TorchScript or an ExportedProgram) -> ExportedProgram (cached) -> `.pte` at [output], with its `.ptd` and
     * `.meta.json` beside it.
     */
    public fun writePte(
        source: Path,
        output: Path,
        shapes: Shapes = Shapes(),
        backend: PteBackend = PteBackend.XNNPACK,
        dtype: ExportDType = ExportDType.FLOAT32,
    ): PteFiles = through(Target.PTE, source, shapes, dtype, backend) { program ->
        conversionCount.incrementAndGet()
        converters.programToPte(program, output, backend)
    }

    /** [source] (ONNX, TorchScript or an ExportedProgram) -> ExportedProgram (cached) -> CoreML `.mlpackage` at [output] (macOS). */
    public fun writeMlpackage(source: Path, output: Path, shapes: Shapes = Shapes()): Path = through(Target.COREML, source, shapes, ExportDType.FLOAT32, null) { program ->
        conversionCount.incrementAndGet()
        converters.programToCoreML(program, output)
    }

    /** [source] (ONNX, TorchScript or an ExportedProgram) -> AOTInductor package at [output]; ONNX in one step. */
    public fun writeAoti(source: Path, output: Path, shapes: Shapes = Shapes(), dtype: ExportDType = ExportDType.FLOAT32): Path {
        if (ModelKind.of(source) != ModelKind.ONNX) return through(Target.AOTI, source, shapes, dtype, null) { program ->
            conversionCount.incrementAndGet()
            converters.programToAoti(program, output)
        }
        val inputs = inputsOf(source, Target.AOTI, shapes, dtype)
        return remembering(routeKey(Target.AOTI, source, inputs, dtype, null)) {
            conversionCount.incrementAndGet()
            converters.onnxToAoti(source, output, inputs, dtype)
        }
    }

    /** [source] (ONNX or TorchScript) -> ExportedProgram at [output]. */
    public fun writeProgram(source: Path, output: Path, shapes: Shapes = Shapes(), dtype: ExportDType = ExportDType.FLOAT32): Path {
        val inputs = inputsOf(source, Target.PROGRAM, shapes, dtype)
        val torchscript = ModelKind.of(source) == ModelKind.TORCHSCRIPT
        if (torchscript && dtype != ExportDType.FLOAT32) throw ConversionException("${source.fileName}: $TORCHSCRIPT_DTYPE")
        return remembering(routeKey(Target.PROGRAM, source, inputs, dtype, null)) {
            conversionCount.incrementAndGet()
            if (torchscript) converters.torchScriptToProgram(source, output, inputs) else converters.onnxToProgram(source, output, inputs, dtype)
        }
    }

    /** [last] on the ExportedProgram of [source]; what fails is remembered for the program and for the model it was made from */
    private fun <T> through(target: Target, source: Path, shapes: Shapes, dtype: ExportDType, backend: PteBackend?, last: (Path) -> T): T {
        fun lowered(program: Path) = remembering(routeKey(target, program, null, null, backend)) { last(program) }
        if (ModelKind.of(source) !in setOf(ModelKind.ONNX, ModelKind.TORCHSCRIPT)) return lowered(programFrom(source, shapes, dtype))
        val inputs = inputsOf(source, target, shapes, dtype)
        return remembering(routeKey(target, source, inputs, dtype, backend)) { lowered(programFrom(source, shapes, dtype)) }
    }

    /** The inputs a conversion of [source] to [target] takes; refused with the rules' reasons when it can't be converted */
    private fun inputsOf(source: Path, target: Target, shapes: Shapes, dtype: ExportDType): List<InputPlan> {
        val digest = digest(source)
        val problems = Rules.problems(digest, target)
        if (problems.isNotEmpty()) throw ConversionException("${source.fileName} can't be converted to ${target.label}: ${problems.joinToString("; ")}")
        return try {
            Rules.inputs(digest, shapes, dtype)
        } catch (e: IllegalArgumentException) {
            throw ConversionException("${source.fileName}: ${e.message}")
        }
    }

    // ---- Runtimes ----

    public fun loadOnnx(onnx: Path, shapes: Shapes = Shapes(), backend: PteBackend = PteBackend.XNNPACK): Model =
        loadPte(pteFromOnnx(onnx, shapes, backend))

    public fun loadOnnx(onnx: Path, inputShape: LongArray?, backend: PteBackend = PteBackend.XNNPACK): Model =
        loadOnnx(onnx, Shapes.of(inputShape), backend)

    public fun loadProgram(program: Path, backend: PteBackend = PteBackend.XNNPACK): Model = loadPte(pteFromProgram(program, backend))

    public fun loadPte(files: PteFiles): Model = runtime.load(files.pte, files.ptd)

    /** [threads]: the CPU threads it runs on, null for as many as the processor has fast cores */
    public fun loadPte(pte: Path, ptd: List<Path> = emptyList(), threads: Int? = null): Model = runtime.load(pte, ptd, threads)

    /** [loadPte] with its packed weights in the file [packed] and not in memory ([ExecuTorchRuntime.loadBounded]) */
    public fun loadPteBounded(pte: Path, packed: Path, ptd: List<Path> = emptyList(), threads: Int? = null): Model = runtime.loadBounded(pte, packed, ptd, threads)

    public fun loadCoreML(path: Path, units: ComputeUnits = ComputeUnits.ALL): CoreMLModel = coreml.load(path, units)

    public fun loadAoti(pt2: Path, runners: Int = 1): AotiModel = aoti.load(pt2, runners)

    /**
     * A model file on the runtime its kind runs on, converting none: a `.pte` (its `.ptd` beside it) on ExecuTorch, an
     * `.mlpackage` / `.mlmodel` / `.mlmodelc` on CoreML, an AOTInductor `.pt2` on libtorch. ONNX, an ExportedProgram and
     * TorchScript are sources, which are converted first, or run as a [reference].
     */
    public fun load(path: Path): RuntimeModel = when (val kind = ModelKind.of(path)) {
        ModelKind.PTE -> loadPte(path)
        ModelKind.COREML -> loadCoreML(path)
        ModelKind.AOTI -> loadAoti(path)
        ModelKind.ONNX, ModelKind.PROGRAM, ModelKind.TORCHSCRIPT -> throw IllegalArgumentException("$path is $kind, a source: convert it first")
        null -> throw IllegalArgumentException("$path is no model file this library runs")
    }

    // ---- Checks ----

    /** [source] as the reference its conversions are checked against: ONNX on ONNX Runtime, a .pt2 or TorchScript in PyTorch */
    public fun reference(source: Path): RuntimeModel = when (val kind = ModelKind.of(source)) {
        ModelKind.ONNX -> OnnxReference(source, cache = digest(source).cache)
        ModelKind.PROGRAM -> TorchReference(source, "program", layout.onnxEnv.worker, digest(source))
        ModelKind.TORCHSCRIPT -> TorchReference(source, "torchscript", layout.onnxEnv.worker, digest(source))
        else -> throw IllegalArgumentException("$source is $kind, compiled: it is checked against what it was converted from")
    }

    /**
     * Whether [candidate], converted from [source] with [shapes] and [dtype], answers as [source] does on its reference
     * runtime: the same inputs (the rules' examples) go to both, and every output must agree within the rules' tolerance.
     * A compiled [source] (a .pte, .mlpackage or AOTI package given as it is) must run on the rules' inputs and answer
     * finite numbers, there being nothing to compare it with.
     */
    public fun verify(source: Path, candidate: RuntimeModel, shapes: Shapes = Shapes(), dtype: ExportDType = ExportDType.FLOAT32): Verification {
        val kind = ModelKind.of(source)
        // A compiled model given as it is has nothing to be compared with: it must run on its own inputs
        if (kind == ModelKind.PTE || kind == ModelKind.COREML || kind == ModelKind.AOTI) {
            return try {
                Verifier.runs(candidate, Rules.inputs(ModelDigest.of(kind, candidate), shapes, dtype))
            } catch (e: IllegalArgumentException) {
                Verification(false, "no inputs can be made for it: ${e.message}", emptyList(), null)
            }
        }
        val digest = digest(source)
        val inputs = try {
            Rules.inputs(digest, shapes, dtype)
        } catch (e: IllegalArgumentException) {
            return Verification(false, "no inputs can be made for it: ${e.message}", emptyList(), null)
        }
        return try {
            // Only where both sides compute in float32: the other limits already allow for rounding
            val exact = kind == ModelKind.ONNX && candidate.runtime != "coreml" && !digest.halfPrecision && !digest.quantized && dtype == ExportDType.FLOAT32
            val again = if (exact) ({ OnnxReference(source, optimized = false, digest.cache) }) else null
            reference(source).use { Verifier.compare(it, candidate, inputs, Rules.tolerance(digest, candidate.runtime, dtype), again) }
        } catch (e: Exception) {
            Verification(false, "its source couldn't be run to compare with: ${e.message}", emptyList(), null)
        }
    }

    /** Ends the Python workers; the next conversion starts them again. */
    override fun close(): Unit = converters.close()

    // ---- The cache ----

    private fun cached(key: String, build: (Path) -> Unit): Pair<Path, Boolean> =
        cache.entry(key) { staging ->
            conversionCount.incrementAndGet()
            build(staging)
        }

    /** [block], its converter's refusal remembered under [key] (a timeout or a worker that died is not) */
    private fun <T> remembering(key: String, block: () -> T): T {
        cache.failure(key)?.let { throw ConversionException("it failed to convert before: $it") }
        return try {
            block()
        } catch (e: PythonCallException) {
            cache.recordFailure(key, e.message ?: e.type)
            throw e
        }
    }

    private fun routeKey(target: Target, source: Path, inputs: List<InputPlan>?, dtype: ExportDType?, backend: PteBackend?): String =
        ConversionCache.key(
            "route", target.name, sourceHash(source), inputs?.let(::inputsKey) ?: "-", dtype?.cliName ?: "-", backend?.cliName ?: "-",
            cache.sourcesHash(layout.onnxConverter), cache.sourcesHash(layout.pteConverter), cache.sourcesHash(layout.library),
        )

    /**
     * The content of [source] as a conversion reads it: for ONNX the model and every file its weights are kept in
     * (external data under any name), so a fine-tune that rewrites only the weights is another source. Each file's
     * hash is remembered by its path, size and time, so an unchanged file is not read again.
     */
    private fun sourceHash(source: Path): String {
        val own = cache.contentHash(source)
        if (ModelKind.of(source) != ModelKind.ONNX) return own
        val external = digest(source).externalFiles.map { source.resolveSibling(it) }.filter { Files.isRegularFile(it) }
            .filter { it.fileName.toString() != "${source.fileName}.data" } // already in contentHash
        return if (external.isEmpty()) own else ConversionCache.key(own, *external.map { "${it.fileName}=${cache.contentHash(it)}" }.toTypedArray())
    }

    private fun inputsKey(inputs: List<InputPlan>): String = inputs.joinToString(";") { "${it.name}:${it.dtype}:${it.shape}:${it.fill}:${it.high}" }

    private companion object {
        const val TORCHSCRIPT_DTYPE = "TorchScript keeps the types it was saved in; dtype is for ONNX"
        const val PROGRAM = "program.pt2"
        const val PTE = "model.pte"
        const val PTD = "model.ptd"
        const val AOTI = "package.pt2"
        const val MLPACKAGE = "model.mlpackage"
    }
}
