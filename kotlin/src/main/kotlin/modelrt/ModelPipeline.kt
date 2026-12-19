package modelrt

import modelrt.convert.ConverterLayout
import modelrt.convert.ConversionCache
import modelrt.convert.Converters
import modelrt.convert.ExportDType
import modelrt.convert.PteBackend
import modelrt.convert.PteFiles
import modelrt.runtime.ExecuTorchRuntime
import modelrt.runtime.Model
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.atomic.AtomicInteger

/**
 * Conversions and the ExecuTorch runtime behind one object.
 *
 * ```
 * val pipeline = ModelPipeline()
 * pipeline.loadOnnx(Path.of("model.onnx"), inputShape = longArrayOf(1, 3, 224, 224)).use { model ->
 *     Tensor.full(0.5f, 1, 3, 224, 224).use { x -> val (y) = model.forward(x); println(y.toFloatArray().take(5)) }
 * }
 * ```
 * ONNX and ExportedProgram files are converted once: the results are cached by content (see [ConversionCache]),
 * so later loads, in this process or a new one, go straight to the runtime without starting Python.
 */
public class ModelPipeline(
    public val layout: ConverterLayout = ConverterLayout.discover(),
    public val cache: ConversionCache = ConversionCache.default(),
    runtime: ExecuTorchRuntime? = null,
) {
    public val converters: Converters = Converters(layout)

    /** The runtime is loaded on first use, so conversions work without it being built. */
    public val runtime: ExecuTorchRuntime by lazy { runtime ?: ExecuTorchRuntime.default(layout.root) }

    private val conversionCount = AtomicInteger()

    /** How many conversions this object ran, as opposed to found in the cache. */
    public val conversionsRun: Int get() = conversionCount.get()

    /** ONNX -> ExportedProgram (.pt2), cached. */
    public fun programFromOnnx(onnx: Path, inputShape: LongArray? = null, dtype: ExportDType = ExportDType.FLOAT32): Path {
        val key = ConversionCache.key(
            "onnx->program",
            cache.contentHash(onnx),
            "shape=${inputShape?.joinToString(",") ?: "auto"}",
            "dtype=${dtype.cliName}",
            cache.sourcesHash(layout.onnxConverter),
        )
        val (dir, _) = cached(key) { converters.onnxToProgram(onnx, it.resolve(PROGRAM), inputShape, dtype) }
        return dir.resolve(PROGRAM)
    }

    /** ExportedProgram -> .pte + .ptd, cached. */
    public fun pteFromProgram(program: Path, backend: PteBackend = PteBackend.XNNPACK, externalWeights: Boolean = true): PteFiles {
        val key = ConversionCache.key(
            "program->pte",
            cache.contentHash(program),
            "backend=${backend.cliName}",
            "external=$externalWeights",
            cache.sourcesHash(layout.pteConverter),
        )
        val (dir, _) = cached(key) { converters.programToPte(program, it.resolve(PTE), backend, externalWeights) }
        val ptd = dir.resolve(PTD)
        return PteFiles(dir.resolve(PTE), listOfNotNull(ptd.takeIf { Files.isRegularFile(it) }))
    }

    /** ONNX -> ExportedProgram -> .pte + .ptd, each step cached. */
    public fun pteFromOnnx(
        onnx: Path,
        inputShape: LongArray? = null,
        backend: PteBackend = PteBackend.XNNPACK,
        dtype: ExportDType = ExportDType.FLOAT32,
    ): PteFiles = pteFromProgram(programFromOnnx(onnx, inputShape, dtype), backend)

    public fun loadOnnx(onnx: Path, inputShape: LongArray? = null, backend: PteBackend = PteBackend.XNNPACK): Model =
        loadPte(pteFromOnnx(onnx, inputShape, backend))

    public fun loadProgram(program: Path, backend: PteBackend = PteBackend.XNNPACK): Model =
        loadPte(pteFromProgram(program, backend))

    public fun loadPte(files: PteFiles): Model = runtime.load(files.pte, files.ptd)

    public fun loadPte(pte: Path, ptd: List<Path> = emptyList()): Model = runtime.load(pte, ptd)

    /** ExportedProgram -> CoreML .mlpackage at [output] (pt2ToMlmodel, macOS). Not cached: the output is yours. */
    public fun coreMLFromProgram(program: Path, output: Path): Path = converters.programToCoreML(program, output)

    /** ONNX -> ExportedProgram (cached) -> CoreML .mlpackage at [output]. */
    public fun coreMLFromOnnx(onnx: Path, output: Path, inputShape: LongArray? = null): Path =
        coreMLFromProgram(programFromOnnx(onnx, inputShape), output)

    private fun cached(key: String, build: (Path) -> Unit): Pair<Path, Boolean> =
        cache.entry(key) { staging ->
            conversionCount.incrementAndGet()
            build(staging)
        }

    private companion object {
        const val PROGRAM = "program.pt2"
        const val PTE = "model.pte"
        const val PTD = "model.ptd"
    }
}
