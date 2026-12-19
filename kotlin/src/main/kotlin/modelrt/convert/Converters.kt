package modelrt.convert

import modelrt.plan.InputPlan
import java.nio.file.Files
import java.nio.file.Path
import java.time.Duration

/** Element type the ONNX model is converted in. */
public enum class ExportDType(public val cliName: String) { FLOAT32("float32"), FLOAT16("float16"), BFLOAT16("bfloat16") }

/** How pt2Topte lowers a program: XNNPACK delegate (fast CPU), or ExecuTorch's portable kernels only. */
public enum class PteBackend(public val cliName: String) { XNNPACK("xnnpack"), PORTABLE("portable") }

/** An ExecuTorch program and the .ptd files with its weights (empty when they are embedded in the .pte). */
public data class PteFiles(val pte: Path, val ptd: List<Path>)

/**
 * The three converters, used as Python libraries by AmieConversion's `amieconv`, each in its own environment's
 * worker (one long-lived process each, called by module and function, never by command line):
 *
 * ```
 * ONNX --onnxToProgram--> ExportedProgram .pt2 --programToPte----> .pte + .ptd   amieconv.export (AOTI4onnx), amieconv.lower (pt2Topte)
 *  \                                           \--programToCoreML-> .mlpackage   amieconv.lower (pt2ToMlmodel)
 *   \--onnxToAoti--> AOTInductor .pt2                                             amieconv.export (AOTI4onnx)
 * ```
 * What an ONNX model is converted *with*, its inputs ([InputPlan]), comes from the rules (modelrt.plan) and its
 * digest; here nothing is decided. Uncached: [modelrt.ModelPipeline] caches.
 */
public class Converters(public val layout: ConverterLayout = ConverterLayout.discover()) : AutoCloseable {

    /** What [path] (ONNX, a .pt2, TorchScript) is, from amieconv.digest: its JSON. */
    @Suppress("UNCHECKED_CAST")
    public fun digest(path: Path): Map<String, Any?> {
        if (!Files.exists(path)) throw ConversionException("no model at $path")
        return layout.onnxEnv.worker.call("amieconv.digest", "any_file", mapOf("path" to path), Duration.ofMinutes(10)) as Map<String, Any?>
    }

    /** ONNX -> ExportedProgram with [inputs] (each pinned to its shape), floats computed in [dtype]. */
    public fun onnxToProgram(onnx: Path, output: Path, inputs: List<InputPlan>, dtype: ExportDType = ExportDType.FLOAT32): Path {
        requireFile(onnx, "ONNX model")
        prepare(output)
        layout.onnxEnv.worker.call("amieconv.export", "onnx_to_program", exportArgs(onnx, output, inputs, dtype))
        return produced(output)
    }

    /** ONNX -> AOTInductor package (compiled for libtorch, AotiRuntime runs it), with its inputs in `model_meta.json`. */
    public fun onnxToAoti(onnx: Path, output: Path, inputs: List<InputPlan>, dtype: ExportDType = ExportDType.FLOAT32): Path {
        requireFile(onnx, "ONNX model")
        prepare(output)
        layout.onnxEnv.worker.call("amieconv.export", "onnx_to_aoti", exportArgs(onnx, output, inputs, dtype))
        return produced(output)
    }

    private fun exportArgs(onnx: Path, output: Path, inputs: List<InputPlan>, dtype: ExportDType) =
        mapOf("onnx" to onnx, "output" to output, "inputs" to inputs.map { it.toJson() }, "dtype" to dtype.cliName)

    /**
     * ExportedProgram -> ExecuTorch, with pt2Topte. With [externalWeights] the weights are written next to [output] as
     * `<name>.ptd`; the program's inputs and outputs go beside it as `<name>.meta.json`.
     */
    public fun programToPte(program: Path, output: Path, backend: PteBackend = PteBackend.XNNPACK, externalWeights: Boolean = true): PteFiles {
        requireFile(program, "ExportedProgram")
        prepare(output)
        val ptd = output.resolveSibling(output.fileName.toString().substringBeforeLast('.') + ".ptd")
        Files.deleteIfExists(ptd)
        layout.pteEnv.worker.call(
            "amieconv.lower", "program_to_pte",
            mapOf("program" to program, "output" to output, "backend" to backend.cliName, "external_weights" to externalWeights),
        )
        return PteFiles(produced(output), listOfNotNull(ptd.takeIf { Files.isRegularFile(it) }))
    }

    /** ExportedProgram -> CoreML .mlpackage, with pt2ToMlmodel (macOS). */
    public fun programToCoreML(program: Path, output: Path): Path {
        requireFile(program, "ExportedProgram")
        prepare(output)
        layout.coremlEnv.worker.call("amieconv.lower", "program_to_mlpackage", mapOf("program" to program, "output" to output))
        return produced(output)
    }

    /** Ends the environments' workers; the next call starts them again. */
    override fun close(): Unit = layout.stopWorkers()

    private fun requireFile(path: Path, what: String) {
        if (!Files.isRegularFile(path)) throw ConversionException("no $what at $path")
    }

    private fun prepare(output: Path) {
        output.toAbsolutePath().parent?.let { Files.createDirectories(it) }
    }

    private fun produced(output: Path): Path {
        if (!Files.exists(output)) throw ConversionException("the converter finished but wrote nothing at $output")
        return output
    }
}
