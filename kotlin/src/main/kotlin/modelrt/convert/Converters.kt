package modelrt.convert

import java.nio.file.Files
import java.nio.file.Path

/** Element type the ONNX model is converted in. */
public enum class ExportDType(public val cliName: String) { FLOAT32("float32"), FLOAT16("float16"), BFLOAT16("bfloat16") }

/** How pt2Topte lowers a program: XNNPACK delegate (fast CPU), or ExecuTorch's portable kernels only. */
public enum class PteBackend(public val cliName: String) { XNNPACK("xnnpack"), PORTABLE("portable") }

/** An ExecuTorch program and the .ptd files with its weights (empty when they are embedded in the .pte). */
public data class PteFiles(val pte: Path, val ptd: List<Path>)

/**
 * The three Python converters, each run in its own environment:
 *
 * ```
 * ONNX --onnxToProgram--> ExportedProgram .pt2 --programToPte----> .pte + .ptd   (ExecuTorch runtime)
 *                                              \--programToCoreML-> .mlpackage   (CoreML)
 * ```
 * The ExportedProgram (torch.export.save) is the format every converter shares.
 */
public class Converters(public val layout: ConverterLayout = ConverterLayout.discover()) {

    /** ONNX -> ExportedProgram, with AOTI4onnx. [inputShape] pins a static input shape (default: from the model). */
    public fun onnxToProgram(
        onnx: Path,
        output: Path,
        inputShape: LongArray? = null,
        dtype: ExportDType = ExportDType.FLOAT32,
    ): Path {
        requireFile(onnx, "ONNX model")
        val args = mutableListOf(
            "onnx_aoti/onnx_aoti.py",
            "--format", "program",
            "--input", onnx.abs(),
            "--output", output.abs(),
            "--dtype", dtype.cliName,
        )
        if (inputShape != null) args += listOf("--input-shape", inputShape.joinToString(","))
        prepare(output)
        layout.onnxEnv.run(args)
        return produced(output)
    }

    /**
     * ExportedProgram -> ExecuTorch, with pt2Topte. With [externalWeights] the weights are written next to
     * [output] as `<name>.ptd`. [verify] also runs the result in ExecuTorch's Python runtime and compares it
     * with the ExportedProgram.
     */
    public fun programToPte(
        program: Path,
        output: Path,
        backend: PteBackend = PteBackend.XNNPACK,
        externalWeights: Boolean = true,
        verify: Boolean = false,
    ): PteFiles {
        requireFile(program, "ExportedProgram")
        val args = mutableListOf(
            "main.py",
            "--input", program.abs(),
            "--output", output.abs(),
            "--backend", backend.cliName,
            "--weights", if (externalWeights) "external" else "embedded",
        )
        if (verify) args += "--verify"
        prepare(output)
        val ptd = output.resolveSibling(output.fileName.toString().substringBeforeLast('.') + ".ptd")
        Files.deleteIfExists(ptd)
        layout.pteEnv.run(args)
        return PteFiles(produced(output), listOfNotNull(ptd.takeIf { Files.isRegularFile(it) }))
    }

    /** ExportedProgram -> CoreML .mlpackage, with pt2ToMlmodel (macOS). */
    public fun programToCoreML(program: Path, output: Path): Path {
        requireFile(program, "ExportedProgram")
        prepare(output)
        layout.coremlEnv.run(listOf("main.py", "--input", program.abs(), "--output", output.abs()))
        return produced(output)
    }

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

    private fun Path.abs(): String = toAbsolutePath().normalize().toString()
}
