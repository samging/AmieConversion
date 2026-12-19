package modelrt.convert

import java.nio.file.Files
import java.nio.file.Path

/**
 * Where the converters and the runtime are. Each converter is a directory with its scripts and its own venv:
 * `.venv` (setupEnvs.sh) or `venv` (pt2ToMlmodel, seqPipeline.sh).
 *
 * [discover] looks, in order, at the system property `modelrt.root`, the environment variable `MODELRT_ROOT`, the
 * working directory and its parents, and the install location of MOVE_Convertors.sh
 * (`~/.local/share/modelrt/addOn`).
 */
public class ConverterLayout(
    public val onnxConverter: Path,
    public val pteConverter: Path,
    public val coremlConverter: Path,
    public val root: Path? = null,
) {
    public val onnxEnv: PythonEnv get() = env(ONNX, onnxConverter)
    public val pteEnv: PythonEnv get() = env(PTE, pteConverter)
    public val coremlEnv: PythonEnv get() = env(COREML, coremlConverter)

    private fun env(name: String, dir: Path): PythonEnv {
        val venv = listOf(".venv", "venv").map(dir::resolve).firstOrNull { Files.isExecutable(it.resolve("bin/python")) }
            ?: dir.resolve(".venv")
        return PythonEnv(name, dir, venv)
    }

    public companion object {
        public const val ONNX: String = "AOTI4onnx"
        public const val PTE: String = "pt2Topte"
        public const val COREML: String = "pt2ToMlmodel"

        /** The layout of a checkout or install whose converters are subdirectories of [root]. */
        public fun of(root: Path): ConverterLayout {
            val r = root.toAbsolutePath().normalize()
            return ConverterLayout(r.resolve(ONNX), r.resolve(PTE), r.resolve(COREML), r)
        }

        public fun discover(): ConverterLayout {
            System.getProperty("modelrt.root")?.let { return of(Path.of(it)) }
            System.getenv("MODELRT_ROOT")?.let { return of(Path.of(it)) }
            var dir: Path? = Path.of("").toAbsolutePath()
            while (dir != null) {
                if (isRoot(dir)) return of(dir)
                dir = dir.parent
            }
            val installed = Path.of(System.getProperty("user.home"), ".local/share/modelrt/addOn")
            if (isRoot(installed)) return of(installed)
            throw ConversionException(
                "no converters found: set -Dmodelrt.root or MODELRT_ROOT to the directory holding $ONNX, $PTE and $COREML",
            )
        }

        private fun isRoot(dir: Path) = listOf(ONNX, PTE).all { Files.isDirectory(dir.resolve(it)) }
    }
}
