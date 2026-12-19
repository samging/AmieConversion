package amie.convert

import java.nio.file.Files
import java.nio.file.Path

/**
 * Where the converters and the runtime are. Each converter is a directory with its scripts and its own venv:
 * `.venv` (setupEnvs.sh) or `venv` (pt2ToMlmodel, seqPipeline.sh).
 *
 * [discover] looks, in order, at the system property `amie.root`, the environment variable `AMIE_ROOT`, the
 * working directory and its parents, and the install location of MOVE_Convertors.sh
 * (`~/.local/share/amie/addOn`).
 */
class AmieLayout(
    val onnxConverter: Path,
    val pteConverter: Path,
    val coremlConverter: Path,
    val root: Path? = null,
) {
    val onnxEnv: PythonEnv get() = env(ONNX, onnxConverter)
    val pteEnv: PythonEnv get() = env(PTE, pteConverter)
    val coremlEnv: PythonEnv get() = env(COREML, coremlConverter)

    private fun env(name: String, dir: Path): PythonEnv {
        val venv = listOf(".venv", "venv").map(dir::resolve).firstOrNull { Files.isExecutable(it.resolve("bin/python")) }
            ?: dir.resolve(".venv")
        return PythonEnv(name, dir, venv)
    }

    companion object {
        const val ONNX = "AOTI4onnx"
        const val PTE = "pt2Topte"
        const val COREML = "pt2ToMlmodel"

        /** The layout of a checkout or install whose converters are subdirectories of [root]. */
        fun of(root: Path): AmieLayout {
            val r = root.toAbsolutePath().normalize()
            return AmieLayout(r.resolve(ONNX), r.resolve(PTE), r.resolve(COREML), r)
        }

        fun discover(): AmieLayout {
            System.getProperty("amie.root")?.let { return of(Path.of(it)) }
            System.getenv("AMIE_ROOT")?.let { return of(Path.of(it)) }
            var dir: Path? = Path.of("").toAbsolutePath()
            while (dir != null) {
                if (isRoot(dir)) return of(dir)
                dir = dir.parent
            }
            val installed = Path.of(System.getProperty("user.home"), ".local/share/amie/addOn")
            if (isRoot(installed)) return of(installed)
            throw ConversionException(
                "no converters found: set -Damie.root or AMIE_ROOT to the directory holding $ONNX, $PTE and $COREML",
            )
        }

        private fun isRoot(dir: Path) = listOf(ONNX, PTE).all { Files.isDirectory(dir.resolve(it)) }
    }
}
