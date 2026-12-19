package modelrt.convert

import modelrt.python.PythonWorker
import java.nio.file.Files
import java.nio.file.Path

public open class ConversionException(message: String) : RuntimeException(message)

/**
 * A converter's own Python environment (a uv venv made by setupEnvs.sh), isolated from everything else on the machine:
 *  - the venv's interpreter is called directly, never the system Python;
 *  - `-E -s` ignore PYTHON* variables and the user site-packages, and PYTHONPATH, PYTHONHOME and conda
 *    variables are removed, so no outside package can be imported;
 *  - the venv's bin/ is put first on PATH (as `activate` does), since tools such as executorch's flatc live there;
 *  - it runs from the converter's directory.
 *
 * Its converter is used through [worker]: AmieConversion's `amieconv` package, which imports the converter's
 * modules from [importPaths] and calls their functions.
 */
public class PythonEnv(
    public val name: String,
    public val directory: Path,
    public val venv: Path,
    /** AmieConversion's worker script, `amieconv/worker.py` */
    private val workerScript: Path,
    /** Where the converter's modules are imported from */
    public val importPaths: List<Path> = listOf(directory),
) {
    public val python: Path = venv.resolve("bin/python")

    public fun check(): PythonEnv {
        if (!Files.isExecutable(python)) {
            throw ConversionException("no Python environment for $name at $venv; run setupEnvs.sh $name")
        }
        return this
    }

    /** The worker of this environment, started on its first call. */
    public val worker: PythonWorker by lazy { PythonWorker(this, workerScript, importPaths) }

    internal fun isolate(env: MutableMap<String, String>) {
        env.keys.removeAll { it.startsWith("PYTHON") || it.startsWith("CONDA") || it == "VIRTUAL_ENV" || it == "__PYVENV_LAUNCHER__" }
        env["VIRTUAL_ENV"] = venv.toString()
        env["PATH"] = venv.resolve("bin").toString() + (env["PATH"]?.let { ":$it" } ?: "")
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
    }

    override fun toString(): String = "PythonEnv($name, $venv)"
}
