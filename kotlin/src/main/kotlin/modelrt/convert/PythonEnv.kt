package modelrt.convert

import java.io.IOException
import java.nio.file.Files
import java.nio.file.Path
import java.time.Duration
import java.util.concurrent.TimeUnit

public class ConversionException(message: String) : RuntimeException(message)

/** What a finished Python process printed. */
public class PythonResult(public val stdout: String, public val stderr: String)

/**
 * A converter's own Python environment (a uv venv made by setupEnvs.sh), and a way to run its scripts isolated
 * from everything else on the machine:
 *  - the venv's interpreter is called directly, never the system Python;
 *  - `-E -s` ignore PYTHON* variables and the user site-packages, and PYTHONPATH, PYTHONHOME and conda
 *    variables are removed, so no outside package can be imported;
 *  - the venv's bin/ is put first on PATH (as `activate` does), since tools such as executorch's flatc live there;
 *  - the script runs from the converter's directory, so its own modules import as they do on the command line.
 */
public class PythonEnv(public val name: String, public val directory: Path, public val venv: Path) {
    public val python: Path = venv.resolve("bin/python")

    public fun check(): PythonEnv {
        if (!Files.isExecutable(python)) {
            throw ConversionException("no Python environment for $name at $venv; run setupEnvs.sh $name")
        }
        return this
    }

    /** Runs `python -E -s <args>` in [directory]. Fails with the end of stderr when the exit code is not 0. */
    public fun run(args: List<String>, timeout: Duration = Duration.ofMinutes(60)): PythonResult {
        check()
        val out = Files.createTempFile("modelrt-$name-", ".out")
        val err = Files.createTempFile("modelrt-$name-", ".err")
        try {
            val builder = ProcessBuilder(listOf(python.toString(), "-E", "-s") + args)
                .directory(directory.toFile())
                .redirectOutput(out.toFile())
                .redirectError(err.toFile())
            isolate(builder.environment())
            val process = try {
                builder.start()
            } catch (e: IOException) {
                throw ConversionException("could not start $python: ${e.message}")
            }
            if (!process.waitFor(timeout.toMillis(), TimeUnit.MILLISECONDS)) {
                process.destroyForcibly()
                throw ConversionException("$name timed out after $timeout: ${args.joinToString(" ")}")
            }
            val stderr = Files.readString(err)
            if (process.exitValue() != 0) {
                throw ConversionException(
                    "$name failed (exit ${process.exitValue()}): ${args.joinToString(" ")}\n" +
                        stderr.lines().takeLast(60).joinToString("\n"),
                )
            }
            return PythonResult(Files.readString(out), stderr)
        } finally {
            Files.deleteIfExists(out)
            Files.deleteIfExists(err)
        }
    }

    private fun isolate(env: MutableMap<String, String>) {
        env.keys.removeAll { it.startsWith("PYTHON") || it.startsWith("CONDA") || it == "VIRTUAL_ENV" || it == "__PYVENV_LAUNCHER__" }
        env["VIRTUAL_ENV"] = venv.toString()
        env["PATH"] = venv.resolve("bin").toString() + (env["PATH"]?.let { ":$it" } ?: "")
        env["PYTHONNOUSERSITE"] = "1"
    }

    override fun toString(): String = "PythonEnv($name, $venv)"
}
