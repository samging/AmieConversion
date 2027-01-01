package modelrt.convert

import modelrt.python.Json
import java.nio.file.Files
import java.nio.file.Path

/**
 * Where the converters and the runtime are. Each converter is a directory with its modules and its own venv:
 * `.venv` (setupEnvs.sh) or `venv` (pt2ToMlmodel, seqPipeline.sh); `amieconv` beside them is AmieConversion's own
 * Python, which calls them.
 *
 * Which directory and which venv is what `installerGlobal.json` of [root] says ([of]); updateGlobalPaths.py keeps it true.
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
    llmConverter: Path? = null,
    /** The venvs `installerGlobal.json` names, by converter; one that isn't there is looked for in the converter's directory */
    private val venvs: Map<String, Path> = emptyMap(),
    private val installerText: String? = null,
    mlxConverter: Path? = null,
) {
    /** AmieConversion's own Python (`amieconv`), which uses the converters as libraries */
    public val library: Path = (root ?: onnxConverter.parent).resolve(LIBRARY)

    // One environment (and so one worker) each, made on first use
    public val onnxEnv: PythonEnv by lazy { env(ONNX, onnxConverter, listOf(onnxConverter.resolve("onnx_aoti"), onnxConverter)) }
    public val pteEnv: PythonEnv by lazy { env(PTE, pteConverter, listOf(pteConverter)) }
    public val coremlEnv: PythonEnv by lazy { env(COREML, coremlConverter, listOf(coremlConverter)) }

    /** llm2pte: language models from their Hugging Face weights to ExecuTorch (optimum-executorch); its own venv */
    public val llmConverter: Path = llmConverter ?: (root ?: onnxConverter.parent).resolve(LLM)
    public val llmEnv: PythonEnv by lazy { env(LLM, this.llmConverter, listOf(this.llmConverter)) }

    /** llm2mlx: the same for the GPU of a Mac with Apple silicon, on MLX; its own venv, whose libraries [modelrt.runtime.MlxRuntime] runs on */
    public val mlxConverter: Path = mlxConverter ?: (root ?: onnxConverter.parent).resolve(MLX)
    public val mlxEnv: PythonEnv by lazy { env(MLX, this.mlxConverter, listOf(this.mlxConverter)) }

    private fun env(name: String, dir: Path, imports: List<Path>): PythonEnv {
        val venv = (listOfNotNull(venvs[name]) + listOf(".venv", "venv").map(dir::resolve)).firstOrNull { Files.isExecutable(it.resolve("bin/python")) }
            ?: dir.resolve(".venv")
        return PythonEnv(name, dir, venv, library.resolve("worker.py"), imports)
    }

    /** False once `installerGlobal.json` says something else than when this was read: [of] then gives the new layout */
    public val isCurrent: Boolean get() = root == null || installerText == textOf(root)

    /** Ends the environments' workers. */
    public fun stopWorkers() {
        listOf(onnxEnv, pteEnv, coremlEnv, llmEnv, mlxEnv).forEach { it.worker.close() }
    }

    public companion object {
        public const val ONNX: String = "AOTI4onnx"
        public const val PTE: String = "pt2Topte"
        public const val COREML: String = "pt2ToMlmodel"
        public const val LIBRARY: String = "amieconv"
        public const val LLM: String = "llm2pte"
        public const val MLX: String = "llm2mlx"

        /** Where each converter and its venv are, in [root]: paths relative to it, or absolute ones */
        public const val INSTALLER: String = "installerGlobal.json"

        /**
         * The layout of the checkout or install at [root], as its [INSTALLER] says. A converter the file doesn't name, or names
         * at a place where nothing is, is the subdirectory of its name.
         */
        public fun of(root: Path): ConverterLayout {
            val r = root.toAbsolutePath().normalize()
            val text = textOf(r)
            val entries = try {
                text?.let { Json.parse(it) as Map<*, *> } ?: emptyMap<Any, Any>()
            } catch (e: RuntimeException) {
                throw ConversionException("${r.resolve(INSTALLER)} can't be read (${e.message}); updateGlobalPaths.py --sync beside it writes it, once it is deleted")
            }
            fun named(name: String, key: String): Path? = ((entries[name] as? Map<*, *>)?.get(key) as? String)?.let { r.resolve(it).normalize() }
            fun converter(name: String): Path = named(name, "path")?.takeIf { Files.isDirectory(it) } ?: r.resolve(name)
            val venvs = listOf(ONNX, PTE, COREML, LLM, MLX).mapNotNull { name -> named(name, "virtual_env")?.let { name to it } }.toMap()
            return ConverterLayout(converter(ONNX), converter(PTE), converter(COREML), r, converter(LLM), venvs, text, converter(MLX))
        }

        private fun textOf(root: Path): String? = root.resolve(INSTALLER).takeIf { Files.isRegularFile(it) }?.let { Files.readString(it) }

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

        /** Whether [dir] holds amieconv, and the converters a model needs are there or where its [INSTALLER] says */
        public fun isRoot(dir: Path): Boolean = Files.isDirectory(dir.resolve(LIBRARY)) &&
            of(dir).let { Files.isDirectory(it.onnxConverter) && Files.isDirectory(it.pteConverter) }
    }
}
