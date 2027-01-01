package modelrt.runtime

import modelrt.convert.ConverterLayout
import java.lang.foreign.Arena
import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.ADDRESS
import java.lang.foreign.ValueLayout.JAVA_BYTE
import java.lang.foreign.ValueLayout.JAVA_INT
import java.lang.foreign.ValueLayout.JAVA_LONG
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.util.concurrent.ConcurrentHashMap

/**
 * What MLX runs on: the [chip] ("Apple M5") and its GPU's [architecture] ("applegpu_g17g"). MLX picks its kernels by it; what
 * differs for the one who makes or measures a program is here.
 */
public data class MlxDevice(
    val chip: String,
    val architecture: String,
    /** Its matrices are multiplied by the GPU's neural accelerators: an M5 or later, on macOS 26.2 or later. A prompt is read two to three times faster */
    val neuralAccelerators: Boolean,
    /** The GPU computes in bfloat16 itself: an M3 or later. An M1 or M2 is faster in float16, for a model whose values fit in it */
    val bfloat16: Boolean,
)

/**
 * ExecuTorch on the GPU of a Mac with Apple silicon, by its MLX backend: the native libpte_mlx_runtime, loaded once per JVM. It
 * runs the programs [modelrt.LanguageModels.exportMlx] makes and no others; [ExecuTorchRuntime] runs the rest, on the CPU.
 *
 * ExecuTorch's and MLX's own libraries are those of the llm2mlx environment (`setupEnvs.sh llm2mlx`): MLX has a package for each
 * macOS, and that is the one that runs here. They are linked beside the library, where it looks for them, so no variable of the
 * environment has to be set. Anywhere else than on such a Mac [unavailable] says why, and nothing is loaded.
 */
public class MlxRuntime private constructor(private val native: NativeRuntime) {
    private val loadMlx = native.bind("pte_model_load_mlx", FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, JAVA_INT))
    private val describe = native.bind("pte_mlx_device", FunctionDescriptor.of(JAVA_LONG, ADDRESS, JAVA_LONG))

    /** The ExecuTorch version the library was built from. */
    public val version: String get() = native.version
    public val libraryPath: Path get() = native.libraryPath

    public val device: MlxDevice by lazy {
        val said = facts()
        MlxDevice(said["chip"] ?: "unknown", said["architecture"] ?: "unknown", said["neural_accelerators"] == "1", said["bfloat16"] == "1")
    }

    /** The bytes MLX holds on the GPU for every open model: weights, keys and values */
    public val memory: Long get() = facts()["active_memory"]?.toLongOrNull() ?: 0

    private fun facts(): Map<String, String> = Arena.ofConfined().use { arena ->
        val buffer = arena.allocate(JAVA_BYTE, 4096)
        if (describe.invokeWithArguments(buffer, 4096L) as Long == 0L) native.fail()
        buffer.getString(0L).lines().associate { it.substringBefore('=') to it.substringAfter('=') }
    }

    /**
     * Loads [pte]. It keeps the keys and values of [capacity] tokens at most, the prompt and the answer, null for as many as it
     * was made for; they take memory as the text grows, not from the start. A run whose positions start at 0 is a new text
     */
    public fun load(pte: Path, capacity: Int? = null): Model {
        require(capacity == null || capacity > 0) { "a model keeps 1 token or more, not $capacity" }
        require(Files.isRegularFile(pte)) { "no .pte at $pte" }
        val handle = Arena.ofConfined().use { arena ->
            loadMlx.invokeWithArguments(arena.allocateFrom(pte.toAbsolutePath().toString()), MemorySegment.NULL, 0L, capacity ?: 0) as MemorySegment
        }
        if (handle == MemorySegment.NULL) native.fail()
        return Model(native, handle, pte)
    }

    public companion object {
        /** What the library is built against and runs with: llm2mlx/requirements.txt and runtime/mlx/CMakeLists.txt say the same */
        internal const val EXECUTORCH: String = "1.7.0"
        internal const val MLX: String = "0.32.5"

        /** The first macOS MLX runs on */
        private const val MACOS = 14

        private val loaded = ConcurrentHashMap<Path, MlxRuntime>()

        /** Why this machine can't run MLX whatever is installed, null when it can: a Mac with Apple silicon, macOS 14 or later, and a Java for it */
        public fun unsupported(): String? = unsupported(System.getProperty("os.name"), System.getProperty("os.arch"), System.getProperty("os.version"))

        internal fun unsupported(os: String, arch: String, version: String): String? = when {
            !os.startsWith("Mac") -> "MLX runs on a Mac with Apple silicon, not on $os"
            arch !in setOf("aarch64", "arm64") -> "MLX runs on a Mac with Apple silicon, and this is an Intel Mac or a Java made for one ($arch)"
            (version.substringBefore('.').toIntOrNull() ?: 0) < MACOS -> "MLX runs on macOS $MACOS or later, this is $version"
            else -> null
        }

        /** Why MLX can't run here now, null when it can: [unsupported], or its environment in [layout] is not there or of other versions */
        public fun unavailable(layout: ConverterLayout): String? = unsupported() ?: try {
            librariesOf(layout)
            null
        } catch (e: NativeRuntimeException) {
            e.message
        }

        /**
         * The library, in order: the system property `modelrt.mlx.lib`, the environment variable `MODELRT_MLX_LIB`, the copy
         * in this jar, and `runtime/dist/macos-aarch64/` of [layout]; with the libraries of [layout]'s llm2mlx linked beside it
         */
        public fun default(layout: ConverterLayout): MlxRuntime {
            unsupported()?.let { throw NativeRuntimeException(it) }
            val libraries = librariesOf(layout)
            val built = NativeLibrary.resolve("pte_mlx_runtime", "modelrt.mlx.lib", "MODELRT_MLX_LIB", bundled = true, layout.root)
            return loaded.computeIfAbsent(built.toAbsolutePath().normalize()) { MlxRuntime(NativeRuntime(beside(it, libraries))) }
        }

        /** What the library looks for in its own folder, in the environment of [layout] */
        private fun librariesOf(layout: ConverterLayout): List<Path> {
            val venv = layout.mlxEnv.venv
            val install = "; setupEnvs.sh llm2mlx in ${layout.root ?: layout.mlxConverter.parent} installs it"
            val lib = venv.resolve("lib")
            val packages = (if (Files.isDirectory(lib)) Files.list(lib).use { all -> all.toList() } else emptyList())
                .map { it.resolve("site-packages") }.firstOrNull { Files.isDirectory(it) } ?: throw NativeRuntimeException("MLX is not installed: no environment at $venv$install")
            for ((name, version) in listOf("executorch" to EXECUTORCH, "mlx_metal" to MLX)) {
                if (!Files.isDirectory(packages.resolve("$name-$version.dist-info"))) throw NativeRuntimeException("$packages has no ${name.replace('_', '-')} $version$install")
            }
            val mlx = packages.resolve("mlx/lib")
            return listOf(packages.resolve("executorch/lib/libexecutorch.dylib"), mlx.resolve("libmlx.dylib"), mlx.resolve("mlx.metallib")).onEach {
                if (!Files.isRegularFile(it)) throw NativeRuntimeException("no $it$install")
            } + listOf(mlx.resolve("libjaccl.dylib")).filter { Files.isRegularFile(it) }
        }

        /** [library] with [others] linked beside it: a copy, when it isn't in a folder of this library's own already */
        private fun beside(library: Path, others: List<Path>): Path {
            val own = NativeLibrary.kept(library.fileName.toString(), Files.readAllBytes(library))
            for (other in others) {
                val link = own.resolveSibling(other.fileName)
                if (Files.isSymbolicLink(link) && Files.readSymbolicLink(link) == other) continue
                // Another environment than the last time. In one step: another process may be loading it
                val new = own.resolveSibling(".${other.fileName}.${ProcessHandle.current().pid()}")
                Files.deleteIfExists(new)
                Files.createSymbolicLink(new, other)
                Files.move(new, link, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
            }
            return own
        }
    }
}
