package modelrt.runtime

import java.lang.foreign.Arena
import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.Linker
import java.lang.foreign.MemorySegment
import java.lang.foreign.SymbolLookup
import java.lang.foreign.ValueLayout.ADDRESS
import java.lang.foreign.ValueLayout.JAVA_BYTE
import java.lang.foreign.ValueLayout.JAVA_INT
import java.lang.foreign.ValueLayout.JAVA_LONG
import java.lang.invoke.MethodHandle
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption

/** One input or output of a model: its [name], and its [dtype] and [shape] when the model declares them. */
public data class TensorSpec(val name: String, val dtype: DType?, val shape: List<Long>?)

/**
 * A loaded model of any of the runtimes: an ExecuTorch program ([Model]), a CoreML model ([CoreMLModel]) or an
 * AOTInductor package ([AotiModel]). Each takes tensors and gives tensors the caller closes.
 */
public interface RuntimeModel : AutoCloseable {
    /** The file it was loaded from. */
    public val source: Path

    /** "executorch", "coreml" or "aoti". */
    public val runtime: String

    /** Its inputs, in the order [forward] takes them. */
    public val inputs: List<TensorSpec>

    /** Its outputs, in the order [forward] gives them. */
    public val outputs: List<TensorSpec>

    /** Runs the model. The inputs are read in place; the outputs are copies the caller closes. */
    public fun forward(vararg inputs: Tensor): List<Tensor>
}

/**
 * A native library bound with the JVM's foreign function API: its functions by name, and the calling thread's last
 * error through [errorFunction] (`size_t f(char* buf, size_t cap)`).
 */
internal open class NativeLibrary(val libraryPath: Path, private val errorFunction: String, private val rebuild: String) {
    private val linker = Linker.nativeLinker()
    private val lookup = SymbolLookup.libraryLookup(libraryPath, Arena.global())
    private val lastErrorHandle by lazy { bind(errorFunction, FunctionDescriptor.of(JAVA_LONG, ADDRESS, JAVA_LONG)) }

    fun bind(name: String, descriptor: FunctionDescriptor): MethodHandle {
        val symbol = lookup.find(name).orElseThrow { NativeRuntimeException("$libraryPath has no $name; $rebuild") }
        return linker.downcallHandle(symbol, descriptor)
    }

    fun has(name: String): Boolean = lookup.find(name).isPresent

    /** The calling thread's last native error. Must be read on the thread whose call failed. */
    fun lastError(): String = Arena.ofConfined().use { arena ->
        val capacity = 8192L
        val buffer = arena.allocate(JAVA_BYTE, capacity)
        lastErrorHandle.invokeWithArguments(buffer, capacity)
        buffer.getString(0L)
    }

    fun fail(): Nothing = throw NativeRuntimeException(lastError())

    companion object {
        /** A C string the library returned, read up to its NUL. */
        fun string(pointer: MemorySegment): String = pointer.reinterpret(Long.MAX_VALUE).getString(0L)

        /**
         * The native arguments of a run on [inputs]: their data, dtype codes, shapes and ranks, allocated in [arena].
         */
        fun inputArrays(arena: Arena, inputs: List<Tensor>): InputArrays {
            val n = inputs.size.toLong()
            val data = arena.allocate(ADDRESS, maxOf(n, 1L))
            val dtypes = arena.allocate(JAVA_INT, maxOf(n, 1L))
            val shapes = arena.allocate(ADDRESS, maxOf(n, 1L))
            val ranks = arena.allocate(JAVA_LONG, maxOf(n, 1L))
            inputs.forEachIndexed { i, tensor ->
                tensor.checkOpen()
                val idx = i.toLong()
                data.setAtIndex(ADDRESS, idx, tensor.segment)
                dtypes.setAtIndex(JAVA_INT, idx, tensor.dtype.code)
                val dims = tensor.shapeRef
                shapes.setAtIndex(ADDRESS, idx, if (dims.isEmpty()) MemorySegment.NULL else arena.allocateFrom(JAVA_LONG, *dims))
                ranks.setAtIndex(JAVA_LONG, idx, dims.size.toLong())
            }
            return InputArrays(n, data, dtypes, shapes, ranks)
        }

        /** A tensor copied from an output the library holds: [data] of [bytes] bytes, [rank] sizes at [shape]. */
        fun outputTensor(dtype: Int, shape: MemorySegment, rank: Long, data: MemorySegment, bytes: Long): Tensor {
            val sizes = if (rank == 0L) LongArray(0) else shape.reinterpret(rank * 8).toArray(JAVA_LONG)
            return Tensor.fromBytes(DType.of(dtype), sizes, data.reinterpret(bytes))
        }

        /**
         * The library named [baseName] (`lib<baseName>.dylib` / `.so`), found in order at the system property
         * [property], the environment variable [variable], a copy bundled in this jar (`native/<os>-<arch>/`, when
         * [bundled]), and `runtime/dist/<os>-<arch>/` under [searchRoot].
         */
        fun resolve(baseName: String, property: String, variable: String, bundled: Boolean, searchRoot: Path?): Path {
            System.getProperty(property)?.let { return Path.of(it) }
            System.getenv(variable)?.let { return Path.of(it) }
            val name = System.mapLibraryName(baseName)
            if (bundled) extracted(name)?.let { return it }
            val built = searchRoot?.resolve("runtime/dist/${platform()}/$name")
            if (built != null && Files.isRegularFile(built)) return built
            throw NativeRuntimeException(
                "no $name: " + (if (bundled) "not bundled at /native/${platform()}/$name, " else "") +
                    (built?.let { "none at $it" } ?: "no converters' root to look in") +
                    "; build it with runtime/build.sh or set -D$property=<path>",
            )
        }

        private val extractedLibraries = java.util.concurrent.ConcurrentHashMap<String, java.util.Optional<Path>>()

        /**
         * The library bundled as [name], written once per content to `<cache>/native/<sha256>/` (`MODELRT_CACHE_DIR`,
         * else `~/.cache/modelrt`) and kept: a later process loads the same file, with nothing copied and the file
         * already known to the system's loader, and a rebuilt library (another content) gets a folder of its own. One
         * path per process, so ExecuTorch and CoreML load the one copy. Null when it isn't bundled
         */
        private fun extracted(name: String): Path? = extractedLibraries.computeIfAbsent(name) {
            val resource = "/native/${platform()}/$name"
            val bytes = NativeLibrary::class.java.getResourceAsStream(resource)?.use { it.readAllBytes() } ?: return@computeIfAbsent java.util.Optional.empty()
            java.util.Optional.of(kept(name, bytes))
        }.orElse(null)

        /** The file [name] of [bytes] in the folder of its content, written when it isn't there */
        fun kept(name: String, bytes: ByteArray): Path {
            val sha = java.security.MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }.take(16)
            val root = System.getenv("MODELRT_CACHE_DIR")?.let(Path::of) ?: Path.of(System.getProperty("user.home"), ".cache", "modelrt")
            val file = root.resolve("native").resolve(sha).resolve(name)
            if (!Files.isRegularFile(file) || Files.size(file) != bytes.size.toLong()) {
                Files.createDirectories(file.parent)
                val part = Files.createTempFile(file.parent, name, ".part")
                Files.write(part, bytes)
                Files.move(part, file, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
            }
            return file
        }

        fun platform(): String {
            val os = System.getProperty("os.name").lowercase()
            val arch = System.getProperty("os.arch").lowercase()
            val osName = when {
                "mac" in os -> "macos"
                "linux" in os -> "linux"
                else -> throw NativeRuntimeException("unsupported OS: $os")
            }
            val archName = when (arch) {
                "aarch64", "arm64" -> "aarch64"
                "amd64", "x86_64" -> "x86_64"
                else -> throw NativeRuntimeException("unsupported architecture: $arch")
            }
            return "$osName-$archName"
        }
    }

    class InputArrays(val count: Long, val data: MemorySegment, val dtypes: MemorySegment, val shapes: MemorySegment, val ranks: MemorySegment)
}
