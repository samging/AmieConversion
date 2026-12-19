package modelrt.runtime

import java.lang.foreign.Arena
import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.ADDRESS
import java.lang.foreign.ValueLayout.JAVA_INT
import java.lang.foreign.ValueLayout.JAVA_LONG
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.locks.ReentrantReadWriteLock
import java.util.zip.ZipFile
import kotlin.concurrent.read
import kotlin.concurrent.write

/** The functions of libaoti_runtime (runtime/include/aoti_runtime.h). */
internal class NativeAoti(libraryPath: Path) :
    NativeLibrary(libraryPath, "aotirt_last_error", "rebuild it with runtime/build.sh") {
    val load = bind("aotirt_model_load", FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, JAVA_LONG))
    val free = bind("aotirt_model_free", FunctionDescriptor.ofVoid(ADDRESS))
    val run = bind("aotirt_model_run", FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_LONG, ADDRESS, ADDRESS, ADDRESS, ADDRESS))
    val outputsCount = bind("aotirt_outputs_count", FunctionDescriptor.of(JAVA_LONG, ADDRESS))
    val outputsGet = bind(
        "aotirt_outputs_get",
        FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS),
    )
    val outputsFree = bind("aotirt_outputs_free", FunctionDescriptor.ofVoid(ADDRESS))
    private val versionHandle = bind("aotirt_runtime_version", FunctionDescriptor.of(ADDRESS))

    val version: String = string(versionHandle.invokeWithArguments() as MemorySegment)
}

/**
 * The AOTInductor engine: libaoti_runtime, which runs the packages AOTI4onnx `--format aoti` compiles, on libtorch.
 * Unlike libpte_runtime it is not bundled in the jar: it links the libtorch of AOTI4onnx's environment, the torch
 * that compiled the packages, and is found at `-Dmodelrt.aoti.lib`, `MODELRT_AOTI_LIB` or
 * `runtime/dist/<os>-<arch>/` under the converters' root.
 *
 * ```
 * AotiRuntime.default(root).load(Path.of("compiled.pt2")).use { model ->
 *     Tensor.full(0.5f, 1, 10).use { x -> model.forward(x).forEach { it.close() } }
 * }
 * ```
 */
public class AotiRuntime private constructor(private val native: NativeAoti) {
    /** The libtorch version the library was built against. */
    public val version: String get() = native.version
    public val libraryPath: Path get() = native.libraryPath

    /** Loads an AOTInductor package; [runners] calls may run at once. */
    public fun load(pt2: Path, runners: Int = 1): AotiModel {
        require(Files.isRegularFile(pt2)) { "no AOTInductor package at $pt2" }
        require(AotiModel.isPackage(pt2)) { "$pt2 is no AOTInductor package (an ExportedProgram .pt2 is converted to a .pte instead)" }
        require(runners >= 1) { "runners must be 1 or more, got $runners" }
        val handle = Arena.ofConfined().use { arena ->
            native.load.invokeWithArguments(arena.allocateFrom(pt2.toAbsolutePath().toString()), MemorySegment.NULL, runners.toLong()) as MemorySegment
        }
        if (handle == MemorySegment.NULL) native.fail()
        return AotiModel(native, handle, pt2, ModelMeta.inZip(pt2))
    }

    public companion object {
        private val loaded = ConcurrentHashMap<Path, AotiRuntime>()

        public fun load(library: Path): AotiRuntime {
            val path = library.toAbsolutePath().normalize()
            require(Files.isRegularFile(path)) { "no AOTI runtime library at $path; build it with runtime/build.sh" }
            return loaded.computeIfAbsent(path) { AotiRuntime(NativeAoti(it)) }
        }

        public fun default(searchRoot: Path? = null): AotiRuntime =
            load(NativeLibrary.resolve("aoti_runtime", "modelrt.aoti.lib", "MODELRT_AOTI_LIB", bundled = false, searchRoot))
    }
}

/**
 * A loaded AOTInductor package. Its inputs and outputs are those its conversion recorded in the package's
 * `model_meta.json`; a package without one declares none, and takes what it was compiled for.
 */
public class AotiModel internal constructor(
    private val native: NativeAoti,
    private var handle: MemorySegment?,
    override val source: Path,
    meta: ModelMeta?,
) : RuntimeModel {
    private val lock = ReentrantReadWriteLock()

    override val runtime: String get() = "aoti"

    override val inputs: List<TensorSpec> = meta?.inputs.orEmpty()

    override val outputs: List<TensorSpec> = meta?.outputs.orEmpty()

    override fun forward(vararg inputs: Tensor): List<Tensor> {
        if (this.inputs.isNotEmpty()) {
            require(inputs.size == this.inputs.size) { "$source takes ${this.inputs.size} inputs, got ${inputs.size}" }
            inputs.forEachIndexed { i, t ->
                val spec = this.inputs[i]
                require(spec.dtype == null || t.dtype == spec.dtype) { "${spec.name} must be ${spec.dtype}, got ${t.dtype}" }
                require(spec.shape == null || spec.shape == t.shape.toList()) {
                    "${spec.name} must be ${spec.shape}, compiled into the package, got ${t.shape.toList()}"
                }
            }
        }
        return lock.read {
            val h = handle ?: throw IllegalStateException("model is closed")
            Arena.ofConfined().use { arena ->
                val args = NativeLibrary.inputArrays(arena, inputs.toList())
                val outputs = native.run.invokeWithArguments(h, args.count, args.data, args.dtypes, args.shapes, args.ranks) as MemorySegment
                if (outputs == MemorySegment.NULL) native.fail()
                try {
                    readOutputs(arena, outputs)
                } finally {
                    native.outputsFree.invokeWithArguments(outputs)
                }
            }
        }
    }

    override fun close() {
        lock.write {
            val h = handle ?: return
            native.free.invokeWithArguments(h)
            handle = null
        }
    }

    private fun readOutputs(arena: Arena, outputs: MemorySegment): List<Tensor> {
        val count = native.outputsCount.invokeWithArguments(outputs) as Long
        val dtype = arena.allocate(JAVA_INT)
        val shape = arena.allocate(ADDRESS)
        val rank = arena.allocate(JAVA_LONG)
        val data = arena.allocate(ADDRESS)
        val bytes = arena.allocate(JAVA_LONG)
        val result = ArrayList<Tensor>(count.toInt())
        try {
            for (i in 0 until count) {
                val status = native.outputsGet.invokeWithArguments(outputs, i, dtype, shape, rank, data, bytes) as Int
                if (status != 0) native.fail()
                result += NativeLibrary.outputTensor(
                    dtype.get(JAVA_INT, 0L), shape.get(ADDRESS, 0L), rank.get(JAVA_LONG, 0L), data.get(ADDRESS, 0L), bytes.get(JAVA_LONG, 0L),
                )
            }
        } catch (e: Throwable) {
            result.forEach { it.close() }
            throw e
        }
        return result
    }

    public companion object {
        /**
         * Whether [pt2] is an AOTInductor package rather than an ExportedProgram: both are `.pt2` zip archives, and
         * only a package holds compiled AOTInductor code (`<model>/data/aotinductor/…`).
         */
        public fun isPackage(pt2: Path): Boolean = try {
            ZipFile(pt2.toFile()).use { zip -> zip.entries().asSequence().any { "/aotinductor/" in it.name } }
        } catch (e: java.io.IOException) {
            false
        }
    }
}
