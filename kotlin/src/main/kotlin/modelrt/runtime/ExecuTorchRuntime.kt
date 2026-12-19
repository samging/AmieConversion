package modelrt.runtime

import java.lang.foreign.Arena
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.ADDRESS
import java.lang.foreign.ValueLayout.JAVA_INT
import java.lang.foreign.ValueLayout.JAVA_LONG
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.read
import kotlin.concurrent.write

/** One input or output of a method. Non-tensor values (ints, floats, bools) have no dtype or shape. */
public data class ValueSpec(val isTensor: Boolean, val dtype: DType?, val shape: List<Long>?)

public data class MethodSignature(val name: String, val inputs: List<ValueSpec>, val outputs: List<ValueSpec>)

/**
 * The ExecuTorch engine: the native libpte_runtime library, loaded once per JVM.
 *
 * ```
 * val runtime = ExecuTorchRuntime.default()
 * runtime.load(Path.of("model.pte"), listOf(Path.of("model.ptd"))).use { model ->
 *     Tensor.full(0.5f, 1, 3, 224, 224).use { input -> model.forward(input).forEach { it.close() } }
 * }
 * ```
 */
public class ExecuTorchRuntime private constructor(private val native: NativeRuntime) {
    /** The ExecuTorch version the native library was built from. */
    public val version: String get() = native.version
    public val libraryPath: Path get() = native.libraryPath

    /**
     * Loads a .pte program with the .ptd files holding its weights. With no [ptd] given, a `<name>.ptd` next
     * to the .pte is used if there is one, which is where pt2Topte writes it.
     */
    public fun load(pte: Path, ptd: List<Path> = emptyList()): Model {
        require(Files.isRegularFile(pte)) { "no .pte at $pte" }
        ptd.forEach { require(Files.isRegularFile(it)) { "no .ptd at $it" } }
        val handle = Arena.ofConfined().use { arena ->
            val paths = arena.allocate(ADDRESS, maxOf(ptd.size, 1).toLong())
            ptd.forEachIndexed { i, p -> paths.setAtIndex(ADDRESS, i.toLong(), arena.allocateFrom(p.toAbsolutePath().toString())) }
            native.load.invokeWithArguments(
                arena.allocateFrom(pte.toAbsolutePath().toString()),
                paths,
                ptd.size.toLong(),
            ) as MemorySegment
        }
        if (handle == MemorySegment.NULL) native.fail()
        return Model(native, handle, pte)
    }

    public companion object {
        private val loaded = ConcurrentHashMap<Path, ExecuTorchRuntime>()

        /** The runtime library at [library]. */
        public fun load(library: Path): ExecuTorchRuntime {
            val path = library.toAbsolutePath().normalize()
            require(Files.isRegularFile(path)) { "no runtime library at $path; build it with runtime/build.sh" }
            return loaded.computeIfAbsent(path) { ExecuTorchRuntime(NativeRuntime(it)) }
        }

        /**
         * Finds the runtime library, in order: the system property `modelrt.runtime.lib`, the environment variable
         * `MODELRT_RUNTIME_LIB`, the copy bundled in this jar (`native/<os>-<arch>/`), and
         * `runtime/dist/<os>-<arch>/` under [searchRoot].
         */
        public fun default(searchRoot: Path? = null): ExecuTorchRuntime = load(resolveLibrary(searchRoot))

        internal fun platform(): String {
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

        private fun resolveLibrary(searchRoot: Path?): Path {
            System.getProperty("modelrt.runtime.lib")?.let { return Path.of(it) }
            System.getenv("MODELRT_RUNTIME_LIB")?.let { return Path.of(it) }

            val name = System.mapLibraryName("pte_runtime")
            val resource = "/native/${platform()}/$name"
            ExecuTorchRuntime::class.java.getResourceAsStream(resource)?.use { stream ->
                val dir = Files.createTempDirectory("pte_runtime")
                val file = dir.resolve(name)
                Files.copy(stream, file, StandardCopyOption.REPLACE_EXISTING)
                file.toFile().deleteOnExit()
                dir.toFile().deleteOnExit()
                return file
            }

            val built = searchRoot?.resolve("runtime/dist/${platform()}/$name")
            if (built != null && Files.isRegularFile(built)) return built
            throw NativeRuntimeException(
                "no runtime library: not bundled at $resource" +
                    (built?.let { ", none at $it" } ?: "") +
                    "; build it with runtime/build.sh or set -Dmodelrt.runtime.lib=<path>",
            )
        }
    }
}

/**
 * A loaded ExecuTorch program. Several threads can call one model; the runtime runs one call at a time per
 * model, since a method reuses its memory between calls. [close] waits for running calls before freeing it.
 */
public class Model internal constructor(
    private val native: NativeRuntime,
    private var handle: MemorySegment?,
    public val source: Path,
) : AutoCloseable {
    private val lock = ReentrantReadWriteLock()
    private val signatures = ConcurrentHashMap<String, MethodSignature>()

    /** The program's method names, such as `forward`. */
    public val methods: List<String> = withHandle { h ->
        val count = native.numMethods.invokeWithArguments(h) as Int
        if (count < 0) native.fail()
        (0 until count).map { i ->
            val name = native.methodName.invokeWithArguments(h, i.toLong()) as MemorySegment
            if (name == MemorySegment.NULL) native.fail()
            name.reinterpret(Long.MAX_VALUE).getString(0L)
        }
    }

    public fun signature(method: String = "forward"): MethodSignature = signatures.getOrPut(method) {
        require(method in methods) { "no method $method in $source (methods: $methods)" }
        withHandle { h ->
            Arena.ofConfined().use { arena ->
                val name = arena.allocateFrom(method)
                MethodSignature(
                    method,
                    describe(arena, h, name, native.numInputs, native.input),
                    describe(arena, h, name, native.numOutputs, native.output),
                )
            }
        }
    }

    /** Runs `forward`. The caller closes the returned tensors. */
    public fun forward(vararg inputs: Tensor): List<Tensor> = run("forward", inputs.toList())

    /**
     * Runs [method] on [inputs], which are read in place. The outputs are copies the caller owns and closes.
     */
    public fun run(method: String, inputs: List<Tensor>): List<Tensor> {
        checkInputs(signature(method), inputs)
        return withHandle { h ->
            Arena.ofConfined().use { arena ->
                val n = inputs.size.toLong()
                val data = arena.allocate(ADDRESS, maxOf(n, 1L))
                val dtypes = arena.allocate(JAVA_INT, maxOf(n, 1L))
                val shapes = arena.allocate(ADDRESS, maxOf(n, 1L))
                val ranks = arena.allocate(JAVA_LONG, maxOf(n, 1L))
                inputs.forEachIndexed { i, tensor ->
                    val idx = i.toLong()
                    data.setAtIndex(ADDRESS, idx, tensor.segment)
                    dtypes.setAtIndex(JAVA_INT, idx, tensor.dtype.code)
                    val dims = tensor.shapeRef
                    shapes.setAtIndex(ADDRESS, idx, if (dims.isEmpty()) MemorySegment.NULL else arena.allocateFrom(JAVA_LONG, *dims))
                    ranks.setAtIndex(JAVA_LONG, idx, dims.size.toLong())
                }
                val outputs = native.run.invokeWithArguments(
                    h, arena.allocateFrom(method), n, data, dtypes, shapes, ranks,
                ) as MemorySegment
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
                val dims = rank.get(JAVA_LONG, 0L)
                val sizes = if (dims == 0L) LongArray(0)
                else shape.get(ADDRESS, 0L).reinterpret(dims * 8).toArray(JAVA_LONG)
                val size = bytes.get(JAVA_LONG, 0L)
                result += Tensor.fromBytes(DType.of(dtype.get(JAVA_INT, 0L)), sizes, data.get(ADDRESS, 0L).reinterpret(size))
            }
        } catch (e: Throwable) {
            result.forEach { it.close() }
            throw e
        }
        return result
    }

    private fun describe(
        arena: Arena,
        h: MemorySegment,
        method: MemorySegment,
        count: java.lang.invoke.MethodHandle,
        value: java.lang.invoke.MethodHandle,
    ): List<ValueSpec> {
        val n = count.invokeWithArguments(h, method) as Int
        if (n < 0) native.fail()
        val isTensor = arena.allocate(JAVA_INT)
        val dtype = arena.allocate(JAVA_INT)
        val capacity = 16L
        val shape = arena.allocate(JAVA_LONG, capacity)
        val rank = arena.allocate(JAVA_LONG)
        return (0 until n).map { i ->
            val status = value.invokeWithArguments(h, method, i.toLong(), isTensor, dtype, shape, capacity, rank) as Int
            if (status != 0) native.fail()
            if (isTensor.get(JAVA_INT, 0L) == 0) {
                ValueSpec(false, null, null)
            } else {
                val dims = rank.get(JAVA_LONG, 0L)
                require(dims <= capacity) { "rank $dims is above $capacity" }
                ValueSpec(true, DType.of(dtype.get(JAVA_INT, 0L)), (0 until dims).map { shape.getAtIndex(JAVA_LONG, it) })
            }
        }
    }

    private fun checkInputs(signature: MethodSignature, inputs: List<Tensor>) {
        require(inputs.size == signature.inputs.size) {
            "${signature.name} takes ${signature.inputs.size} inputs, got ${inputs.size}"
        }
        inputs.forEachIndexed { i, tensor ->
            tensor.checkOpen()
            val spec = signature.inputs[i]
            require(spec.isTensor) { "${signature.name} input $i is not a tensor" }
            require(tensor.dtype == spec.dtype) { "${signature.name} input $i must be ${spec.dtype}, got ${tensor.dtype}" }
            require(tensor.rank == spec.shape!!.size) {
                "${signature.name} input $i must have rank ${spec.shape.size} (shape ${spec.shape}), got ${tensor.shapeRef.contentToString()}"
            }
        }
    }

    private inline fun <T> withHandle(block: (MemorySegment) -> T): T = lock.read {
        block(handle ?: throw IllegalStateException("model is closed"))
    }
}
