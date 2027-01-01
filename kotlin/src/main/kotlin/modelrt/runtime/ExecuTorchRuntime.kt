package modelrt.runtime

import java.lang.foreign.Arena
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.ADDRESS
import java.lang.foreign.ValueLayout.JAVA_INT
import java.lang.foreign.ValueLayout.JAVA_LONG
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.nio.file.StandardOpenOption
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
     * Loads a .pte program with the .ptd files holding its weights, which are mapped, not read: a weight the
     * runtime repacks is let go once it did. With no [given], those next to the .pte are used ([weightsOf]).
     *
     * It runs on [threads] CPU threads; null is as many as the processor has fast cores ([Model.threads] says how many).
     */
    public fun load(pte: Path, given: List<Path> = emptyList(), threads: Int? = null): Model =
        model(pte, given.ifEmpty { weightsOf(pte) }, null, threads)

    /**
     * [load] with the program's memory bounded: what XNNPACK packs of its weights for itself, a copy of nearly all of them,
     * is in the file [packed] and mapped from it, so the system drops it when it needs the memory and reads it again. It
     * answers the same numbers.
     *
     * The first load writes the file, about as big as the program's weights, and is as slow as [load]'s first run; the next
     * ones, in any process, map what is there. It is written beside itself and renamed once it is whole, one process at a
     * time, and is read-only from then on: ExecuTorch locks a file it may write to, which would keep a second process from it.
     * [packed] is this program's alone: another program, or another version of it, needs a file of another name. A file made by
     * another version of ExecuTorch or for another processor is written again.
     *
     * Throws [BoundedWeightsException] when the weights can't be kept there, and nothing is loaded then
     */
    public fun loadBounded(pte: Path, packed: Path, given: List<Path> = emptyList(), threads: Int? = null): Model {
        val ptd = given.ifEmpty { weightsOf(pte) }
        requireFiles(pte, ptd)
        if (!canBound) throw BoundedWeightsException("ExecuTorch keeps packed weights in a file on macOS and Linux only")
        val file = packed.toAbsolutePath().normalize()
        repeat(2) { round ->
            if (!Files.exists(file)) pack(pte, ptd, file, threads)
            val model = model(pte, ptd, file, threads)
            val where = try { model.packed() } catch (e: Throwable) { model.close(); throw e }
            if (where.inMemory == 0L && where.again == 0L) return model
            model.close()
            // Packed by another ExecuTorch or for another processor: once more, for this one
            if (round == 0) synchronized(packing) { Files.deleteIfExists(file) }
            else throw BoundedWeightsException("${(where.inMemory + where.again) shr 20} MB of ${pte.fileName}'s weights went to memory and not to $file${where.why}")
        }
        error("not reached")
    }

    private fun pack(pte: Path, ptd: List<Path>, file: Path, threads: Int?) {
        Files.createDirectories(file.parent)
        // One at a time: in this process by the monitor, among processes by the lock, which a process that ends gives back
        synchronized(packing) {
            FileChannel.open(file.resolveSibling("${file.fileName}.lock"), StandardOpenOption.CREATE, StandardOpenOption.WRITE).use { channel ->
                channel.lock().use {
                    if (Files.exists(file)) return
                    val part = file.resolveSibling("${file.fileName}.part")
                    Files.deleteIfExists(part)
                    // The disk is full in the middle of a write into a mapping: the system ends the process for it
                    val needs = roomFor(pte, ptd)
                    val free = freeOn(file.parent)
                    if (free < needs) throw BoundedWeightsException("${pte.fileName}'s weights need ${needs shr 20} MB free on the disk of ${file.parent}, which has ${free shr 20} MB")
                    try {
                        val where = model(pte, ptd, part, threads).use { it.packed() }
                        if (where.inMemory > 0) throw BoundedWeightsException("${pte.fileName}'s weights can't be written to $part${where.why}")
                        // A program without weights for XNNPACK makes no file: an empty one says so to the next load
                        if (!Files.exists(part)) Files.createFile(part)
                        part.toFile().setReadOnly()
                        Files.move(part, file, StandardCopyOption.ATOMIC_MOVE)
                    } finally {
                        Files.deleteIfExists(part)
                    }
                }
            }
        }
    }

    private fun requireFiles(pte: Path, ptd: List<Path>) {
        require(Files.isRegularFile(pte)) { "no .pte at $pte" }
        ptd.forEach { require(Files.isRegularFile(it)) { "no .ptd at $it" } }
    }

    private fun model(pte: Path, ptd: List<Path>, packed: Path?, threads: Int?): Model {
        require(threads == null || threads > 0) { "a model runs on 1 thread or more, not $threads" }
        requireFiles(pte, ptd)
        val handle = Arena.ofConfined().use { arena ->
            val paths = arena.allocate(ADDRESS, maxOf(ptd.size, 1).toLong())
            ptd.forEachIndexed { i, p -> paths.setAtIndex(ADDRESS, i.toLong(), arena.allocateFrom(p.toAbsolutePath().toString())) }
            val program = arena.allocateFrom(pte.toAbsolutePath().toString())
            val file = packed?.let { arena.allocateFrom(it.toString()) } ?: MemorySegment.NULL
            native.load.invokeWithArguments(program, paths, ptd.size.toLong(), file, threads ?: 0) as MemorySegment
        }
        if (handle == MemorySegment.NULL) native.fail()
        return Model(native, handle, pte, ModelMeta.beside(pte))
    }

    public companion object {
        private val loaded = ConcurrentHashMap<Path, ExecuTorchRuntime>()
        private val packing = Any()

        /** Whether [loadBounded] can keep weights in a file here: ExecuTorch does not on Windows */
        public val canBound: Boolean get() = !System.getProperty("os.name").lowercase().startsWith("windows")

        /** What the disk of a folder has free; tests say another number */
        @Volatile internal var freeOn: (Path) -> Long = { Files.getFileStore(it).usableSpace }

        /** What the disk must have free to write the packed weights of [pte] and [ptd]: they take no more than the files, and some to spare */
        internal fun roomFor(pte: Path, ptd: List<Path>): Long = (Files.size(pte) + ptd.sumOf { Files.size(it) }).let { it + it / 10 + (256L shl 20) }

        /** The weights a converter left beside [pte]: `<name>.ptd`, and a big model's next ones, `<name>.1.ptd`, `<name>.2.ptd`... */
        public fun weightsOf(pte: Path): List<Path> {
            val name = pte.fileName.toString().substringBeforeLast('.')
            return generateSequence(0) { it + 1 }.map { pte.resolveSibling(if (it == 0) "$name.ptd" else "$name.$it.ptd") }.takeWhile { Files.isRegularFile(it) }.toList()
        }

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

        internal fun platform(): String = NativeLibrary.platform()

        private fun resolveLibrary(searchRoot: Path?): Path =
            NativeLibrary.resolve("pte_runtime", "modelrt.runtime.lib", "MODELRT_RUNTIME_LIB", bundled = true, searchRoot)
    }
}

/** The weights of a program could not be kept in a file, so its memory would not be bounded */
public class BoundedWeightsException(message: String) : IllegalStateException(message)

/**
 * The bytes of a program's packed weights: [mapped] from their file, [inMemory] since the file could not be used, packed
 * [again] into memory since the file is another ExecuTorch's or processor's; [errno] is what the system said of the file
 */
public data class PackedWeights(val mapped: Long, val inMemory: Long, val again: Long, val errno: Int) {
    internal val why: String get() = if (errno == 0) "" else " (errno $errno)"
}

/**
 * A loaded ExecuTorch program. Several threads can call one model; the runtime runs one call at a time per
 * model, since a method reuses its memory between calls. [close] waits for running calls before freeing it.
 */
public class Model internal constructor(
    private val native: NativeRuntime,
    private var handle: MemorySegment?,
    override val source: Path,
    private val meta: ModelMeta? = null,
) : RuntimeModel {
    override val runtime: String get() = "executorch"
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

    /**
     * The inputs of `forward`, named as the conversion recorded them beside the .pte (`<name>.meta.json`), else
     * `input`, or `input_0`, `input_1`, … when there are several (a .pte has no names of its own).
     */
    override val inputs: List<TensorSpec> get() = specs(signature().inputs, "input", meta?.inputs)

    /** The outputs of `forward`, named the same way: `output`, or `output_0`, `output_1`, … */
    override val outputs: List<TensorSpec> get() = specs(signature().outputs, "output", meta?.outputs)

    private fun specs(values: List<ValueSpec>, kind: String, named: List<TensorSpec>?): List<TensorSpec> =
        values.mapIndexed { i, v ->
            val name = named?.takeIf { it.size == values.size }?.get(i)?.name ?: if (values.size == 1) kind else "${kind}_$i"
            TensorSpec(name, v.dtype, v.shape)
        }

    /** Runs `forward`. The caller closes the returned tensors. */
    override fun forward(vararg inputs: Tensor): List<Tensor> = run("forward", inputs.toList())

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

    /** How many tokens it keeps at most, for one [MlxRuntime] loaded; null for any other, whose program doesn't say */
    public val capacity: Int? by lazy {
        if (!native.has("pte_model_capacity")) null
        else withHandle { h -> (native.capacity.invokeWithArguments(h) as Int).also { if (it < 0) native.fail() } }.takeIf { it > 0 }
    }

    /** The CPU threads it runs on: those it was loaded with, and no more than the processor has cores */
    public val threads: Int = withHandle { h -> (native.threads.invokeWithArguments(h) as Int).also { if (it < 0) native.fail() } }

    /** Where the packed weights of a model of [ExecuTorchRuntime.loadBounded] are; all 0 for one of [ExecuTorchRuntime.load] */
    public fun packed(): PackedWeights = withHandle { h ->
        Arena.ofConfined().use { arena ->
            val (mapped, inMemory, again) = List(3) { arena.allocate(JAVA_LONG) }
            val errno = native.packed.invokeWithArguments(h, mapped, inMemory, again) as Int
            if (errno < 0) native.fail()
            PackedWeights(mapped.get(JAVA_LONG, 0L), inMemory.get(JAVA_LONG, 0L), again.get(JAVA_LONG, 0L), errno)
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
