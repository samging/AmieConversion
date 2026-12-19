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
import kotlin.concurrent.read
import kotlin.concurrent.write

/** Where CoreML may run a model. */
public enum class ComputeUnits(internal val code: Int) {
    ALL(0),
    CPU_ONLY(1),
    CPU_AND_GPU(2),
    CPU_AND_NEURAL_ENGINE(3),
}

/** The CoreML functions of libpte_runtime (runtime/include/coreml_runtime.h); built on Apple platforms only. */
internal class NativeCoreML(libraryPath: Path) :
    NativeLibrary(libraryPath, "coreml_last_error", "it was built without CoreML (macOS only); rebuild it with runtime/build.sh") {
    val load = bind("coreml_model_load", FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_INT))
    val free = bind("coreml_model_free", FunctionDescriptor.ofVoid(ADDRESS))
    val numInputs = bind("coreml_model_num_inputs", FunctionDescriptor.of(JAVA_INT, ADDRESS))
    val numOutputs = bind("coreml_model_num_outputs", FunctionDescriptor.of(JAVA_INT, ADDRESS))
    private val featureDescriptor = FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS)
    val input = bind("coreml_model_input", featureDescriptor)
    val output = bind("coreml_model_output", featureDescriptor)
    val run = bind(
        "coreml_model_run",
        FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_LONG, ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS),
    )
    val outputsCount = bind("coreml_outputs_count", FunctionDescriptor.of(JAVA_LONG, ADDRESS))
    val outputsGet = bind(
        "coreml_outputs_get",
        FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS),
    )
    val outputsFree = bind("coreml_outputs_free", FunctionDescriptor.ofVoid(ADDRESS))
}

/**
 * The CoreML engine of libpte_runtime, on macOS: runs the `.mlpackage` pt2ToMlmodel writes (or an `.mlmodel`, or a
 * compiled `.mlmodelc`).
 *
 * ```
 * CoreMLRuntime.default().load(Path.of("model.mlpackage")).use { model ->
 *     Tensor.full(0.5f, 1, 10).use { x -> model.forward(x).forEach { it.close() } }
 * }
 * ```
 */
public class CoreMLRuntime private constructor(private val native: NativeCoreML) {
    public val libraryPath: Path get() = native.libraryPath

    /** Loads [path]. An `.mlpackage` or `.mlmodel` is compiled first, into a temporary folder [CoreMLModel.close] deletes. */
    public fun load(path: Path, units: ComputeUnits = ComputeUnits.ALL): CoreMLModel {
        require(Files.exists(path)) { "no CoreML model at $path" }
        val handle = Arena.ofConfined().use { arena ->
            native.load.invokeWithArguments(arena.allocateFrom(path.toAbsolutePath().toString()), units.code) as MemorySegment
        }
        if (handle == MemorySegment.NULL) native.fail()
        return CoreMLModel(native, handle, path)
    }

    public companion object {
        private val loaded = ConcurrentHashMap<Path, CoreMLRuntime>()

        /** Whether CoreML runs here: macOS only. */
        public val supported: Boolean get() = "mac" in System.getProperty("os.name").lowercase()

        /** The CoreML engine of the runtime library at [library]. */
        public fun load(library: Path): CoreMLRuntime {
            if (!supported) throw NativeRuntimeException("CoreML runs on macOS only")
            val path = library.toAbsolutePath().normalize()
            require(Files.isRegularFile(path)) { "no runtime library at $path; build it with runtime/build.sh" }
            return loaded.computeIfAbsent(path) { CoreMLRuntime(NativeCoreML(it)) }
        }

        /** In the runtime library [ExecuTorchRuntime.default] finds: the same one, which carries both engines. */
        public fun default(searchRoot: Path? = null): CoreMLRuntime =
            load(NativeLibrary.resolve("pte_runtime", "modelrt.runtime.lib", "MODELRT_RUNTIME_LIB", bundled = true, searchRoot))
    }
}

/**
 * A loaded CoreML model. Its inputs and outputs are its features, in sorted name order; [forward] takes the inputs in
 * that order and [run] by name. Calls on one model run one at a time; [close] waits for them.
 */
public class CoreMLModel internal constructor(
    private val native: NativeCoreML,
    private var handle: MemorySegment?,
    override val source: Path,
) : RuntimeModel {
    private val lock = ReentrantReadWriteLock()

    override val runtime: String get() = "coreml"

    override val inputs: List<TensorSpec> = withHandle { h -> describe(h, native.numInputs, native.input) }

    override val outputs: List<TensorSpec> = withHandle { h -> describe(h, native.numOutputs, native.output) }

    override fun forward(vararg inputs: Tensor): List<Tensor> {
        require(inputs.size == this.inputs.size) { "$source takes ${this.inputs.size} inputs (${this.inputs.joinToString { it.name }}), got ${inputs.size}" }
        return run(this.inputs.map { it.name }.zip(inputs).toMap())
    }

    /** Runs the model on its inputs by name. The outputs are copies the caller closes, in [outputs]' order. */
    public fun run(inputs: Map<String, Tensor>): List<Tensor> {
        val unknown = inputs.keys - this.inputs.map { it.name }.toSet()
        require(unknown.isEmpty()) { "$source has no input ${unknown.joinToString()}; it takes ${this.inputs.joinToString { it.name }}" }
        require(inputs.size == this.inputs.size) { "$source takes ${this.inputs.joinToString { it.name }}, got ${inputs.keys}" }
        val ordered = inputs.entries.toList()
        ordered.forEach { (name, tensor) ->
            val spec = this.inputs.first { it.name == name }
            require(spec.dtype == null || tensor.dtype == spec.dtype) { "$name must be ${spec.dtype}, got ${tensor.dtype}" }
        }
        return withHandle { h ->
            Arena.ofConfined().use { arena ->
                val names = arena.allocate(ADDRESS, maxOf(ordered.size, 1).toLong())
                ordered.forEachIndexed { i, (name, _) -> names.setAtIndex(ADDRESS, i.toLong(), arena.allocateFrom(name)) }
                val args = NativeLibrary.inputArrays(arena, ordered.map { it.value })
                val outputs = native.run.invokeWithArguments(h, args.count, names, args.data, args.dtypes, args.shapes, args.ranks) as MemorySegment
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
        val name = arena.allocate(ADDRESS)
        val dtype = arena.allocate(JAVA_INT)
        val shape = arena.allocate(ADDRESS)
        val rank = arena.allocate(JAVA_LONG)
        val data = arena.allocate(ADDRESS)
        val bytes = arena.allocate(JAVA_LONG)
        val result = ArrayList<Tensor>(count.toInt())
        try {
            for (i in 0 until count) {
                val status = native.outputsGet.invokeWithArguments(outputs, i, name, dtype, shape, rank, data, bytes) as Int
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

    private fun describe(h: MemorySegment, count: java.lang.invoke.MethodHandle, feature: java.lang.invoke.MethodHandle): List<TensorSpec> =
        Arena.ofConfined().use { arena ->
            val n = count.invokeWithArguments(h) as Int
            if (n < 0) native.fail()
            val name = arena.allocate(ADDRESS)
            val dtype = arena.allocate(JAVA_INT)
            val capacity = 16L
            val shape = arena.allocate(JAVA_LONG, capacity)
            val rank = arena.allocate(JAVA_LONG)
            (0 until n).map { i ->
                val status = feature.invokeWithArguments(h, i.toLong(), name, dtype, shape, capacity, rank) as Int
                if (status != 0) native.fail()
                val dims = rank.get(JAVA_LONG, 0L)
                require(dims <= capacity) { "rank $dims is above $capacity" }
                val code = dtype.get(JAVA_INT, 0L)
                TensorSpec(
                    NativeLibrary.string(name.get(ADDRESS, 0L)),
                    if (code < 0) null else DType.of(code),
                    if (dims == 0L) null else (0 until dims).map { shape.getAtIndex(JAVA_LONG, it) },
                )
            }
        }

    private inline fun <T> withHandle(block: (MemorySegment) -> T): T = lock.read {
        block(handle ?: throw IllegalStateException("model is closed"))
    }
}
