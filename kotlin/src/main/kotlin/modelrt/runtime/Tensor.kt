package modelrt.runtime

import java.lang.foreign.Arena
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout

/** Element types, numbered as ExecuTorch's ScalarType (the codes the native runtime takes and returns). */
public enum class DType(public val code: Int, public val byteSize: Int) {
    UINT8(0, 1),
    INT8(1, 1),
    INT16(2, 2),
    INT32(3, 4),
    INT64(4, 8),
    FLOAT16(5, 2),
    FLOAT32(6, 4),
    FLOAT64(7, 8),
    BOOL(11, 1),
    BFLOAT16(15, 2);

    public companion object {
        public fun of(code: Int): DType = entries.firstOrNull { it.code == code }
            ?: throw NativeRuntimeException("unsupported dtype code $code")
    }
}

/**
 * A tensor in native memory, row-major. The runtime reads inputs in place, so building a tensor once and
 * refilling it avoids a copy per call. A tensor owns its memory and frees it on [close].
 */
public class Tensor private constructor(
    public val dtype: DType,
    shape: LongArray,
    private val arena: Arena,
    internal val segment: MemorySegment,
) : AutoCloseable {
    private val dims = shape.copyOf()
    @Volatile private var closed = false

    public val shape: LongArray get() = dims.copyOf()
    public val rank: Int get() = dims.size
    public val numel: Long = numelOf(dims)

    internal val shapeRef: LongArray get() = dims

    public fun toFloatArray(): FloatArray = read(DType.FLOAT32) { segment.toArray(ValueLayout.JAVA_FLOAT) }

    /** The last [count] elements alone, such as the last row of a language model's scores, which is one of thousands */
    public fun lastFloats(count: Int): FloatArray = read(DType.FLOAT32) {
        val bytes = count.toLong() * Float.SIZE_BYTES
        require(count >= 0 && bytes <= segment.byteSize()) { "the last $count of ${segment.byteSize() / Float.SIZE_BYTES} elements" }
        segment.asSlice(segment.byteSize() - bytes, bytes).toArray(ValueLayout.JAVA_FLOAT)
    }

    public fun toDoubleArray(): DoubleArray = read(DType.FLOAT64) { segment.toArray(ValueLayout.JAVA_DOUBLE) }
    public fun toLongArray(): LongArray = read(DType.INT64) { segment.toArray(ValueLayout.JAVA_LONG) }
    public fun toIntArray(): IntArray = read(DType.INT32) { segment.toArray(ValueLayout.JAVA_INT) }
    public fun toBooleanArray(): BooleanArray = read(DType.BOOL) {
        segment.toArray(ValueLayout.JAVA_BYTE).let { bytes -> BooleanArray(bytes.size) { bytes[it].toInt() != 0 } }
    }

    /** The raw bytes, for dtypes without a JVM array type (float16, bfloat16, uint8, ...). */
    public fun toByteArray(): ByteArray {
        checkOpen()
        return segment.toArray(ValueLayout.JAVA_BYTE)
    }

    /** Copies [data] into this float32 tensor, for reusing one input across calls. */
    public fun copyFrom(data: FloatArray) {
        write(DType.FLOAT32, data.size) { MemorySegment.copy(data, 0, segment, ValueLayout.JAVA_FLOAT, 0L, data.size) }
    }

    public fun copyFrom(data: LongArray) {
        write(DType.INT64, data.size) { MemorySegment.copy(data, 0, segment, ValueLayout.JAVA_LONG, 0L, data.size) }
    }

    public fun copyFrom(data: IntArray) {
        write(DType.INT32, data.size) { MemorySegment.copy(data, 0, segment, ValueLayout.JAVA_INT, 0L, data.size) }
    }

    override fun close() {
        if (closed) return
        closed = true
        arena.close()
    }

    override fun toString(): String = "Tensor($dtype, ${dims.contentToString()})"

    internal fun checkOpen() = check(!closed) { "tensor is closed" }

    private inline fun <T> read(expected: DType, block: () -> T): T {
        checkOpen()
        require(dtype == expected) { "tensor is $dtype, not $expected" }
        return block()
    }

    private inline fun write(expected: DType, size: Int, block: () -> Unit) {
        checkOpen()
        require(dtype == expected) { "tensor is $dtype, not $expected" }
        require(size.toLong() == numel) { "expected $numel elements for shape ${dims.contentToString()}, got $size" }
        block()
    }

    public companion object {
        /** A zeroed tensor. Its memory is shared, so it can be used from any thread. */
        public fun zeros(dtype: DType, vararg shape: Long): Tensor {
            require(shape.all { it >= 0 }) { "negative size in ${shape.contentToString()}" }
            val arena = Arena.ofShared()
            val bytes = numelOf(shape) * dtype.byteSize
            val segment = arena.allocate(maxOf(bytes, 1L), 16L).asSlice(0L, bytes)
            return Tensor(dtype, shape, arena, segment)
        }

        public fun of(data: FloatArray, vararg shape: Long): Tensor = zeros(DType.FLOAT32, *shape).apply { copyFrom(data) }
        public fun of(data: LongArray, vararg shape: Long): Tensor = zeros(DType.INT64, *shape).apply { copyFrom(data) }
        public fun of(data: IntArray, vararg shape: Long): Tensor = zeros(DType.INT32, *shape).apply { copyFrom(data) }

        /** A float32 tensor of [shape] with every element set to [value]. */
        public fun full(value: Float, vararg shape: Long): Tensor =
            of(FloatArray(Math.toIntExact(numelOf(shape))) { value }, *shape)

        /** A tensor holding a copy of [bytes], read as [dtype] with [shape]. */
        public fun fromBytes(dtype: DType, shape: LongArray, bytes: MemorySegment): Tensor {
            val tensor = zeros(dtype, *shape)
            require(bytes.byteSize() == tensor.segment.byteSize()) {
                "${bytes.byteSize()} bytes do not fit $dtype ${shape.contentToString()} (${tensor.segment.byteSize()} bytes)"
            }
            MemorySegment.copy(bytes, 0L, tensor.segment, 0L, bytes.byteSize())
            return tensor
        }

        internal fun numelOf(shape: LongArray): Long = shape.fold(1L) { acc, d -> Math.multiplyExact(acc, d) }
    }
}
