package modelrt.verify

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import modelrt.convert.ConversionException
import modelrt.digest.ModelDigest
import modelrt.python.PythonWorker
import modelrt.python.str
import modelrt.runtime.DType
import modelrt.runtime.RuntimeModel
import modelrt.runtime.Tensor
import modelrt.runtime.TensorSpec
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.IntBuffer
import java.nio.LongBuffer
import java.nio.ShortBuffer
import java.nio.file.Files
import java.nio.file.Path

/**
 * An ONNX model on ONNX Runtime, as the reference its conversions are checked against. Takes its inputs in the
 * graph's order; a float32 tensor for a float16 input is converted to it, and float16 outputs come back as float32.
 * Not [optimized], it runs the graph's operators as they are written, none fused: the same sums in another order.
 * The inputs named in [cache], a decoder's keys and values, are given empty, and what it gives of them (`present.*`) is
 * left out, and of one text it gives the logits of the last token alone: as its conversions do, which are compared with it.
 */
public class OnnxReference(override val source: Path, optimized: Boolean = true, private val cache: Collection<String> = emptyList()) : RuntimeModel {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession = OrtSession.SessionOptions().use { options ->
        if (!optimized) options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.NO_OPT)
        env.createSession(source.toAbsolutePath().toString(), options)
    }

    override val runtime: String get() = "onnxruntime"

    private val inputInfo = session.inputInfo.values.filter { it.name !in cache }

    private val last = cache.isNotEmpty() && inputInfo.any { it.name == "attention_mask" || it.name == "position_ids" }

    private val answers = session.outputInfo.values.filter { cache.isEmpty() || !it.name.startsWith("present") }

    override val inputs: List<TensorSpec> = inputInfo.map { spec(it.name, it.info as? TensorInfo) }

    override val outputs: List<TensorSpec> = answers.map { spec(it.name, it.info as? TensorInfo) }

    override fun forward(vararg inputs: Tensor): List<Tensor> {
        require(inputs.size == inputInfo.size) { "$source takes ${inputInfo.size} inputs, got ${inputs.size}" }
        val feeds = LinkedHashMap<String, OnnxTensor>()
        try {
            inputInfo.forEachIndexed { i, node -> feeds[node.name] = onnxTensor(inputs[i], (node.info as? TensorInfo)?.type) }
            session.inputInfo.values.filter { it.name in cache }.forEach { feeds[it.name] = empty(it.info as TensorInfo, inputs.firstOrNull()?.shape?.firstOrNull() ?: 1) }
            session.run(feeds, answers.map { it.name }.toSet()).use { result ->
                return (0 until result.size()).map { i ->
                    val out = result.get(i) as? OnnxTensor ?: throw ConversionException("output $i of $source is no tensor")
                    val info = out.info as TensorInfo
                    val shape = info.shape
                    // Its conversion gives these alone (amieconv.export._last_logits)
                    if (last && answers[i].name == "logits" && shape.size == 3 && shape[0] == 1L && info.type == OnnxJavaType.FLOAT) {
                        val row = FloatArray(shape[2].toInt())
                        out.floatBuffer.let { b -> b.position(b.limit() - row.size); b.get(row) }
                        return@map Tensor.of(row, 1, 1, shape[2])
                    }
                    when (info.type) {
                        OnnxJavaType.FLOAT, OnnxJavaType.FLOAT16, OnnxJavaType.BFLOAT16 ->
                            out.floatBuffer.let { b -> Tensor.of(FloatArray(b.remaining()).also { b.get(it) }, *shape) }
                        OnnxJavaType.DOUBLE -> out.doubleBuffer.let { b -> Tensor.of(FloatArray(b.remaining()) { b.get(it).toFloat() }, *shape) }
                        OnnxJavaType.INT64 -> out.longBuffer.let { b -> Tensor.of(LongArray(b.remaining()).also { b.get(it) }, *shape) }
                        OnnxJavaType.INT32 -> out.intBuffer.let { b -> Tensor.of(IntArray(b.remaining()).also { b.get(it) }, *shape) }
                        else -> throw ConversionException("output $i of $source is ${info.type}, which isn't compared")
                    }
                }
            }
        } finally {
            feeds.values.forEach { it.close() }
        }
    }

    /** Keys or values of no token yet: [batch] first, every other size left open 0 */
    private fun empty(info: TensorInfo, batch: Long): OnnxTensor {
        val shape = LongArray(info.shape.size) { i -> info.shape[i].takeIf { it >= 0 } ?: if (i == 0) batch else 0 }
        return OnnxTensor.createTensor(env, ByteBuffer.allocateDirect(0).order(ByteOrder.nativeOrder()), shape, info.type)
    }

    private fun onnxTensor(t: Tensor, type: OnnxJavaType?): OnnxTensor {
        val shape = t.shape
        return when (type) {
            OnnxJavaType.FLOAT16 -> {
                val f = floats(t)
                OnnxTensor.createTensor(env, ShortBuffer.wrap(ShortArray(f.size) { java.lang.Float.floatToFloat16(f[it]) }), shape, OnnxJavaType.FLOAT16)
            }
            OnnxJavaType.FLOAT -> OnnxTensor.createTensor(env, FloatBuffer.wrap(floats(t)), shape)
            OnnxJavaType.INT64 -> OnnxTensor.createTensor(env, LongBuffer.wrap(longs(t)), shape)
            OnnxJavaType.INT32 -> OnnxTensor.createTensor(env, IntBuffer.wrap(longs(t).let { l -> IntArray(l.size) { l[it].toInt() } }), shape)
            OnnxJavaType.BOOL -> OnnxTensor.createTensor(env, ByteBuffer.wrap(longs(t).let { l -> ByteArray(l.size) { if (l[it] != 0L) 1 else 0 } }), shape, OnnxJavaType.BOOL)
            else -> throw ConversionException("an input of $type isn't fed to ONNX Runtime here")
        }
    }

    override fun close(): Unit = session.close()

    private companion object {
        fun spec(name: String, info: TensorInfo?): TensorSpec = TensorSpec(
            name,
            when (info?.type) {
                OnnxJavaType.FLOAT -> DType.FLOAT32; OnnxJavaType.FLOAT16 -> DType.FLOAT16; OnnxJavaType.DOUBLE -> DType.FLOAT64
                OnnxJavaType.INT64 -> DType.INT64; OnnxJavaType.INT32 -> DType.INT32; OnnxJavaType.BOOL -> DType.BOOL
                else -> null
            },
            info?.shape?.takeIf { s -> s.all { it > 0 } }?.toList(),
        )
    }
}

/**
 * An ExportedProgram or a TorchScript model run in PyTorch, in its converter's environment ([worker]), as the
 * reference its conversions are checked against. Tensors go to and from Python as raw files.
 */
public class TorchReference internal constructor(
    override val source: Path,
    private val kind: String,
    private val worker: PythonWorker,
    digest: ModelDigest,
) : RuntimeModel {
    override val runtime: String get() = "pytorch"

    override val inputs: List<TensorSpec> = digest.inputs.map { TensorSpec(it.name, it.type, it.fixedShape) }

    override val outputs: List<TensorSpec> = digest.outputs.map { TensorSpec(it.name, it.type, it.fixedShape) }

    override fun forward(vararg inputs: Tensor): List<Tensor> {
        val dir = Files.createTempDirectory("modelrt-reference-")
        try {
            val specs = inputs.mapIndexed { i, t -> Exchange.write(t, dir.resolve("input_$i.bin")) }
            @Suppress("UNCHECKED_CAST")
            val answer = worker.call("amieconv.reference", "run", mapOf("path" to source, "kind" to kind, "inputs" to specs, "out_dir" to dir.resolve("out"))) as List<Map<String, Any?>>
            return answer.map { Exchange.read(it) }
        } finally {
            dir.toFile().deleteRecursively()
        }
    }

    override fun close() {
        runCatching { worker.call("amieconv.reference", "forget") }
    }
}

/** Tensors as raw little-endian files, described as amieconv.tensors reads and writes them */
internal object Exchange {
    fun write(t: Tensor, file: Path): Map<String, Any?> {
        val (dtype, bytes) = when (t.dtype) {
            DType.FLOAT32 -> "float32" to ByteBuffer.allocate(t.numel.toInt() * 4).order(ByteOrder.LITTLE_ENDIAN).also { b -> t.toFloatArray().forEach { b.putFloat(it) } }
            DType.INT64 -> "int64" to ByteBuffer.allocate(t.numel.toInt() * 8).order(ByteOrder.LITTLE_ENDIAN).also { b -> t.toLongArray().forEach { b.putLong(it) } }
            DType.INT32 -> "int32" to ByteBuffer.allocate(t.numel.toInt() * 4).order(ByteOrder.LITTLE_ENDIAN).also { b -> t.toIntArray().forEach { b.putInt(it) } }
            else -> throw ConversionException("a tensor of ${t.dtype} isn't passed to Python here")
        }
        Files.write(file, bytes.array())
        return mapOf("path" to file, "dtype" to dtype, "shape" to t.shape.toList())
    }

    @Suppress("UNCHECKED_CAST")
    fun read(spec: Map<String, Any?>): Tensor {
        val shape = (spec["shape"] as List<Number>).map { it.toLong() }.toLongArray()
        val b = ByteBuffer.wrap(Files.readAllBytes(Path.of(spec.str("path")!!))).order(ByteOrder.LITTLE_ENDIAN)
        return when (spec.str("dtype")) {
            "float32" -> Tensor.of(FloatArray(b.remaining() / 4) { b.getFloat() }, *shape)
            "float64" -> Tensor.of(FloatArray(b.remaining() / 8) { b.getDouble().toFloat() }, *shape)
            "float16" -> Tensor.of(FloatArray(b.remaining() / 2) { java.lang.Float.float16ToFloat(b.getShort()) }, *shape)
            "int64" -> Tensor.of(LongArray(b.remaining() / 8) { b.getLong() }, *shape)
            "int32" -> Tensor.of(IntArray(b.remaining() / 4) { b.getInt() }, *shape)
            "bool", "uint8", "int8" -> Tensor.of(IntArray(b.remaining()) { b.get().toInt() }, *shape)
            else -> throw ConversionException("Python gave a tensor of ${spec["dtype"]}, which isn't read here")
        }
    }
}

internal fun floats(t: Tensor): FloatArray = when (t.dtype) {
    DType.FLOAT32 -> t.toFloatArray()
    DType.FLOAT64 -> t.toDoubleArray().let { d -> FloatArray(d.size) { d[it].toFloat() } }
    DType.INT64 -> t.toLongArray().let { d -> FloatArray(d.size) { d[it].toFloat() } }
    DType.INT32 -> t.toIntArray().let { d -> FloatArray(d.size) { d[it].toFloat() } }
    else -> throw ConversionException("a tensor of ${t.dtype} isn't read as numbers here")
}

internal fun longs(t: Tensor): LongArray = when (t.dtype) {
    DType.INT64 -> t.toLongArray()
    DType.INT32 -> t.toIntArray().let { d -> LongArray(d.size) { d[it].toLong() } }
    DType.BOOL -> t.toBooleanArray().let { d -> LongArray(d.size) { if (d[it]) 1 else 0 } }
    DType.FLOAT32 -> t.toFloatArray().let { d -> LongArray(d.size) { d[it].toLong() } }
    else -> throw ConversionException("a tensor of ${t.dtype} isn't read as integers here")
}
