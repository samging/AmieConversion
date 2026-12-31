package modelrt.digest

import modelrt.ModelKind
import modelrt.python.list
import modelrt.python.obj
import modelrt.python.str
import modelrt.runtime.DType
import modelrt.runtime.RuntimeModel
import java.nio.file.Path

/** One dimension of a shape: a [Fixed] size, or an [Open] one the file names (a dynamic axis) */
public sealed interface Dim {
    public data class Fixed(val size: Long) : Dim { override fun toString(): String = size.toString() }
    public data class Open(val name: String) : Dim { override fun toString(): String = name }
}

/** An input or output as the file declares it: [dtype] as the format names it ("float32", "int64", "string", ...) */
public data class TensorDigest(val name: String, val dtype: String, val shape: List<Dim>?) {
    /** The runtime's type of [dtype]; null for one no runtime here takes (string, unknown) */
    public val type: DType? get() = DTYPES[dtype]

    /** Its fixed sizes, null when a dimension is open or the shape unknown */
    public val fixedShape: List<Long>? get() = shape?.map { (it as? Dim.Fixed)?.size ?: return null }

    override fun toString(): String = "$name $dtype ${shape ?: "[?]"}"

    internal companion object {
        val DTYPES: Map<String, DType> = mapOf(
            "float32" to DType.FLOAT32, "float64" to DType.FLOAT64, "float16" to DType.FLOAT16, "bfloat16" to DType.BFLOAT16,
            "int64" to DType.INT64, "int32" to DType.INT32, "int16" to DType.INT16, "int8" to DType.INT8, "uint8" to DType.UINT8,
            "bool" to DType.BOOL,
        )

        fun nameOf(type: DType?): String = DTYPES.entries.firstOrNull { it.value == type }?.key ?: "unknown"
    }
}

/**
 * What a model file is, read without running it: its format and that format's version (an ONNX IR version and opsets),
 * its inputs and outputs, its operators. The rules (modelrt.plan) decide from it which runtime it can go to and how.
 */
public data class ModelDigest(
    val kind: ModelKind,
    val path: Path,
    /** "onnx", "program", "aoti", "torchscript", "pte", "coreml" */
    val format: String,
    /** ONNX: the IR version; a .pt2: its archive version */
    val formatVersion: String?,
    /** ONNX: the operator set of each domain ("ai.onnx" to 18) */
    val opsets: Map<String, Int>,
    val producer: String?,
    val inputs: List<TensorDigest>,
    val outputs: List<TensorDigest>,
    /** Operators and how often each is used */
    val ops: Map<String, Int>,
    /** The weights are in files beside it (ONNX external data) */
    val externalData: Boolean,
    /** Integer inputs that index a table: their number of rows (token ids into an embedding of the vocabulary) */
    val indexBounds: Map<String, Long>,
    /** Operators whose output shape depends on the values */
    val dataDependent: List<String>,
    /** ONNX: the element types of its weights, and how many of each */
    val weightTypes: Map<String, Int>,
    /** The newest ONNX operator set the converter's environment knows, when it was asked */
    val converterOpset: Int?,
    /** ONNX: the files its external data is in, relative to it */
    val externalFiles: List<String> = emptyList(),
    /** ONNX: the inputs of a decoder's keys and values, which its conversions go without: it reads its whole text each time */
    val cache: List<String> = emptyList(),
    /** ONNX: operators outside ONNX's own domain that AOTI4onnx has no converter for, by their domain */
    val unhandled: Map<String, List<String>> = emptyMap(),
    /** ONNX: what its weights and configs say of the sizes its image inputs leave open */
    val images: ImageHints = ImageHints.NONE,
) {
    /** The ONNX operator set of the default domain */
    public val opset: Int? get() = opsets["ai.onnx"] ?: opsets[""]

    /** Whether it computes in float16 somewhere it can be seen: inputs, outputs or weights */
    public val halfPrecision: Boolean
        get() = (inputs + outputs).any { it.dtype == "float16" || it.dtype == "bfloat16" } || weightTypes.keys.any { it == "float16" || it == "bfloat16" }

    /** Whether it computes in 8-bit integers: its answers depend on how a runtime rounds */
    public val quantized: Boolean get() = ops.keys.any { it in QUANTIZED_OPS }

    override fun toString(): String = buildString {
        append("$format")
        formatVersion?.let { append(" v$it") }
        if (opsets.isNotEmpty()) append(" opsets ${opsets.entries.joinToString { "${it.key} ${it.value}" }}")
        append(", inputs ${inputs.joinToString()}; outputs ${outputs.joinToString()}")
    }

    public companion object {
        private val QUANTIZED_OPS = setOf("DynamicQuantizeLinear", "QuantizeLinear", "MatMulInteger", "ConvInteger", "QLinearConv", "QLinearMatMul")

        /** A digest from the JSON amieconv.digest answers */
        @Suppress("UNCHECKED_CAST")
        internal fun of(kind: ModelKind, path: Path, json: Map<String, Any?>): ModelDigest {
            fun tensors(key: String) = json.list(key).orEmpty().map { t ->
                t as Map<String, Any?>
                TensorDigest(
                    t.str("name") ?: "?",
                    t.str("dtype") ?: "unknown",
                    (t["shape"] as? List<Any?>)?.map { d -> if (d is Number) Dim.Fixed(d.toLong()) else Dim.Open(d?.toString() ?: "?") },
                )
            }
            return ModelDigest(
                kind, path,
                json.str("format") ?: kind.name.lowercase(),
                json["format_version"]?.toString(),
                json.obj("opsets").orEmpty().mapValues { (it.value as Number).toInt() },
                json.str("producer"),
                tensors("inputs"), tensors("outputs"),
                json.obj("ops").orEmpty().mapValues { (it.value as Number).toInt() },
                json["external_data"] == true,
                json.obj("index_bounds").orEmpty().mapValues { (it.value as Number).toLong() },
                json.list("data_dependent").orEmpty().map { it.toString() },
                json.obj("weight_types").orEmpty().mapValues { (it.value as Number).toInt() },
                (json.obj("converter")?.get("onnx_opset") as? Number)?.toInt(),
                json.list("external_files").orEmpty().map { it.toString() },
                json.list("cache").orEmpty().map { it.toString() },
                json.obj("unhandled").orEmpty().mapValues { (_, ops) -> (ops as List<Any?>).map { it.toString() } },
            )
        }

        /** The digest of a compiled model, read from it loaded on its runtime */
        internal fun of(kind: ModelKind, model: RuntimeModel): ModelDigest = ModelDigest(
            kind, model.source, model.runtime, null, emptyMap(), model.runtime,
            model.inputs.map { TensorDigest(it.name, TensorDigest.nameOf(it.dtype), it.shape?.map(Dim::Fixed)) },
            model.outputs.map { TensorDigest(it.name, TensorDigest.nameOf(it.dtype), it.shape?.map(Dim::Fixed)) },
            emptyMap(), false, emptyMap(), emptyList(), emptyMap(), null,
        )
    }
}
