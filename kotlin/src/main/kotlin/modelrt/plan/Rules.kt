package modelrt.plan

import modelrt.ModelKind
import modelrt.convert.ExportDType
import modelrt.digest.Dim
import modelrt.digest.ModelDigest
import modelrt.digest.TensorDigest
import modelrt.runtime.DType
import modelrt.runtime.Tensor
import kotlin.math.sin

/** Where a model can be converted to and run */
public enum class Target(public val label: String, public val runtime: String?) {
    /** An ExportedProgram: the step the others are made from; no runtime runs it */
    PROGRAM("an ExportedProgram (.pt2)", null),
    PTE("ExecuTorch (.pte + .ptd)", "executorch"),
    COREML("CoreML (.mlpackage)", "coreml"),
    AOTI("an AOTInductor package (.pt2)", "aoti");

    override fun toString(): String = label
}

/**
 * The sizes open dimensions are given when a model is converted to static shapes. An input named in [inputs] takes
 * that shape whole; else a dimension named in [dims] takes its size; else the rules choose: [batch] for the first
 * dimension, [sequence] for the dimensions of token inputs (and every input sharing their names), for an image (a float
 * input of rank 4) the channels its weights take and the size its configs say ([modelrt.digest.ImageHints]), 1 for the rest.
 */
public data class Shapes(
    val batch: Long = 1,
    val sequence: Long = 128,
    val dims: Map<String, Long> = emptyMap(),
    val inputs: Map<String, List<Long>> = emptyMap(),
    /** The shape of the first input, as `--input-shape` was: kept for single-input models */
    val first: List<Long>? = null,
) {
    init {
        require(batch > 0 && sequence > 0) { "batch and sequence must be above 0" }
        (dims.values + inputs.values.flatten() + first.orEmpty()).forEach { require(it > 0) { "sizes must be above 0, got $it" } }
    }

    /** A key part for the cache: what these shapes decide */
    internal fun key(): String = "b=$batch;s=$sequence;d=${dims.toSortedMap()};i=${inputs.toSortedMap()};f=$first"

    public companion object {
        /** The shape of the one input of a model, or the rules' choice when null */
        public fun of(inputShape: LongArray?): Shapes = Shapes(first = inputShape?.toList())
    }
}

/** How an example input of a conversion and a check is filled */
public enum class Fill { PATTERN, IDS, ONES, ZEROS, RANGE }

/** One input as a conversion takes it: its static [shape], the [dtype] it is exported with and how it is filled */
public data class InputPlan(val name: String, val dtype: String, val shape: List<Long>, val fill: Fill, val high: Long?) {
    internal fun toJson(): Map<String, Any?> = mapOf("name" to name, "dtype" to dtype, "shape" to shape, "fill" to fill, "high" to high)

    /** This input's example as a runtime tensor, made as the converter makes it; [type] overrides the dtype */
    public fun sample(type: DType? = null): Tensor {
        val count = shape.fold(1L) { a, b -> a * b }.toInt()
        val dims = shape.toLongArray()
        val t = type ?: TensorDigest.DTYPES[dtype] ?: DType.FLOAT32
        return when (t) {
            DType.FLOAT32 -> Tensor.of(FloatArray(count) { i ->
                when (fill) { Fill.ONES -> 1f; Fill.ZEROS -> 0f; else -> (sin(i * 0.37) * 0.5).toFloat() }
            }, *dims)
            DType.INT64 -> Tensor.of(LongArray(count) { i -> ints(i, count) }, *dims)
            DType.INT32 -> Tensor.of(IntArray(count) { i -> ints(i, count).toInt() }, *dims)
            else -> throw IllegalArgumentException("$name: no example of $t is made")
        }
    }

    private fun ints(i: Int, count: Int): Long = when (fill) {
        Fill.ONES -> 1
        Fill.ZEROS -> 0
        Fill.RANGE -> (i % (shape.lastOrNull() ?: count.toLong()).toInt()).toLong()
        Fill.IDS -> (i.toLong() * 31 + 5) % (maxOf(high ?: 2, 2) - 1) + 1
        Fill.PATTERN -> (i % 2).toLong()
    }
}

/**
 * How close a converted model must answer to its source: |a - b| <= atol (· max(max|b|, [floor]) when [scaled]) + rtol · |b|.
 * A [floor] of 1 scales only outputs larger than 1 (logits in the hundreds), leaving small ones (embeddings) at atol
 */
public data class Tolerance(val atol: Double, val rtol: Double, val scaled: Boolean, val why: String, val floor: Double = 1e-6) {
    override fun toString(): String = "${if (!scaled) "$atol" else if (floor >= 1.0) "${atol}·max(1, max|x|)" else "${atol}·max|x|"} + $rtol·|x| ($why)"
}

/**
 * The rules: what a digest says a model can be converted to, with which inputs, and how close it must answer. They
 * belong to AmieConversion, not to a converter: AOTI4onnx converts what it is given, these decide what that is.
 */
public object Rules {
    /** Element types the converters take as inputs and give as outputs */
    public val TENSOR_TYPES: Set<String> = setOf("float32", "float16", "bfloat16", "float64", "int64", "int32", "bool")

    /** The oldest ONNX operator set onnx2pytorch reads */
    public const val MIN_OPSET: Int = 7

    /** What converts to [target] from a model of [kind] */
    public fun sources(target: Target): Set<ModelKind> = when (target) {
        Target.PROGRAM -> setOf(ModelKind.ONNX, ModelKind.TORCHSCRIPT)
        Target.PTE, Target.COREML, Target.AOTI -> setOf(ModelKind.ONNX, ModelKind.PROGRAM, ModelKind.TORCHSCRIPT)
    }

    /** Why [digest] can't be converted to [target], each reason a sentence; empty when it can */
    public fun problems(digest: ModelDigest, target: Target): List<String> = buildList {
        if (digest.kind !in sources(target)) {
            add("${digest.kind} is not converted to ${target.label}; that is made from ${sources(target).joinToString(" or ")}")
            return@buildList
        }
        if (digest.kind == ModelKind.ONNX) {
            digest.unhandled.forEach { (domain, ops) -> add("it uses ${ops.joinToString()} of $domain, which AOTI4onnx has no converter for") }
            val opset = digest.opset
            if (opset != null && opset < MIN_OPSET) add("its ONNX operator set $opset is older than $MIN_OPSET")
            if (opset != null && digest.converterOpset != null && opset > digest.converterOpset) {
                add("its ONNX operator set $opset is newer than the converter's onnx knows (${digest.converterOpset})")
            }
        }
        if (digest.dataDependent.isNotEmpty()) add("${digest.dataDependent.joinToString()} give shapes that depend on the values, which torch.export can't trace")
        digest.inputs.filter { it.dtype !in TENSOR_TYPES }.forEach { add("its input ${it.name} is ${it.dtype}") }
        digest.outputs.filter { it.dtype !in TENSOR_TYPES && it.dtype != "unknown" }.forEach { add("its output ${it.name} is ${it.dtype}") }
        if (digest.inputs.isEmpty()) add("it declares no inputs")
        if (target == Target.COREML && !System.getProperty("os.name").lowercase().contains("mac")) add("CoreML runs on macOS only")
    }

    /** The inputs a conversion of [digest] takes with [shapes], every open dimension given a size; [dtype] is what floats are exported as */
    public fun inputs(digest: ModelDigest, shapes: Shapes = Shapes(), dtype: ExportDType = ExportDType.FLOAT32): List<InputPlan> {
        val tokens = digest.inputs.filter { it.dtype in INTS }
        // Names of the dimensions token inputs have past the first: a sequence, wherever else they appear
        val sequenceDims = tokens.flatMap { t -> t.shape.orEmpty().drop(1).filterIsInstance<Dim.Open>().map { it.name } }.toSet()
        return digest.inputs.mapIndexed { index, input ->
            val shape = shapes.inputs[input.name] ?: shapes.first?.takeIf { index == 0 } ?: sizes(input, shapes, sequenceDims, digest)
            input.shape?.let { declared ->
                require(declared.size == shape.size) { "${input.name} has rank ${declared.size}, the shape given for it $shape" }
                declared.zip(shape).forEach { (d, s) ->
                    require(d !is Dim.Fixed || d.size == s) { "${input.name} is fixed at ${input.shape}, the shape given for it $shape" }
                }
            }
            // TorchScript goes in as it is: its weights stay in the type they were saved in
            val exported = if (digest.kind == ModelKind.TORCHSCRIPT) input.dtype else when (input.dtype) {
                "float16", "bfloat16", "float32", "float64" -> if (dtype == ExportDType.FLOAT32) "float32" else dtype.cliName
                else -> input.dtype
            }
            InputPlan(input.name, exported, shape, fillOf(input, digest), digest.indexBounds[input.name] ?: if (input.dtype in INTS) 2 else null)
        }
    }

    private fun sizes(input: TensorDigest, shapes: Shapes, sequenceDims: Set<String>, digest: ModelDigest): List<Long> {
        val declared = input.shape ?: throw IllegalArgumentException(
            "${input.name} declares no shape; give it one " + if (input.name == digest.inputs.first().name) "(inputShape, Shapes.first)" else "(Shapes.inputs)")
        // A float input of rank 4 is an image, unless it is a decoder's cache that can't be left out
        val image = if (input.dtype !in INTS && declared.size == 4 && !input.name.lowercase().startsWith("past"))
            digest.images.fill(input.name, declared.map { (it as? Dim.Fixed)?.size ?: -1 }, shapes.batch) else null
        return declared.mapIndexed { i, d ->
            when (d) {
                is Dim.Fixed -> d.size
                is Dim.Open -> shapes.dims[d.name] ?: when {
                    i == 0 -> shapes.batch
                    d.name in sequenceDims || input.dtype in INTS -> shapes.sequence
                    image != null -> image[i]
                    else -> 1
                }
            }
        }
    }

    private fun fillOf(input: TensorDigest, digest: ModelDigest): Fill {
        val name = input.name.lowercase()
        return when {
            input.dtype == "bool" -> Fill.ONES
            input.dtype !in INTS -> Fill.PATTERN
            "mask" in name -> Fill.ONES
            "token_type" in name || "segment" in name -> Fill.ZEROS
            "position" in name -> Fill.RANGE
            input.name in digest.indexBounds || "ids" in name -> Fill.IDS
            else -> Fill.PATTERN
        }
    }

    /** How close [runtime]'s answer to a conversion of [digest], exported as [dtype], must be to the source's */
    public fun tolerance(digest: ModelDigest, runtime: String, dtype: ExportDType = ExportDType.FLOAT32): Tolerance = when {
        runtime == "coreml" -> Tolerance(2e-2, 5e-2, true, "CoreML computes in float16")
        digest.halfPrecision -> Tolerance(2e-2, 5e-2, true, "the source computes in float16, the conversion in ${dtype.cliName}")
        // 8-bit activations are rounded again at every layer, and a value on the edge of a step goes either way
        digest.quantized -> Tolerance(5e-2, 5e-2, true, "the source computes in 8-bit integers, which each runtime rounds its own way", floor = 1.0)
        dtype != ExportDType.FLOAT32 -> Tolerance(2e-2, 5e-2, true, "converted to ${dtype.cliName}")
        // float32 sums in another order differ by a few units in the last place of the largest values: 4e-4 on gpt2's
        // logits, which reach the hundreds, is 1e-6 of them, so the limit grows with an output past 1
        else -> Tolerance(1e-4, 1e-3, true, "float32 on both sides", floor = 1.0)
    }

    private val INTS = setOf("int64", "int32")
}
