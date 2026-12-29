package modelrt.digest

import modelrt.python.Json
import java.lang.foreign.Arena
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardOpenOption

/**
 * The sizes of an ONNX model's image inputs that its declared shapes leave open, read from the model instead of assumed:
 *
 *  - the channels from the weights of the first convolution an input reaches (`[out, in / group, h, w]`): 1 for a
 *    grayscale model, 3 for RGB, 4 for RGBA, and on which axis they are (a Transpose before it: channels last);
 *    else `num_channels` of its config.json; else 3
 *  - height and width from the model's own `imgsz` note (Ultralytics' YOLO), else its preprocessor_config.json (what a photo is made into), else `image_size` of its
 *    config.json; else [DEFAULT_SIDE]
 *
 * A merged model (amieconv.merge) has no configs of its own beside it, and its inputs may take images of different sizes:
 * the merge notes in it the size of each, and that note is all that counts there.
 */
public data class ImageHints(
    /** What the weights say, by input name */
    val channels: Map<String, Channels>,
    /** `num_channels` of config.json */
    val configured: Long?,
    val height: Long?,
    val width: Long?,
    /** Height and width by input name, as a merge notes them; [height] and [width] are for every input */
    val sizes: Map<String, Pair<Long, Long>> = emptyMap(),
) {
    /** [count] channels on [axis] of the input */
    public data class Channels(val count: Long, val axis: Int)

    /** Whether a file says the height and width, so they are no guess */
    public val sized: Boolean get() = height != null && width != null

    /** Height and width of the images the input [name] takes, null when no file says */
    public fun sizeOf(name: String): Pair<Long, Long>? = sizes[name] ?: if (height != null && width != null) height to width else null

    /** [shape] of the rank 4 input [name] with its open sizes (-1, 0) filled; the fixed ones are kept. [side] is for what no file says */
    public fun fill(name: String, shape: List<Long>, batch: Long = 1, side: Long = DEFAULT_SIDE): List<Long> {
        require(shape.size == 4) { "$name has rank ${shape.size}, an image has 4" }
        val known = channels[name]
        val axis = known?.axis?.takeIf { it in 1..3 } ?: if (shape[3] in 1L..4L && shape[1] !in 1L..4L) 3 else 1
        val rows = if (axis == 1) 2 else 1
        val size = sizeOf(name)
        return shape.mapIndexed { i, declared ->
            when {
                declared > 0 -> declared
                i == 0 -> batch
                i == axis -> known?.count ?: configured ?: 3
                i == rows -> size?.first ?: height ?: side
                else -> size?.second ?: width ?: side
            }
        }
    }

    public companion object {
        public const val DEFAULT_SIDE: Long = 224
        public val NONE: ImageHints = ImageHints(emptyMap(), null, null, null)

        /** The note amieconv.merge leaves in a merged model: `{"<input>": [height, width]}` */
        private const val MERGED_SIZES = "amieconv.image_sizes"

        /** The hints of the model at [onnx]; what can't be read is left unsaid, never an error */
        public fun of(onnx: Path): ImageHints = of(onnx, runCatching { OnnxGraph.read(onnx) }.getOrNull())

        /** The image size a file says for each input of the model at [onnx], for a merge to note */
        internal fun sizesOf(onnx: Path): Map<String, List<Long>> {
            val graph = runCatching { OnnxGraph.read(onnx) }.getOrNull() ?: return emptyMap()
            val hints = of(onnx, graph)
            return graph.inputs.mapNotNull { name -> hints.sizeOf(name)?.let { name to it.toList() } }.toMap()
        }

        private fun of(onnx: Path, graph: OnnxGraph?): ImageHints {
            val channels = runCatching { graph?.imageChannels() }.getOrNull() ?: emptyMap()
            graph?.notes?.get(MERGED_SIZES)?.let { note ->
                val sizes = runCatching { (Json.parse(note) as Map<*, *>).mapNotNull { (name, size) -> side(size)?.let { name.toString() to it } }.toMap() }.getOrDefault(emptyMap())
                return ImageHints(channels, null, null, null, sizes)
            }
            val noted = graph?.notes?.get("imgsz")?.let { runCatching { side(Json.parse(it)) }.getOrNull() }
            val homes = homes(onnx)
            val config = json(homes, "config.json")
            val size = noted ?: json(homes, "preprocessor_config.json")?.let(::photoSize) ?: config?.let { side(it["image_size"]) ?: side(vision(it)?.get("image_size")) }
            return ImageHints(channels, config?.let { count(it["num_channels"]) ?: count(vision(it)?.get("num_channels")) }, size?.first, size?.second)
        }

        /** The model's folder, and the folders above it that are the same model's: a repo keeps its configs at its top and the model in `onnx/` */
        private fun homes(onnx: Path): List<Path> {
            val homes = ArrayList<Path>()
            var dir: Path? = onnx.toAbsolutePath().parent
            while (dir != null && homes.size < 3) {
                val below = homes.lastOrNull()
                if (below != null && below.fileName?.toString() != "onnx" && !Files.isRegularFile(dir.resolve("source.json"))) break
                homes.add(dir)
                dir = dir.parent
            }
            return homes
        }

        @Suppress("UNCHECKED_CAST")
        private fun json(homes: List<Path>, name: String): Map<String, Any?>? =
            homes.map { it.resolve(name) }.firstOrNull { Files.isRegularFile(it) }?.let { runCatching { Json.parse(Files.readString(it)) as? Map<String, Any?> }.getOrNull() }

        private fun vision(config: Map<String, Any?>): Map<*, *>? = config["vision_config"] as? Map<*, *> ?: config["encoder"] as? Map<*, *>

        private fun count(value: Any?): Long? = (value as? Number)?.toLong()?.takeIf { it > 0 }

        /** The size a photo has once it is preprocessed: the crop when it is cropped, else what it is resized to */
        private fun photoSize(config: Map<String, Any?>): Pair<Long, Long>? =
            (if (config["do_center_crop"] == true) side(config["crop_size"]) else null) ?: side(config["size"])

        /** Height and width of a size as the configs write one: 224, [224, 224], {"height", "width"} or {"shortest_edge"} */
        private fun side(value: Any?): Pair<Long, Long>? = when (value) {
            is Number -> count(value)?.let { it to it }
            is List<*> -> if (value.size == 2) count(value[0])?.let { h -> count(value[1])?.let { h to it } } else null
            is Map<*, *> -> count(value["height"])?.let { h -> count(value["width"])?.let { h to it } } ?: count(value["shortest_edge"])?.let { it to it }
            else -> null
        }
    }
}

/** An ONNX file's graph without its weights: nodes, inputs and the dimensions of the initializers, read from the protobuf as it lies in the file */
internal class OnnxGraph private constructor(
    private val nodes: List<Node>,
    val inputs: Set<String>,
    private val dims: Map<String, List<Long>>,
    /** What the exporter noted about the model (metadata_props) */
    val notes: Map<String, String>,
) {
    class Node(val op: String, val inputs: List<String>, val outputs: List<String>, val group: Long, val perm: List<Long>?, val value: List<Long>?)

    fun imageChannels(): Map<String, ImageHints.Channels> {
        val made = HashMap<String, Node>()
        nodes.forEach { n -> n.outputs.forEach { made[it] = n } }

        fun constant(name: String): List<Long>? {
            var at = name
            repeat(MAX_STEPS) {
                dims[at]?.let { return it }
                val n = made[at] ?: return null
                if (n.op == "Constant") return n.value
                if (n.op !in WEIGHT_STEPS) return null
                at = n.inputs.firstOrNull() ?: return null
            }
            return null
        }

        val found = LinkedHashMap<String, ImageHints.Channels>()
        for (conv in nodes) {
            val weight = when (conv.op) { "Conv", "ConvInteger", "FusedConv" -> 1; "QLinearConv" -> 3; else -> continue }
            var at = conv.inputs.firstOrNull() ?: continue
            var axis = 1
            var steps = 0
            while (at !in inputs && steps++ < MAX_STEPS) {
                val n = made[at] ?: break
                at = when (n.op) {
                    "Transpose" -> { axis = n.perm?.getOrNull(axis)?.toInt() ?: break; n.inputs[0] }
                    in SAME_CHANNELS -> n.inputs[0]
                    // Normalizing inside the graph: the operand that is no constant is the image
                    "Add", "Sub", "Mul", "Div" -> n.inputs.filter { constant(it) == null }.singleOrNull() ?: break
                    else -> break
                }
            }
            if (at !in inputs || at in found) continue
            val shape = constant(conv.inputs.getOrNull(weight) ?: continue) ?: continue
            if (shape.size == 4) found[at] = ImageHints.Channels(shape[1] * conv.group, axis)
        }
        return found
    }

    companion object {
        private const val MAX_STEPS = 64
        private val WEIGHT_STEPS = setOf("Cast", "Identity", "DequantizeLinear", "QuantizeLinear")
        private val SAME_CHANNELS = setOf("Cast", "Identity", "Pad", "Clip", "Resize", "Upsample", "QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear", "BatchNormalization")

        fun read(path: Path): OnnxGraph = FileChannel.open(path, StandardOpenOption.READ).use { file ->
            require(file.size() <= Int.MAX_VALUE) { "$path is over 2 GB" }
            val nodes = ArrayList<Node>()
            val inputs = LinkedHashSet<String>()
            val dims = HashMap<String, List<Long>>()
            val notes = HashMap<String, String>()
            // Let go of as it ends, not when the garbage collector gets to it: Windows keeps a mapped file from being written or deleted
            Arena.ofConfined().use { arena -> message(file.map(FileChannel.MapMode.READ_ONLY, 0, file.size(), arena).asByteBuffer()) { model, graph ->
                if (model == 14) {
                    var key = ""; var value = ""
                    message(graph.bytes) { f, v -> when (f) { 1 -> key = v.text; 2 -> value = v.text } }
                    notes[key] = value
                }
                if (model == 7) message(graph.bytes) { field, v ->
                    when (field) {
                        1 -> nodes += node(v.bytes)
                        5 -> tensor(v.bytes).let { (name, shape) -> dims[name] = shape }
                        11 -> message(v.bytes) { f, name -> if (f == 1) inputs += name.text }
                    }
                }
            } }
            // Older exports list their weights among the inputs too
            OnnxGraph(nodes, inputs - dims.keys, dims, notes)
        }

        private fun node(bytes: ByteBuffer): Node {
            var op = ""; var group = 1L; var perm: List<Long>? = null; var value: List<Long>? = null
            val takes = ArrayList<String>(); val gives = ArrayList<String>()
            message(bytes) { field, v ->
                when (field) {
                    1 -> takes += v.text
                    2 -> gives += v.text
                    4 -> op = v.text
                    5 -> {
                        var name = ""; var int = 0L; var held: List<Long>? = null; val ints = ArrayList<Long>()
                        message(v.bytes) { f, a -> when (f) { 1 -> name = a.text; 3 -> int = a.number; 5 -> held = tensor(a.bytes).second; 8 -> a.numbersInto(ints) } }
                        when (name) { "group" -> group = int; "perm" -> perm = ints; "value" -> value = held }
                    }
                }
            }
            return Node(op, takes, gives, group, perm, value)
        }

        private fun tensor(bytes: ByteBuffer): Pair<String, List<Long>> {
            var name = ""; val shape = ArrayList<Long>()
            message(bytes) { field, v -> when (field) { 1 -> v.numbersInto(shape); 8 -> name = v.text } }
            return name to shape
        }

        /** One field's value: a [number], or the [bytes] of a text, a message or packed numbers */
        private class Value(val number: Long, private val held: ByteBuffer?) {
            val bytes: ByteBuffer get() = checkNotNull(held) { "not a message" }
            val text: String get() = Charsets.UTF_8.decode(bytes.duplicate()).toString()
            fun numbersInto(list: MutableList<Long>) { if (held == null) list += number else held.duplicate().let { while (it.hasRemaining()) list += varint(it) } }
        }

        private fun message(from: ByteBuffer, field: (Int, Value) -> Unit) {
            val b = from.duplicate().order(ByteOrder.LITTLE_ENDIAN)
            while (b.hasRemaining()) {
                val key = varint(b)
                val value = when ((key and 7).toInt()) {
                    0 -> Value(varint(b), null)
                    1 -> Value(b.getLong(), null)
                    2 -> varint(b).toInt().let { size -> Value(0, b.slice(b.position(), size)).also { b.position(b.position() + size) } }
                    5 -> Value(b.getInt().toLong(), null)
                    else -> throw IllegalArgumentException("not a protobuf message")
                }
                field((key ushr 3).toInt(), value)
            }
        }

        private fun varint(b: ByteBuffer): Long {
            var value = 0L; var shift = 0
            while (true) {
                val byte = b.get().toLong()
                value = value or ((byte and 0x7f) shl shift)
                if (byte >= 0) return value
                shift += 7
                require(shift < 70) { "not a protobuf number" }
            }
        }
    }
}
