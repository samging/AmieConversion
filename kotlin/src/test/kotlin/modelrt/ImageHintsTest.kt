package modelrt

import modelrt.convert.ConverterLayout
import modelrt.convert.Converters
import modelrt.digest.ImageHints
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse

/** The sizes an image model leaves open, read from its weights and the configs beside it */
class ImageHintsTest {
    private val layout = ConverterLayout.discover()
    private val open = listOf(-1L, -1L, -1L, -1L)

    private fun model(vararg kwargs: Pair<String, Any?>): Path = Fixtures.model(layout, "image_model", "model.onnx", mapOf(*kwargs))

    /** [onnx] in a repo's layout, `<repo>/onnx/model.onnx`, with [files] at the repo's top */
    private fun repo(onnx: Path, vararg files: Pair<String, String>): Path {
        val home = Files.createTempDirectory("modelrt-repo")
        files.forEach { (name, text) -> Files.writeString(home.resolve(name), text) }
        return Files.copy(onnx, Files.createDirectory(home.resolve("onnx")).resolve("model.onnx"))
    }

    @Test
    fun `the channels are the ones the first convolution takes`() {
        for (count in listOf(1L, 3L, 4L)) {
            assertEquals(listOf(1L, count, 224L, 224L), ImageHints.of(model("channels" to count)).fill("pixels", open))
            assertEquals(listOf(1L, 224L, 224L, count), ImageHints.of(model("channels" to count, "last" to true)).fill("pixels", open), "channels last")
        }
        assertEquals(1L, ImageHints.of(model("channels" to 1, "quantized" to true)).fill("pixels", open)[1], "an 8-bit model")
        assertEquals(4L, ImageHints.of(model("channels" to 4, "group" to 2)).fill("pixels", open)[1], "grouped")
    }

    @Test
    fun `the size is the one its configs say, a photo's first`() {
        val onnx = model("channels" to 1)
        fun sides(vararg files: Pair<String, String>) = ImageHints.of(repo(onnx, *files)).fill("pixels", open).drop(2)
        assertEquals(listOf(28L, 28L), sides("config.json" to """{"image_size": 28}"""))
        assertEquals(listOf(224L, 224L), sides("config.json" to """{"image_size": 518}""", "preprocessor_config.json" to """{"do_center_crop": true, "crop_size": {"height": 224, "width": 224}, "size": {"shortest_edge": 256}}"""))
        assertEquals(listOf(384L, 512L), sides("preprocessor_config.json" to """{"size": {"height": 384, "width": 512}}"""))
        assertEquals(listOf(256L, 256L), sides("preprocessor_config.json" to """{"size": 256}"""))
        assertFalse(ImageHints.of(onnx).sized, "no config: the default is a guess")
    }

    @Test
    fun `the size YOLO's exporter notes in the model is the first`() {
        fun noted(size: String): ImageHints {
            // One more metadata_props entry at the end of the protobuf: field 14, of a key (1) and a value (2)
            val entry = byteArrayOf(10, 5) + "imgsz".toByteArray() + byteArrayOf(18, size.length.toByte()) + size.toByteArray()
            val onnx = repo(model("channels" to 3), "config.json" to """{"image_size": 28}""")
            return ImageHints.of(Files.write(onnx, Files.readAllBytes(onnx) + byteArrayOf(0x72, entry.size.toByte()) + entry))
        }
        assertEquals(listOf(1L, 3L, 480L, 640L), noted("[480, 640]").fill("images", open))
        assertEquals(listOf(1L, 3L, 28L, 28L), noted("[oops").fill("images", open), "not a size")
    }

    @Test
    fun `a merged model keeps the size of each of its inputs`() {
        val sized = repo(model("channels" to 3), "config.json" to """{"image_size": 256}""")
        val other = repo(model("channels" to 1), "config.json" to """{"image_size": [28, 32]}""")
        val unsaid = repo(model("channels" to 3))
        val out = Files.createTempDirectory("modelrt-merged")
        Converters(layout).use { converters ->
            val two = converters.mergeOnnx(listOf(sized, other), out.resolve("two.onnx"), parallel = true, keys = listOf("a", "b")).path
            val hints = ImageHints.of(two)
            assertEquals(listOf(1L, 3L, 256L, 256L), hints.fill("pixels", open))
            assertEquals(listOf(1L, 1L, 28L, 32L), hints.fill("m2_pixels", open))
            val three = ImageHints.of(converters.mergeOnnx(listOf(unsaid, two), out.resolve("three.onnx"), parallel = true, keys = listOf("a", "b")).path)
            assertEquals(listOf(1L, 3L, 224L, 224L), three.fill("pixels", open), "no file says: the default, not another's")
            assertEquals(listOf(1L, 3L, 256L, 256L), three.fill("m2_pixels", open))
        }
    }

    @Test
    fun `fixed sizes are kept and a file that is no model says nothing`() {
        assertEquals(listOf(1L, 3L, 48L, 224L), ImageHints.NONE.fill("x", listOf(-1, 3, 48, -1)))
        val text = Files.writeString(Files.createTempFile("not-a-model", ".onnx"), "hello")
        assertEquals(listOf(1L, 3L, 224L, 224L), ImageHints.of(text).fill("x", open))
    }
}
