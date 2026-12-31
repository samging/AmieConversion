package modelrt

import modelrt.convert.ConversionCache
import modelrt.convert.ConversionException
import modelrt.convert.ConverterLayout
import modelrt.digest.Dim
import modelrt.plan.Fill
import modelrt.plan.Route
import modelrt.plan.Rules
import modelrt.plan.Shapes
import modelrt.plan.Target
import modelrt.python.PythonCallException
import modelrt.runtime.DType
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * Digest -> rules -> plan -> conversion -> check, end to end, on models like the ones that broke the single-input
 * path: a text encoder with two int64 inputs, open dimensions and float16 weights (as mmBERT), a model of a custom
 * operator domain, and one the converter refuses.
 */
class DigestPlanTest {
    private val layout = ConverterLayout.discover()
    private val cacheDir: Path = Files.createTempDirectory("modelrt-plan-cache")
    private val pipeline = ModelPipeline(layout, ConversionCache(cacheDir))

    @AfterTest
    fun cleanup() {
        Files.walk(cacheDir).use { it.sorted(Comparator.reverseOrder()).forEach(Files::deleteIfExists) }
    }

    private val text: Path get() = Fixtures.model(layout, "text_encoder", "text_encoder.onnx")

    @Test
    fun `the worker calls modules by name and survives what they raise`() {
        val worker = Fixtures.worker(layout)
        val e = assertFailsWith<PythonCallException> { worker.call("modelrt_fixtures", "fail", mapOf("message" to "on purpose")) }
        assertEquals("KeyError", e.type)
        assertTrue("on purpose" in e.pythonMessage && "modelrt_fixtures" in e.trace, e.trace)
        assertFailsWith<PythonCallException> { worker.call("modelrt_fixtures", "_private") }
        // The same process answers the next call
        assertEquals(text.toString(), worker.call("modelrt_fixtures", "text_encoder", mapOf("path" to text.resolveSibling("again.onnx"))).toString().replace("again", "text_encoder"))
    }

    @Test
    fun `a digest says what an ONNX model is, its version and its inputs`() {
        val d = pipeline.digest(text)
        assertEquals(ModelKind.ONNX, d.kind)
        assertEquals("10", d.formatVersion)
        assertEquals(18, d.opset)
        assertEquals(listOf("input_ids", "attention_mask"), d.inputs.map { it.name })
        assertEquals(listOf("int64", "int64"), d.inputs.map { it.dtype })
        assertEquals(listOf(Dim.Open("batch"), Dim.Open("sequence")), d.inputs[0].shape)
        assertEquals("float16", d.outputs.single().dtype)
        assertEquals(mapOf("input_ids" to 50L), d.indexBounds, "the ids index an embedding of 50 rows")
        assertTrue(d.halfPrecision)
        assertTrue("LayerNormalization" in d.ops)
        assertTrue(d.converterOpset!! >= 18)
        assertEquals(emptyList(), d.externalFiles)
        val external = pipeline.digest(Fixtures.model(layout, "text_encoder", "external.onnx", mapOf("external" to true)))
        assertEquals(listOf("external.onnx_data"), external.externalFiles, "the files its weights are in")
        val cnn = pipeline.digest(Fixtures.smallCnn(layout))
        assertEquals(listOf(1L, 3L, 16L, 16L), cnn.inputs.single().fixedShape)
        assertEquals("float32", cnn.inputs.single().dtype)
    }

    @Test
    fun `weights rewritten by a fine-tune convert again, the same weights do not`() {
        val onnx = Fixtures.model(layout, "text_encoder", "tuned.onnx", mapOf("external" to true, "half" to false))
        val data = onnx.resolveSibling("tuned.onnx_data")
        val first = pipeline.programFromOnnx(onnx, Shapes(sequence = 8))
        var before = pipeline.conversionsRun
        // Touched, the same bytes: found
        java.nio.file.Files.setLastModifiedTime(data, java.nio.file.attribute.FileTime.fromMillis(System.currentTimeMillis() - 60_000))
        assertEquals(first, pipeline.programFromOnnx(onnx, Shapes(sequence = 8)))
        assertEquals(before, pipeline.conversionsRun)
        // Fine-tuned: other weights in the external file, the model file untouched
        val bytes = java.nio.file.Files.readAllBytes(data)
        val floats = java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until bytes.size / 4) floats.putFloat(i * 4, floats.getFloat(i * 4) * 0.5f)
        java.nio.file.Files.write(data, bytes)
        before = pipeline.conversionsRun
        val tuned = pipeline.programFromOnnx(onnx, Shapes(sequence = 8))
        assertEquals(before + 1, pipeline.conversionsRun, "the weights changed: converted again")
        assertTrue(tuned != first)
    }

    @Test
    fun `the rules give every input a shape and an example`() {
        val d = pipeline.digest(text)
        val (ids, mask) = Rules.inputs(d, Shapes(sequence = 16))
        assertEquals(listOf(1L, 16L), ids.shape)
        assertEquals(Fill.IDS, ids.fill)
        assertEquals(50L, ids.high)
        assertEquals(Fill.ONES, mask.fill)
        assertEquals(listOf(1L, 8L), Rules.inputs(d, Shapes(dims = mapOf("sequence" to 8)))[1].shape, "a named dimension")
        ids.sample().use { t -> assertTrue(t.toLongArray().all { it in 1 until 50 }, "ids inside the vocabulary") }
        // A fixed dimension can't be given another size
        assertFailsWith<IllegalArgumentException> { Rules.inputs(pipeline.digest(Fixtures.smallCnn(layout)), Shapes.of(longArrayOf(2, 3, 16, 16))) }
        assertTrue(Rules.tolerance(d, "executorch").scaled, "a float16 source is compared relative to its scale")
        val float32 = Rules.tolerance(pipeline.digest(Fixtures.smallCnn(layout)), "executorch")
        assertTrue(float32.scaled && float32.floor == 1.0, "float32 is scaled only past 1, so logits in the hundreds may differ in their last places and small outputs keep 1e-4")
    }

    @Test
    fun `a text encoder with two int64 inputs converts to a pte that matches ONNX Runtime`() {
        val shapes = Shapes(sequence = 16)
        val plan = pipeline.plan(text, shapes)
        val route = plan.route(Target.PTE)
        assertIs<Route.Open>(route, plan.toString())
        assertEquals(2, route.steps.size)
        pipeline.loadPte(pipeline.pteFromOnnx(text, shapes)).use { model ->
            assertEquals(listOf("input_ids", "attention_mask"), model.inputs.map { it.name }, "named from the conversion's meta")
            assertEquals(listOf(DType.INT64, DType.INT64), model.inputs.map { it.dtype })
            assertEquals(listOf(1L, 16L), model.inputs[0].shape)
            val check = pipeline.verify(text, model, shapes)
            assertTrue(check.passed, check.toString())
            assertTrue(check.steps.single().contains("executorch matches onnxruntime"), check.steps.toString())
        }
        if (pipeline.unavailable(ModelKind.AOTI) == null) {
            pipeline.loadAoti(pipeline.aotiFromOnnx(text, shapes)).use { model ->
                assertEquals(listOf("input_ids", "attention_mask"), model.inputs.map { it.name })
                assertTrue(pipeline.verify(text, model, shapes).passed)
            }
        }
    }

    @Test
    fun `a route the rules close starts no conversion`() {
        val custom = Fixtures.model(layout, "custom_domain", "custom.onnx")
        val plan = pipeline.plan(custom)
        val pte = assertIs<Route.Closed>(plan.route(Target.PTE))
        assertTrue(pte.reasons.any { "com.microsoft" in it }, pte.reasons.toString())
        assertNull(plan.best(Target.PTE, Target.AOTI, Target.COREML))
        val e = assertFailsWith<ConversionException> { pipeline.pteFromOnnx(custom) }
        assertTrue("com.microsoft" in e.message!!)
        assertEquals(0, pipeline.conversionsRun)
    }

    @Test
    fun `a text generator converts without its cache and answers as it does with an empty one`() {
        val decoder = Fixtures.model(layout, "decoder", "decoder.onnx")
        val d = pipeline.digest(decoder)
        assertEquals(listOf("past_key_values.0.key", "past_key_values.0.value"), d.cache)
        assertEquals(listOf("input_ids", "attention_mask") to listOf("logits"), d.inputs.map { it.name } to d.outputs.map { it.name })
        assertEquals(emptyMap(), d.unhandled, "its attention is ONNX Runtime's own, which AOTI4onnx converts")
        val shapes = Shapes(sequence = 8)
        val check = pipeline.loadPte(pipeline.pteFromOnnx(decoder, shapes)).use { model ->
            assertEquals(listOf(listOf(1L, 1L, 5L)), model.outputs.map { it.shape }, "the last token's logits alone")
            pipeline.verify(decoder, model, shapes)
        }
        assertTrue(check.passed, check.toString())
    }

    @Test
    fun `a conversion the converter refused is remembered until it is forgotten`() {
        val det = Fixtures.model(layout, "unconvertible", "det.onnx")
        assertIs<Route.Open>(pipeline.plan(det).route(Target.PTE), "the digest has nothing against it")
        val e = assertFailsWith<PythonCallException> { pipeline.pteFromOnnx(det) }
        assertTrue("det" in e.message!!.lowercase(), e.message)
        val closed = assertIs<Route.Closed>(pipeline.plan(det).route(Target.PTE))
        assertTrue(closed.reasons.single().startsWith("it failed to convert before"), closed.reasons.toString())
        val again = assertFailsWith<ConversionException> { pipeline.pteFromOnnx(det) }
        assertTrue("failed to convert before" in again.message!!)
        assertTrue(pipeline.forgetFailures() > 0)
        assertIs<Route.Open>(pipeline.plan(det).route(Target.PTE))
    }

    @Test
    fun `a pte made from an ExportedProgram is checked against it in PyTorch`() {
        val program = layout.root!!.resolve("pt2Topte/model.pt2")
        val digest = pipeline.digest(program)
        assertEquals(ModelKind.PROGRAM, digest.kind)
        assertEquals(listOf(1L, 10L), digest.inputs.single().fixedShape)
        pipeline.loadPte(pipeline.pteFromProgram(program)).use { model ->
            val check = pipeline.verify(program, model)
            assertTrue(check.passed, check.toString())
            assertTrue("pytorch" in check.steps.single())
        }
        // A model checked against what it wasn't converted from fails, with the reason
        pipeline.loadPte(pipeline.pteFromOnnx(Fixtures.smallCnn(layout))).use { model ->
            val wrong = pipeline.verify(text, model, Shapes(sequence = 16))
            assertTrue(!wrong.passed && wrong.reason!!.contains("inputs"), wrong.toString())
        }
    }
}
