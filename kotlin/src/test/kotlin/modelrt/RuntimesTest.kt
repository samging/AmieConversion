package modelrt

import modelrt.plan.Target
import modelrt.plan.Shapes
import modelrt.plan.Route
import modelrt.convert.ExportDType
import modelrt.convert.ConversionException
import modelrt.convert.ConversionCache
import modelrt.convert.ConverterLayout
import modelrt.runtime.AotiModel
import modelrt.runtime.ComputeUnits
import modelrt.runtime.CoreMLModel
import modelrt.runtime.DType
import modelrt.runtime.NativeRuntimeException
import modelrt.runtime.RuntimeModel
import modelrt.runtime.Tensor
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * The CoreML and AOTInductor runtimes, end to end: a model converted by the Python converters, run through the C API
 * from Kotlin, against the reference its source gives. CoreML runs on macOS only; AOTI needs libaoti_runtime, which
 * runtime/build.sh builds against AOTI4onnx's libtorch.
 */
class RuntimesTest {
    private val layout = ConverterLayout.discover()
    private val cacheDir: Path = Files.createTempDirectory("modelrt-runtimes-cache")
    private val pipeline = ModelPipeline(layout, ConversionCache(cacheDir))
    private val program: Path = layout.root!!.resolve("pt2Topte/model.pt2")

    @AfterTest
    fun cleanup() {
        Files.walk(cacheDir).use { it.sorted(Comparator.reverseOrder()).forEach(Files::deleteIfExists) }
    }

    @Test
    fun `an mlpackage runs on CoreML and matches PyTorch`() {
        if (!Fixtures.isMac) return
        val expected = Fixtures.programReference(pipeline, program)
        val mlpackage = pipeline.mlpackageFromProgram(program)
        assertEquals(ModelKind.COREML, ModelKind.of(mlpackage))
        for (units in listOf(ComputeUnits.CPU_ONLY, ComputeUnits.ALL)) {
            pipeline.loadCoreML(mlpackage, units).use { model ->
                assertEquals("coreml", model.runtime)
                val input = model.inputs.single()
                assertEquals(DType.FLOAT32, input.dtype)
                assertEquals(listOf(1L, 10L), input.shape)
                Tensor.of(FloatArray(10) { it / 10f }, 1, 10).use { x ->
                    model.forward(x).single().use { y ->
                        assertEquals(DType.FLOAT32, y.dtype, "a float16 output comes back as float32")
                        assertContentEquals(longArrayOf(1, 5), y.shape)
                        // CoreML computes in float16 by default
                        Fixtures.assertClose(expected, y.toFloatArray(), 1e-2f, "coreml $units")
                    }
                    // By name, as the model calls its input
                    model.run(mapOf(input.name to x)).single().use { y -> Fixtures.assertClose(expected, y.toFloatArray(), 1e-2f, "by name") }
                }
            }
        }
    }

    @Test
    fun `ONNX to mlpackage matches ONNX Runtime`() {
        if (!Fixtures.isMac) return
        val onnx = Fixtures.smallCnn(layout)
        val expected = Fixtures.onnxReference(pipeline, onnx)
        val mlpackage = pipeline.mlpackageFromOnnx(onnx, longArrayOf(1, 3, 16, 16))
        val runs = pipeline.conversionsRun
        assertEquals(mlpackage, pipeline.mlpackageFromOnnx(onnx, longArrayOf(1, 3, 16, 16)), "cached")
        assertEquals(runs, pipeline.conversionsRun)
        (pipeline.load(mlpackage) as CoreMLModel).use { model ->
            Tensor.full(0.5f, 1, 3, 16, 16).use { x ->
                model.forward(x).single().use { y -> Fixtures.assertClose(expected, y.toFloatArray(), 1e-2f, "coreml") }
            }
        }
    }

    @Test
    fun `CoreML mistakes fail with a message`() {
        if (!Fixtures.isMac) return
        val model = pipeline.loadCoreML(pipeline.mlpackageFromProgram(program))
        assertFailsWith<IllegalArgumentException> { model.forward() }
        Tensor.of(FloatArray(10), 1, 10).use { x ->
            assertFailsWith<IllegalArgumentException> { model.run(mapOf("nope" to x)) }
        }
        Tensor.of(LongArray(10), 1, 10).use { wrongType -> assertFailsWith<IllegalArgumentException> { model.forward(wrongType) } }
        Tensor.of(FloatArray(7), 1, 7).use { wrongShape ->
            val e = assertFailsWith<NativeRuntimeException> { model.forward(wrongShape) }
            assertTrue(e.message!!.isNotBlank())
        }
        model.close()
        model.close()
        Tensor.of(FloatArray(10), 1, 10).use { x -> assertFailsWith<IllegalStateException> { model.forward(x) } }
        // Not a model
        val junk = Files.createTempDirectory("modelrt-junk").resolve("junk.mlpackage").also { Files.createDirectories(it) }
        assertFailsWith<NativeRuntimeException> { pipeline.loadCoreML(junk) }
    }

    @Test
    fun `an AOTInductor package runs on libtorch and matches ONNX Runtime`() {
        val onnx = Fixtures.smallCnn(layout)
        val expected = Fixtures.onnxReference(pipeline, onnx)
        val pt2 = pipeline.aotiFromOnnx(onnx, longArrayOf(1, 3, 16, 16))
        assertEquals(ModelKind.AOTI, ModelKind.of(pt2))
        assertTrue(AotiModel.isPackage(pt2))
        assertEquals(ModelKind.PROGRAM, ModelKind.of(program), "an ExportedProgram is told apart from a package")
        val runs = pipeline.conversionsRun
        assertEquals(pt2, pipeline.aotiFromOnnx(onnx, longArrayOf(1, 3, 16, 16)), "cached")
        assertEquals(runs, pipeline.conversionsRun)

        (pipeline.load(pt2) as AotiModel).use { model ->
            assertEquals("aoti", model.runtime)
            assertEquals(listOf(1L, 3L, 16L, 16L), model.inputs.single().shape, "from the package's model_meta.json")
            assertEquals(listOf(1L, 4L), model.outputs.single().shape)
            Tensor.full(0.5f, 1, 3, 16, 16).use { x ->
                model.forward(x).single().use { y ->
                    assertContentEquals(longArrayOf(1, 4), y.shape)
                    Fixtures.assertClose(expected, y.toFloatArray(), 1e-4f, "aoti")
                }
            }
            Tensor.full(0.5f, 2, 3, 16, 16).use { batch ->
                val e = assertFailsWith<IllegalArgumentException> { model.forward(batch) }
                assertTrue("compiled into the package" in e.message!!, e.message)
            }
        }
        // An ExportedProgram is no package
        assertFailsWith<IllegalArgumentException> { pipeline.loadAoti(program) }
    }

    /** [source] as every target, each answering as it does in PyTorch */
    private fun everywhere(source: Path, shapes: Shapes, dir: Path) {
        val plan = pipeline.plan(source, shapes)
        for (target in Target.entries.filter { it != Target.PROGRAM }) {
            if (target == Target.COREML && !Fixtures.isMac) continue
            assertTrue(plan.route(target) is Route.Open, "$target: ${plan.route(target)}")
            val made = when (target) {
                Target.PTE -> pipeline.writePte(source, dir.resolve("m.pte"), shapes).pte
                Target.COREML -> pipeline.writeMlpackage(source, dir.resolve("m.mlpackage"), shapes)
                else -> pipeline.writeAoti(source, dir.resolve("m.aoti.pt2"), shapes)
            }
            pipeline.load(made).use { model ->
                val check = pipeline.verify(source, model, shapes)
                assertTrue(check.passed, "$source as $target: ${check.reason}")
            }
        }
    }

    @Test
    fun `TorchScript converts to every target, its shapes read from its weights`(@org.junit.jupiter.api.io.TempDir dir: Path) {
        val image = Fixtures.model(layout, "torchscript", "image.pt")
        assertEquals("[batch, 3, height, width]", pipeline.digest(image).inputs.single().shape.toString())
        val shapes = Shapes.of(longArrayOf(1, 3, 32, 32))
        everywhere(image, shapes, dir)
        val program = pipeline.writeProgram(image, dir.resolve("image.pt2"), shapes)
        assertEquals(ModelKind.PROGRAM, ModelKind.of(program))
        assertEquals(listOf(1L, 3L, 32L, 32L), pipeline.reference(program).use { it.inputs.single().shape })
        assertTrue("dtype is for ONNX" in assertFailsWith<ConversionException> { pipeline.writePte(image, dir.resolve("h.pte"), shapes, dtype = ExportDType.FLOAT16) }.message!!)
    }

    @Test
    fun `TorchScript of a text model takes its ids and mask`(@org.junit.jupiter.api.io.TempDir dir: Path) {
        val text = Fixtures.model(layout, "torchscript", "text.pt", mapOf("kind" to "text"))
        val inputs = pipeline.plan(text, Shapes(sequence = 12)).inputs!!
        assertEquals(listOf("input_ids" to listOf(1L, 12L), "attention_mask" to listOf(1L, 12L)), inputs.map { it.name to it.shape })
        assertEquals(listOf("int64", "int64"), inputs.map { it.dtype })
        everywhere(text, Shapes(sequence = 12), dir)
        val weights = Fixtures.model(layout, "torchscript", "weights.pt", mapOf("kind" to "weights"))
        assertTrue("no graph to convert" in assertFailsWith<ConversionException> { pipeline.plan(weights) }.message!!)
    }

    @Test
    fun `an ExportedProgram converts to every target`(@org.junit.jupiter.api.io.TempDir dir: Path) {
        everywhere(program, Shapes(), dir)
        val again = pipeline.plan(program).route(Target.PROGRAM)
        assertTrue(again is Route.Closed && "that is made from" in again.reasons.single(), "$again")
    }

    @Test
    fun `every runtime is one RuntimeModel`() {
        val onnx = Fixtures.smallCnn(layout)
        val expected = Fixtures.onnxReference(pipeline, onnx)
        val shape = longArrayOf(1, 3, 16, 16)
        val files = buildList {
            add(pipeline.pteFromOnnx(onnx, shape).pte)
            add(pipeline.aotiFromOnnx(onnx, shape))
            if (Fixtures.isMac) add(pipeline.mlpackageFromOnnx(onnx, shape))
        }
        files.forEach { file ->
            val model: RuntimeModel = pipeline.load(file)
            model.use {
                assertEquals(listOf(1L, 3L, 16L, 16L), it.inputs.single().shape, it.runtime)
                Tensor.full(0.5f, *shape).use { x ->
                    it.forward(x).single().use { y ->
                        Fixtures.assertClose(expected, y.toFloatArray(), if (it.runtime == "coreml") 1e-2f else 1e-4f, it.runtime)
                    }
                }
            }
        }
        assertFailsWith<IllegalArgumentException> { pipeline.load(onnx) }
    }

    @Test
    fun `a program's weights are its ptd and the numbered ones after it`() {
        val dir = java.nio.file.Files.createTempDirectory("ptd")
        try {
            val pte = dir.resolve("m.pte")
            assertEquals(emptyList(), modelrt.runtime.ExecuTorchRuntime.weightsOf(pte))
            // A gap ends them, and another model's are not its own
            for (name in listOf("m.ptd", "m.1.ptd", "m.2.ptd", "m.4.ptd", "m2.ptd")) java.nio.file.Files.createFile(dir.resolve(name))
            assertEquals(listOf("m.ptd", "m.1.ptd", "m.2.ptd"), modelrt.runtime.ExecuTorchRuntime.weightsOf(pte).map { it.fileName.toString() })
        } finally {
            dir.toFile().deleteRecursively()
        }
    }
}
