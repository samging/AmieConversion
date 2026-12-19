package modelrt

import modelrt.convert.ConverterLayout
import modelrt.convert.ConversionCache
import modelrt.convert.PteBackend
import modelrt.runtime.NativeRuntimeException
import modelrt.runtime.DType
import modelrt.runtime.Tensor
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * End to end: Python converters in their own environments, then the C++ ExecuTorch runtime through Kotlin.
 * Needs ../setupEnvs.sh and ../runtime/build.sh to have run.
 */
class ModelPipelineTest {
    private val layout = ConverterLayout.discover()
    private val cacheDir: Path = Files.createTempDirectory("modelrt-test-cache")
    private val pipeline = ModelPipeline(layout, ConversionCache(cacheDir))
    private val root: Path = layout.root!!
    private val program: Path = root.resolve("pt2Topte/model.pt2")

    @AfterTest
    fun cleanup() {
        Files.walk(cacheDir).use { it.sorted(Comparator.reverseOrder()).forEach(Files::deleteIfExists) }
    }

    @Test
    fun `ExportedProgram runs on the C++ runtime and matches PyTorch`() {
        val input = FloatArray(10) { it / 10f }
        val expected = pythonFloats(
            layout.pteEnv.run(listOf("-c", REFERENCE_PROGRAM, program.toString())).stdout,
        )
        for (backend in PteBackend.entries) {
            pipeline.loadProgram(program, backend).use { model ->
                val signature = model.signature()
                assertEquals(listOf("forward"), model.methods)
                assertEquals(DType.FLOAT32, signature.inputs.single().dtype)
                assertEquals(listOf(1L, 10L), signature.inputs.single().shape)

                Tensor.of(input, 1, 10).use { x ->
                    val (y) = model.forward(x)
                    y.use {
                        assertContentEquals(longArrayOf(1, 5), it.shape)
                        assertClose(expected, it.toFloatArray(), 1e-5f, "$backend")
                    }
                }
            }
        }
    }

    @Test
    fun `conversions are cached by content`() {
        val first = pipeline.pteFromProgram(program)
        val after = pipeline.conversionsRun
        val second = pipeline.pteFromProgram(program)
        assertEquals(first, second)
        assertEquals(after, pipeline.conversionsRun, "the second call must not convert again")
        assertTrue(first.ptd.isNotEmpty(), "weights go to a .ptd by default")

        // A new process (a new ModelPipeline on the same cache) also finds it.
        val fresh = ModelPipeline(layout, ConversionCache(cacheDir), pipeline.runtime)
        assertEquals(first, fresh.pteFromProgram(program))
        assertEquals(0, fresh.conversionsRun)
    }

    @Test
    fun `ONNX to pte matches ONNX Runtime`() {
        val dir = Files.createTempDirectory("modelrt-onnx")
        val onnx = dir.resolve("small_cnn.onnx")
        layout.onnxEnv.run(listOf("-c", MAKE_ONNX, onnx.toString()))
        val expected = pythonFloats(layout.onnxEnv.run(listOf("-c", REFERENCE_ONNX, onnx.toString())).stdout)

        for (backend in PteBackend.entries) {
            pipeline.loadOnnx(onnx, longArrayOf(1, 3, 16, 16), backend).use { model ->
                assertEquals(listOf(1L, 3L, 16L, 16L), model.signature().inputs.single().shape)
                Tensor.full(0.5f, 1, 3, 16, 16).use { x ->
                    model.forward(x).single().use { y ->
                        assertContentEquals(longArrayOf(1, 4), y.shape)
                        assertClose(expected, y.toFloatArray(), 1e-4f, "$backend")
                    }
                }
            }
        }
    }

    @Test
    fun `one model serves several threads`() {
        val files = pipeline.pteFromProgram(program)
        pipeline.loadPte(files).use { model ->
            val reference = Tensor.full(1f, 1, 10).use { x -> model.forward(x).single().use { it.toFloatArray() } }
            val pool = Executors.newFixedThreadPool(4)
            try {
                val results = (1..4).map {
                    pool.submit(Callable {
                        Tensor.full(1f, 1, 10).use { x ->
                            (1..50).map { model.forward(x).single().use { y -> y.toFloatArray() } }
                        }
                    })
                }.flatMap { it.get() }
                results.forEach { assertContentEquals(reference, it) }
            } finally {
                pool.shutdown()
            }
        }
    }

    @Test
    fun `mistakes fail with a message, not a crash`() {
        val files = pipeline.pteFromProgram(program)
        val model = pipeline.loadPte(files)
        Tensor.of(LongArray(10), 1, 10).use { wrongType ->
            assertFailsWith<IllegalArgumentException> { model.forward(wrongType) }
        }
        assertFailsWith<IllegalArgumentException> { model.forward() }
        model.close()
        Tensor.full(0f, 1, 10).use { x -> assertFailsWith<IllegalStateException> { model.forward(x) } }

        // An XNNPACK program whose weights are in a .ptd, loaded without it.
        val alone = Files.createTempDirectory("modelrt-alone").resolve("alone.pte")
        Files.copy(files.pte, alone)
        val error = assertFailsWith<NativeRuntimeException> { pipeline.loadPte(alone) }
        assertTrue(".ptd" in error.message!!, error.message)
    }

    @Test
    fun `ExportedProgram converts to CoreML`() {
        if ("mac" !in System.getProperty("os.name").lowercase()) return
        val output = Files.createTempDirectory("modelrt-coreml").resolve("model.mlpackage")
        pipeline.coreMLFromProgram(program, output)
        assertTrue(Files.isRegularFile(output.resolve("Manifest.json")), "no .mlpackage at $output")
    }

    private fun pythonFloats(stdout: String): FloatArray =
        stdout.trim().lines().last().removePrefix("[").removeSuffix("]").split(",").map { it.trim().toFloat() }.toFloatArray()

    private fun assertClose(expected: FloatArray, actual: FloatArray, tolerance: Float, what: String) {
        assertEquals(expected.size, actual.size, "$what: element count")
        val worst = expected.indices.maxOf { abs(expected[it] - actual[it]) }
        assertTrue(worst <= tolerance, "$what: max abs diff $worst > $tolerance\nexpected ${expected.toList()}\nactual   ${actual.toList()}")
    }

    private companion object {
        val REFERENCE_PROGRAM = """
            import json, sys, torch
            program = torch.export.load(sys.argv[1])
            x = (torch.arange(10, dtype=torch.float32) / 10).reshape(1, 10)
            print(json.dumps(program.module()(x).flatten().tolist()))
        """.trimIndent()

        val MAKE_ONNX = """
            import sys, torch, torch.nn as nn
            torch.manual_seed(0)
            model = nn.Sequential(
                nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2),
                nn.Flatten(), nn.Linear(8 * 8 * 8, 4),
            ).eval()
            torch.onnx.export(model, (torch.randn(1, 3, 16, 16),), sys.argv[1],
                              input_names=["input"], output_names=["output"], opset_version=17, dynamo=False)
        """.trimIndent()

        val REFERENCE_ONNX = """
            import json, sys, numpy as np, onnxruntime as ort
            session = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
            x = np.full((1, 3, 16, 16), 0.5, dtype=np.float32)
            print(json.dumps(session.run(None, {session.get_inputs()[0].name: x})[0].flatten().tolist()))
        """.trimIndent()
    }
}
