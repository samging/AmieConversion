package modelrt

import modelrt.convert.ConverterLayout
import modelrt.convert.PythonEnv
import modelrt.python.PythonWorker
import modelrt.runtime.Tensor
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.abs
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The models the end-to-end tests share, made by `src/test/python/modelrt_fixtures.py` in AOTI4onnx's environment,
 * through a worker of its own (the same protocol the converters are called with).
 */
internal object Fixtures {
    private val made = HashMap<String, Path>()

    fun worker(layout: ConverterLayout): PythonWorker = workers.getOrPut(layout.onnxConverter) {
        val tests = Path.of("src/test/python").toAbsolutePath()
        PythonEnv("fixtures", layout.onnxConverter, layout.onnxEnv.venv, layout.library.resolve("worker.py"), listOf(tests, layout.onnxConverter.resolve("onnx_aoti"))).worker
    }

    private val workers = HashMap<Path, PythonWorker>()

    /** [function] of modelrt_fixtures, writing `<name>` in a temporary folder made once per test run */
    @Synchronized
    fun model(layout: ConverterLayout, function: String, name: String, kwargs: Map<String, Any?> = emptyMap()): Path = made.getOrPut("$function/$kwargs") {
        val path = Files.createTempDirectory("modelrt-fixture").resolve(name)
        worker(layout).call("modelrt_fixtures", function, mapOf("path" to path) + kwargs)
        path
    }

    /** A small CNN as ONNX, input [1, 3, 16, 16] -> [1, 4] */
    fun smallCnn(layout: ConverterLayout): Path = model(layout, "small_cnn", "small_cnn.onnx")

    /** ONNX Runtime's output of [onnx] on an input of 0.5 everywhere, through the pipeline's reference */
    fun onnxReference(pipeline: ModelPipeline, onnx: Path): FloatArray = pipeline.reference(onnx).use { ort ->
        Tensor.full(0.5f, 1, 3, 16, 16).use { x -> ort.forward(x).single().use { it.toFloatArray() } }
    }

    /** PyTorch's output of the ExportedProgram [program] on arange(10) / 10, through the pipeline's reference */
    fun programReference(pipeline: ModelPipeline, program: Path): FloatArray = pipeline.reference(program).use { torch ->
        Tensor.of(FloatArray(10) { it / 10f }, 1, 10).use { x -> torch.forward(x).single().use { it.toFloatArray() } }
    }

    fun assertClose(expected: FloatArray, actual: FloatArray, tolerance: Float, what: String) {
        assertEquals(expected.size, actual.size, "$what: element count")
        val worst = expected.indices.maxOf { abs(expected[it] - actual[it]) }
        assertTrue(worst <= tolerance, "$what: max abs diff $worst > $tolerance\nexpected ${expected.toList()}\nactual   ${actual.toList()}")
    }

    val isMac: Boolean get() = "mac" in System.getProperty("os.name").lowercase()
}
