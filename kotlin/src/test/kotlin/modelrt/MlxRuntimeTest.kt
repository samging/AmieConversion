package modelrt

import modelrt.convert.ConverterLayout
import modelrt.python.Json
import modelrt.runtime.MlxRuntime
import modelrt.runtime.Model
import modelrt.runtime.NativeRuntimeException
import modelrt.runtime.Tensor
import org.junit.jupiter.api.Assumptions.assumeTrue
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class MlxRuntimeTest {
    @Test
    fun `it is for a Mac with Apple silicon and says so anywhere else`() {
        assertNull(MlxRuntime.unsupported("Mac OS X", "aarch64", "26.6.2"))
        assertNull(MlxRuntime.unsupported("Mac OS X", "aarch64", "14.0"))
        assertContains(assertNotNull(MlxRuntime.unsupported("Linux", "aarch64", "6.8")), "not on Linux")
        assertContains(assertNotNull(MlxRuntime.unsupported("Windows 11", "amd64", "10.0")), "not on Windows 11")
        assertContains(assertNotNull(MlxRuntime.unsupported("Mac OS X", "x86_64", "15.1")), "Intel Mac")
        assertContains(assertNotNull(MlxRuntime.unsupported("Mac OS X", "aarch64", "13.6")), "macOS 14 or later")
    }

    @Test
    fun `without its environment it says what installs it`() {
        assumeTrue(MlxRuntime.unsupported() == null)
        val empty = Files.createTempDirectory("no-mlx")
        try {
            val layout = ConverterLayout(empty.resolve("a"), empty.resolve("b"), empty.resolve("c"), empty)
            assertContains(assertNotNull(MlxRuntime.unavailable(layout)), "setupEnvs.sh llm2mlx")
            assertFailsWith<NativeRuntimeException> { MlxRuntime.default(layout) }
        } finally {
            empty.toFile().deleteRecursively()
        }
    }

    @Test
    fun `what it runs on is known`() {
        val device = runtime().device
        assertTrue(device.architecture.startsWith("applegpu_"), "$device")
        assertTrue(device.chip.startsWith("Apple"), "$device")
        // An M5 has both, an M1 neither; nothing has the first without the second
        assertTrue(device.bfloat16 || !device.neuralAccelerators, "$device")
    }

    @Test
    fun `every text on one open model is answered as by the original`() {
        for (kind in KINDS) {
            val (pte, texts) = made(kind)
            runtime().load(pte).use { model ->
                // The second text, and the first again: what was read before must not be seen
                for (text in listOf(texts[0], texts[1], texts[0])) {
                    close(kind, text.logits[29], model.read(text.ids.copyOfRange(0, 30), 0))
                    for (i in 30 until 40) close(kind, text.logits[i], model.read(longArrayOf(text.ids[i]), i))
                }
            }
        }
    }

    @Test
    fun `a text goes on from an earlier position, and not from one not read yet`() {
        val (pte, texts) = made("llama")
        runtime().load(pte).use { model ->
            val (one, two) = texts
            model.read(two.ids.copyOfRange(0, 8) + one.ids.copyOfRange(0, 8), 0)
            // From 8 on it is the second text after all
            close("llama", two.logits[39], model.read(two.ids.copyOfRange(8, 40), 8))
            assertContains(assertFailsWith<NativeRuntimeException> { model.read(longArrayOf(1), 50) }.message!!, "read up to 40")
            close("llama", one.logits[39], model.read(one.ids, 0))
        }
    }

    @Test
    fun `it keeps as many tokens as it was opened for`() {
        val (pte, texts) = made("llama")
        runtime().load(pte).use { assertEquals(128, it.capacity) }
        runtime().load(pte, 32).use { model ->
            assertEquals(32, model.capacity)
            model.read(texts[0].ids.copyOfRange(0, 32), 0)
            assertContains(assertFailsWith<NativeRuntimeException> { model.read(longArrayOf(1), 32) }.message!!, "it keeps 32 tokens, not 33")
            close("llama", texts[1].logits[31], model.read(texts[1].ids.copyOfRange(0, 32), 0))
        }
        // More than it was made for: the keys and values are not in the program
        runtime().load(pte, 400).use { model ->
            assertEquals(400, model.capacity)
            assertContains(assertFailsWith<NativeRuntimeException> { model.read(LongArray(129), 0) }.message!!, "it reads 128 tokens at once, not 129")
        }
    }

    @Test
    fun `two open models don't see each other's text`() {
        val (pte, texts) = made("qwen3")
        runtime().load(pte).use { a ->
            runtime().load(pte).use { b ->
                a.read(texts[0].ids.copyOfRange(0, 39), 0)
                b.read(texts[1].ids.copyOfRange(0, 39), 0)
                close("qwen3", texts[0].logits[39], a.read(longArrayOf(texts[0].ids[39]), 39))
                close("qwen3", texts[1].logits[39], b.read(longArrayOf(texts[1].ids[39]), 39))
            }
        }
    }

    @Test
    fun `a program for the CPU is refused`() {
        runtime()
        assumeTrue(Files.isExecutable(layout.pteEnv.python), "no pt2Topte environment to make one with")
        assertContains(assertFailsWith<NativeRuntimeException> { runtime().load(BoundedWeightsTest.linear.first) }.message!!, "was not made for MLX")
    }

    private class Text(val ids: LongArray, val logits: List<FloatArray>)

    private fun Model.read(ids: LongArray, at: Int): FloatArray =
        Tensor.of(ids, 1, ids.size.toLong()).use { x ->
            Tensor.of(LongArray(ids.size) { at + it.toLong() }, ids.size.toLong()).use { p -> forward(x, p).single().use { it.toFloatArray() } }
        }

    private fun close(kind: String, expected: FloatArray, actual: FloatArray) {
        var dot = 0.0; var a = 0.0; var b = 0.0
        for (i in expected.indices) { dot += expected[i] * actual[i]; a += expected[i] * expected[i]; b += actual[i] * actual[i] }
        assertTrue(dot / sqrt(a * b) > 0.995, "$kind: cosine ${dot / sqrt(a * b)}")
    }

    private companion object {
        val KINDS = listOf("llama", "gemma", "qwen3")
        val layout: ConverterLayout by lazy { ConverterLayout.discover() }
        private val folder: Path by lazy { Files.createTempDirectory("mlx-test").also { Runtime.getRuntime().addShutdownHook(Thread { it.toFile().deleteRecursively() }) } }
        private val programs = ConcurrentHashMap<String, Pair<Path, List<Text>>>()

        fun runtime(): MlxRuntime {
            val why = MlxRuntime.unavailable(layout)
            assumeTrue(why == null, why)
            return MlxRuntime.default(layout)
        }

        fun made(kind: String): Pair<Path, List<Text>> = programs.computeIfAbsent(kind) {
            runtime()
            val done = ProcessBuilder(layout.mlxEnv.python.toString(), layout.root!!.resolve("tests/tiny_mlx.py").toString(), kind, folder.toString())
                .redirectErrorStream(true).start().let { p -> p.inputStream.bufferedReader().readText().also { said -> check(p.waitFor() == 0) { said.takeLast(3000) } } }
            check(Files.isRegularFile(folder.resolve("$kind.pte"))) { done }
            val texts = (Json.parse(Files.readString(folder.resolve("$kind.json"))) as List<*>).map { t ->
                val text = t as Map<*, *>
                Text((text["ids"] as List<*>).map { (it as Number).toLong() }.toLongArray(),
                    (text["logits"] as List<*>).map { row -> (row as List<*>).map { (it as Number).toFloat() }.toFloatArray() })
            }
            folder.resolve("$kind.pte") to texts
        }
    }
}
