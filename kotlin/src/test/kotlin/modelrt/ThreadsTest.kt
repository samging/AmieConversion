package modelrt

import modelrt.BoundedWeightsTest.Companion.layout
import modelrt.BoundedWeightsTest.Companion.linear
import modelrt.runtime.ExecuTorchRuntime
import modelrt.runtime.Model
import modelrt.runtime.Tensor
import java.nio.file.Files
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/** The CPU threads a program runs on: each model has its own number, though ExecuTorch has one pool for the process */
class ThreadsTest {
    private val runtime = ExecuTorchRuntime.default(layout.root)
    private val cores = Runtime.getRuntime().availableProcessors()

    private fun load(threads: Int? = null): Model = runtime.load(linear.first, linear.second, threads)
    private fun Model.answer(): FloatArray = Tensor.of(FloatArray(10) { it / 10f }, 1, 10).use { x -> forward(x).single().use { it.toFloatArray() } }
    private val expected: FloatArray by lazy { load(1).use { it.answer() } }

    @Test
    fun `any number of threads answers the same, to the bit`() {
        for (n in listOf(null, 1, 2, 3, cores)) load(n).use { assertContentEquals(expected, it.answer(), "$n threads") }
    }

    @Test
    fun `a model has the threads it was loaded with`() = load(1).use { one ->
        load(2).use { two ->
            repeat(3) { one.answer(); two.answer() }
            assertEquals(listOf(1, minOf(2, cores)), listOf(one.threads, two.threads))
        }
    }

    @Test
    fun `more threads than cores are all the cores`() = load(100_000).use { model ->
        assertEquals(cores, model.threads)
        assertContentEquals(expected, model.answer())
    }

    @Test
    fun `no threads are refused`() {
        for (n in listOf(0, -1)) assertTrue("1 thread or more, not $n" in assertFailsWith<IllegalArgumentException> { load(n) }.message!!)
    }

    @Test
    fun `without a number it is the fast cores and not all of a Mac's`() = load().use { model ->
        assertTrue(model.threads in 1..cores, "${model.threads} of $cores")
        fun said(key: String) = runCatching { ProcessBuilder("sysctl", "-n", key).start().inputReader().readText().trim() }.getOrDefault("")
        if (said("hw.perflevel1.name") == "Efficiency") said("hw.perflevel0.physicalcpu").toInt().let { fast -> assertTrue(model.threads <= fast + (fast + 1) / 2, "${model.threads} with $fast fast cores") }
    }

    @Test
    fun `the default is the same after other models had their own`() {
        val first = load().use { it.threads }
        load(1).use { it.answer() }
        load(cores).use { it.answer() }
        assertEquals(first, load().use { it.threads })
    }

    @Test
    fun `a bounded model has its threads too`() {
        val dir = Files.createTempDirectory("modelrt-threads")
        try {
            for (n in listOf(1, 2)) runtime.loadBounded(linear.first, dir.resolve("model.packed"), linear.second, n).use {
                assertEquals(minOf(n, cores), it.threads)
                assertContentEquals(expected, it.answer())
            }
        } finally {
            dir.toFile().deleteRecursively()
        }
    }

    @Test
    fun `models of other numbers load, run and close at once`() {
        val pool = Executors.newFixedThreadPool(8)
        try {
            val answers = (0 until 8).map { k -> pool.submit(Callable { List(20) { load(1 + (k + it) % 4).use { m -> List(5) { m.answer() } } }.flatten() }) }
            answers.forEach { all -> all.get(60, TimeUnit.SECONDS).forEach { assertContentEquals(expected, it) } }
        } finally {
            pool.shutdownNow()
        }
    }

    @Test
    fun `one model is asked by many threads while others change the pool`() = load(2).use { model ->
        val pool = Executors.newFixedThreadPool(6)
        try {
            val asked = List(4) { pool.submit(Callable { List(100) { model.answer() } }) }
            val others = List(2) { k -> pool.submit(Callable { repeat(40) { load(1 + 2 * k).use { m -> m.answer() } } }) }
            asked.forEach { all -> all.get(60, TimeUnit.SECONDS).forEach { assertContentEquals(expected, it) } }
            others.forEach { it.get(60, TimeUnit.SECONDS) }
        } finally {
            pool.shutdownNow()
        }
    }
}
