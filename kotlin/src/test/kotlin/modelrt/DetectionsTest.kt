package modelrt

import modelrt.plan.Fill
import modelrt.plan.InputPlan
import modelrt.plan.Tolerance
import modelrt.runtime.DType
import modelrt.runtime.RuntimeModel
import modelrt.runtime.Tensor
import modelrt.runtime.TensorSpec
import modelrt.verify.Verification
import modelrt.verify.Verifier
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** A detector's nearly tied rows may swap places; a detection that isn't the source's is still refused. */
class DetectionsTest {
    private val float32 = Tolerance(1e-4, 1e-3, true, "float32", 1.0)
    private val eightBit = Tolerance(5e-2, 5e-2, true, "8-bit", 1.0)

    private class Answers(private val outs: List<Pair<LongArray, FloatArray>>, override val runtime: String) : RuntimeModel {
        override val source: Path = Path.of("none")
        override val inputs = listOf(TensorSpec("x", DType.FLOAT32, listOf(1L)))
        override val outputs = emptyList<TensorSpec>()
        override fun forward(vararg inputs: Tensor) = outs.map { (shape, data) -> Tensor.of(data, *shape) }
        override fun close() = Unit
    }

    private fun check(ours: List<Pair<LongArray, FloatArray>>, theirs: List<Pair<LongArray, FloatArray>>, tolerance: Tolerance = float32): Verification =
        Verifier.compare(Answers(theirs, "onnxruntime"), Answers(ours, "executorch"), listOf(InputPlan("x", "float32", listOf(1L), Fill.PATTERN, null)), tolerance)

    // box, score, class
    private val rows = listOf(
        floatArrayOf(10f, 20f, 110f, 220f, 0.9f, 16f),
        floatArrayOf(300f, 40f, 420f, 90f, 0.50001f, 17f),
        floatArrayOf(5f, 400f, 60f, 480f, 0.5f, 62f),
    )

    private fun one(rows: List<FloatArray>) = listOf(longArrayOf(1, rows.size.toLong(), 6) to rows.reduce { a, b -> a + b })
    private fun two(rows: List<FloatArray>) = listOf(
        longArrayOf(1, rows.size.toLong(), 2) to rows.map { it.copyOfRange(4, 6) }.reduce { a, b -> a + b },
        longArrayOf(1, rows.size.toLong(), 4) to rows.map { it.copyOfRange(0, 4) }.reduce { a, b -> a + b },
    )

    private fun changed(row: Int, column: Int, value: Float) = rows.map { it.copyOf() }.also { it[row][column] = value }

    @Test
    fun `tied detections may swap places`() {
        val swapped = listOf(rows[0], rows[2], rows[1])
        for (layout in listOf(::one, ::two)) {
            val v = check(layout(swapped), layout(rows))
            assertTrue(v.passed, v.reason)
            assertTrue(v.steps.any { "2 of them in another place" in it }, v.toString())
        }
    }

    @Test
    fun `a wrong detection is refused wherever it is`() {
        for (tolerance in listOf(float32, eightBit)) {
            for (wrong in listOf(changed(1, 0, 360f), changed(1, 4, 0.7f), changed(1, 5, 18f))) {
                for (order in listOf(listOf(0, 1, 2), listOf(0, 2, 1))) {
                    val ours = order.map { wrong[it] }
                    if (order == listOf(0, 1, 2) && tolerance === eightBit) continue // in place, the plain check decides
                    assertFalse(check(one(ours), one(rows), tolerance).passed, "$order $tolerance")
                }
            }
        }
    }

    @Test
    fun `a box with another detection's score is refused`() {
        // Every box and every score is one of the source's, but not together
        val (scores, _) = two(rows)
        val (_, boxes) = two(listOf(rows[1], rows[0], rows[2]))
        assertFalse(check(listOf(scores, boxes), two(rows)).passed)
    }

    @Test
    fun `a detection given twice doesn't stand for a missing one`() {
        assertFalse(check(one(listOf(rows[0], rows[1], rows[1])), one(rows)).passed)
    }

    @Test
    fun `only the end of a list cut at its best may hold others`() {
        // 300 detections, best first; a tie at the cut keeps one or another
        val best = List(300) { floatArrayOf(it.toFloat(), 1f, it + 9f, 9f, 0.9f - it * 0.002f, (it % 80).toFloat()) }
        fun with(vararg rows: Int) = best.map { it.copyOf() }.also { l -> rows.forEach { l[it][0] += 500f } }
        val v = check(one(with(298, 299)), one(best))
        assertTrue(v.passed && v.steps.any { "2 at the end of the list" in it }, v.toString())
        assertFalse(check(one(with(0)), one(best)).passed, "the best detection")
        assertFalse(check(one(with(200)), one(best)).passed, "one in the middle")
        assertFalse(check(one(with(296, 297, 298, 299)), one(best)).passed, "more than one in a hundred")
        assertFalse(check(one(with(299).reversed()), one(best.reversed())).passed, "not sorted best first")
        assertFalse(check(two(with(299)), two(best)).passed, "a detector's queries aren't cut")
    }

    @Test
    fun `a merged model's detectors are each compared beside its other outputs`() {
        val swapped = listOf(rows[0], rows[2], rows[1])
        val label = longArrayOf(1, 4) to floatArrayOf(1f, 2f, 3f, 4f)
        val wrongLabel = longArrayOf(1, 4) to floatArrayOf(1f, 2f, 3f, 9f)
        for (layout in listOf(::one, ::two)) {
            assertTrue(check(layout(swapped) + label, layout(rows) + label).passed)
            assertTrue(check(listOf(label) + layout(swapped), listOf(label) + layout(rows)).passed)
            assertFalse(check(layout(swapped) + wrongLabel, layout(rows) + label).passed, "what is beside is still compared")
            // Two detectors, each in an order of its own
            val other = changed(0, 0, 12f)
            assertTrue(check(layout(swapped) + layout(other), layout(rows) + layout(other)).passed)
            assertTrue(check(layout(swapped) + layout(other.reversed()), layout(rows) + layout(other)).passed)
            assertFalse(check(layout(swapped) + layout(rows), layout(rows) + layout(other)).passed)
        }
    }

    @Test
    fun `the rows of what is no detector keep their order`() {
        val states = longArrayOf(1, 3, 8) to FloatArray(24) { it.toFloat() }
        val swapped = longArrayOf(1, 3, 8) to (FloatArray(8) { it + 8f } + FloatArray(8) { it.toFloat() } + FloatArray(8) { it + 16f })
        assertFalse(check(listOf(swapped), listOf(states)).passed)
    }

    @Test
    fun `the limit grows only with what the source differs from itself by`() {
        fun scores(vararg v: Float) = listOf(longArrayOf(1, 3) to v)
        fun check(ours: Float, again: Float?): Verification = Verifier.compare(
            Answers(scores(0.5f, 0.1f, 0f), "onnxruntime"), Answers(scores(0.5f + ours, 0.1f, 0f), "executorch"),
            listOf(InputPlan("x", "float32", listOf(1L), Fill.PATTERN, null)), float32,
            again?.let { { Answers(scores(0.5f + it, 0.1f, 0f), "onnxruntime") } },
        )
        // The limit at 0.5 is 0.0006
        assertTrue(check(0.0005f, null).passed)
        assertFalse(check(0.001f, null).passed)
        assertFalse(check(0.001f, 0f).passed, "a source that agrees with itself allows no more")
        val v = check(0.001f, 0.0008f)
        assertTrue(v.passed, v.reason)
        assertTrue(v.steps.any { "differs from itself" in it }, v.toString())
        // Never past ten times the limit, however much the source differs
        assertFalse(check(0.0065f, 0.0065f).passed)
    }
}
