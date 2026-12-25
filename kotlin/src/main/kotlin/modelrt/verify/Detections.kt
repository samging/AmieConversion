package modelrt.verify

import modelrt.plan.Tolerance
import kotlin.math.abs

/**
 * The outputs of a detector: one row per detection, in the order of their scores. Two detections whose scores are
 * nearly tied may come out swapped from another runtime, which is no error, so rows are compared as a set.
 *
 * A detection is matched whole (its box, scores and class, over every output), each to one of its own, within the same
 * tolerance as anything else; one wrong number in one row fails the check. The one exception is the end of a list cut
 * at its best N: a tie at the cut keeps one detection or another ([mayDiffer]). Only outputs that look like detections are
 * read so: a sequence's hidden states have rows too, and their order matters.
 */
internal object Detections {
    private const val MOST_ROWS = 2000

    /** One output as rows: [columns] numbers for each detection */
    class Output(val shape: List<Long>, val ours: FloatArray, val theirs: FloatArray)

    /** The same detections: [moved] of them in another place, [cut] kept by one and not the other at the list's end */
    class Same(val moved: Int, val cut: Int)

    /**
     * The outputs that may be read as one detector's with output [i] among them, by index: a merged model has others
     * beside it. Alone when its rows are whole; else every output of as many rows, or, when those are several
     * detectors', the neighbours of [i] with one set of boxes, the most first.
     */
    fun around(i: Int, shapes: List<List<Long>>): List<IntRange> {
        if (rows(listOf(shapes[i])) != null) return listOf(i..i)
        fun like(o: Int) = shapes[o].size in 2..3 && shapes[o].take(2) == shapes[i].take(2)
        var from = i
        var to = i
        while (from > 0 && like(from - 1)) from--
        while (to < shapes.lastIndex && like(to + 1)) to++
        if (rows(shapes.subList(from, to + 1)) != null) return listOf(from..to)
        return (from..i).flatMap { a -> (i..to).map { b -> a..b } }.filter { rows(shapes.subList(it.first, it.last + 1)) != null }.sortedByDescending { it.last - it.first }
    }

    /** Whether [outputs] are the same detections; null when they aren't */
    fun compare(outputs: List<Output>, tolerance: Tolerance): Same? {
        val rows = rows(outputs.map { it.shape }) ?: return null
        val columns = outputs.map { it.ours.size / rows }
        // Of a box, a score and a class in one row each has a scale of its own
        val limits = outputs.mapIndexed { o, out -> limits(out.theirs, rows, columns[o], tolerance) }

        fun same(a: Int, b: Int): Boolean = outputs.indices.all { o ->
            val width = columns[o]
            (0 until width).all { c ->
                val theirs = outputs[o].theirs[b * width + c].toDouble()
                abs(outputs[o].ours[a * width + c] - theirs) <= limits[o].of(c, theirs)
            }
        }

        val candidates = Array(rows) { a -> if (same(a, a)) intArrayOf(a) + (0 until rows).filter { it != a && same(a, it) } else (0 until rows).filter { same(a, it) }.toIntArray() }
        val spare = mayDiffer(outputs, rows)
        val tail = rows - rows / 20
        if (candidates.count { it.isEmpty() } > spare) return null
        // One to one: rows that are near-copies of each other can't share a match (augmenting paths)
        val takenBy = IntArray(rows) { -1 }
        val unmatched = (0 until rows).filterNot { place(it, candidates, takenBy, BooleanArray(rows)) }
        if (unmatched.size > spare || unmatched.any { it < tail } || (0 until tail).any { takenBy[it] < 0 }) return null
        return Same(takenBy.withIndex().count { (b, a) -> a >= 0 && a != b }, unmatched.size)
    }

    /**
     * How many of the last rows may be others: one in a hundred where the rows are sorted by score, best first, as a
     * list cut at its best N is; none elsewhere, where the last rows are as good as the first.
     */
    private fun mayDiffer(outputs: List<Output>, rows: Int): Int {
        val out = outputs.singleOrNull() ?: return 0
        val width = out.ours.size / rows
        fun sorted(values: FloatArray, c: Int) = values[c] > values[(rows - 1) * width + c] && (1 until rows).all { values[it * width + c] <= values[(it - 1) * width + c] }
        return if ((4 until width).any { sorted(out.ours, it) && sorted(out.theirs, it) }) rows / 100 else 0
    }

    private fun place(a: Int, candidates: Array<IntArray>, takenBy: IntArray, seen: BooleanArray): Boolean {
        for (b in candidates[a]) {
            if (seen[b]) continue
            seen[b] = true
            if (takenBy[b] < 0 || place(takenBy[b], candidates, takenBy, seen)) {
                takenBy[b] = a
                return true
            }
        }
        return false
    }

    /**
     * The number of detections when outputs of these [shapes] are a detector's: [1, rows, 6] with box, score and class in one, or
     * boxes [1, rows, 4] beside scores [1, rows, classes] and maybe classes [1, rows].
     */
    private fun rows(shapes: List<List<Long>>): Int? {
        if (shapes.isEmpty() || shapes.any { it.size !in 2..3 || it[0] != 1L }) return null
        val rows = shapes[0][1]
        if (rows !in 2..MOST_ROWS || shapes.any { it[1] != rows }) return null
        val detector = if (shapes.size == 1) shapes[0].size == 3 && shapes[0][2] == 6L else shapes.count { it.size == 3 && it[2] == 4L } == 1
        return if (detector) rows.toInt() else null
    }

    private class Limits(val tolerance: Tolerance, val scale: DoubleArray, val whole: BooleanArray) {
        fun of(column: Int, value: Double): Double {
            val limit = tolerance.atol * scale[column] + tolerance.rtol * abs(value)
            // A class is the same or another: 8-bit rounding is no reason to take 17 for 16
            return if (whole[column]) minOf(limit, 0.4) else limit
        }
    }

    private fun limits(theirs: FloatArray, rows: Int, columns: Int, tolerance: Tolerance): Limits {
        val scale = DoubleArray(columns) { c ->
            if (tolerance.scaled) (0 until rows).maxOf { abs(theirs[it * columns + c].toDouble()) }.coerceAtLeast(tolerance.floor) else 1.0
        }
        return Limits(tolerance, scale, BooleanArray(columns) { c -> (0 until rows).all { val v = theirs[it * columns + c]; v == Math.rint(v.toDouble()).toFloat() } })
    }
}
