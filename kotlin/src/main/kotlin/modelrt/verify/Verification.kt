package modelrt.verify

import modelrt.plan.InputPlan
import modelrt.plan.Tolerance
import modelrt.runtime.DType
import modelrt.runtime.RuntimeModel
import modelrt.runtime.Tensor
import kotlin.math.abs

/** How a converted model answered next to its source: [passed], else the [reason]; [steps] say what was compared */
public data class Verification(val passed: Boolean, val reason: String?, val steps: List<String>, val maxDiff: Double?) {
    override fun toString(): String = if (passed) "passed: ${steps.joinToString("; ")}" else "failed: $reason"
}

/**
 * The check of a conversion: [candidate] and its [reference] (the source on ONNX Runtime or PyTorch) get the same
 * inputs, made from the plan's [inputs], and every output must agree within the [tolerance]. Inputs go to the
 * candidate by name when it has the source's names, else in the source's order. A detector's rows may come in another
 * order ([Detections]).
 *
 * Some models magnify the last digits of their sums until the source doesn't agree with itself to the tolerance. When
 * a candidate misses it by little, the source is run a second way ([again]), and the limit becomes twice what the two
 * runs of the source differ by, up to [MOST] times the tolerance: past that it is the conversion, not the rounding.
 */
public object Verifier {
    public fun compare(reference: RuntimeModel, candidate: RuntimeModel, inputs: List<InputPlan>, tolerance: Tolerance, again: (() -> RuntimeModel)? = null): Verification {
        val steps = ArrayList<String>()
        val declared = try {
            candidate.inputs
        } catch (e: Exception) {
            return failed("it can't say its inputs: ${e.message}", steps)
        }
        if (declared.size != inputs.size) return failed("it takes ${declared.size} inputs, its source ${inputs.size}", steps)
        val names = inputs.map { it.name }
        val byName = declared.all { it.name in names }
        // The plan of each candidate input, in the candidate's order, with the shape the candidate declares
        val order = declared.mapIndexed { i, spec -> if (byName) names.indexOf(spec.name) else i }
        val tensors = ArrayList<Tensor>()
        try {
            inputs.forEachIndexed { i, plan ->
                val spec = declared[order.indexOf(i)]
                val shaped = spec.shape?.takeIf { it != plan.shape }?.let { plan.copy(shape = it) } ?: plan
                tensors += shaped.sample(spec.dtype?.takeIf { it == DType.FLOAT32 || it == DType.INT64 || it == DType.INT32 })
            }
            val shapes = tensors.map { it.shape.toList() }
            val ours = try {
                candidate.forward(*order.map { tensors[it] }.toTypedArray())
            } catch (e: Exception) {
                return failed("it failed on its inputs $shapes: ${e.message}", steps)
            }
            val theirs = try {
                reference.forward(*tensors.toTypedArray())
            } catch (e: Exception) {
                ours.forEach { it.close() }
                return failed("${reference.runtime} couldn't run its source on the same inputs: ${e.message}", steps)
            }
            try {
                val before = steps.toList()
                val checked = outputs(ours, theirs, candidate.runtime, reference.runtime, shapes, tolerance, steps)
                if (checked.passed || again == null) return checked
                fun within(answers: List<Tensor>, times: Double, why: String = tolerance.why) =
                    outputs(answers, theirs, candidate.runtime, reference.runtime, shapes, tolerance.times(times, why), before.toMutableList())
                if (!within(ours, MOST).passed) return checked
                val own = try {
                    again().use { it.forward(*tensors.toTypedArray()) }
                } catch (e: Exception) {
                    return checked
                }
                try {
                    val noise = NOISE.firstOrNull { within(own, it).passed } ?: return checked
                    if (2 * noise <= 1) return checked
                    val wider = within(ours, 2 * noise, "${tolerance.why}; ${2 * noise} times the usual limit, as ${reference.runtime} differs from itself by $noise times it with its optimizations off")
                    return if (wider.passed) wider else checked
                } finally {
                    own.forEach { it.close() }
                }
            } finally {
                ours.forEach { it.close() }
                theirs.forEach { it.close() }
            }
        } finally {
            tensors.forEach { it.close() }
        }
    }

    /**
     * The check of a compiled model that has nothing to be compared with (a .pte given as it is): it must take the
     * rules' [inputs] and answer finite numbers.
     */
    public fun runs(candidate: RuntimeModel, inputs: List<InputPlan>): Verification {
        val steps = ArrayList<String>()
        val tensors = inputs.map { it.sample(candidate.inputs.firstOrNull { s -> s.name == it.name }?.dtype?.takeIf { d -> d == DType.FLOAT32 || d == DType.INT64 || d == DType.INT32 }) }
        try {
            val shapes = tensors.map { it.shape.toList() }
            val out = try {
                candidate.forward(*tensors.toTypedArray())
            } catch (e: Exception) {
                return failed("it failed on its own inputs $shapes: ${e.message}", steps)
            }
            try {
                if (out.isEmpty()) return failed("it answers nothing", steps)
                out.forEachIndexed { i, t -> if (floats(t).any { !it.isFinite() }) return failed("its output $i holds NaN or infinite numbers", steps) }
                steps += "${candidate.runtime} runs on $shapes, ${out.size} finite output${if (out.size == 1) "" else "s"} (nothing to compare it with)"
                return Verification(true, null, steps, null)
            } finally {
                out.forEach { it.close() }
            }
        } finally {
            tensors.forEach { it.close() }
        }
    }

    private fun outputs(
        ours: List<Tensor>, theirs: List<Tensor>, runtime: String, reference: String, shapes: List<List<Long>>,
        tolerance: Tolerance, steps: MutableList<String>,
    ): Verification {
        if (ours.isEmpty()) return failed("it answers nothing", steps)
        if (ours.size != theirs.size) steps += "it gives ${ours.size} outputs, $reference ${theirs.size}; the first ${minOf(ours.size, theirs.size)} are compared"
        var worst = 0.0
        val shape = ours.map { it.shape.toList() }
        // Outputs already found to be the same detections in another order
        val matched = HashSet<Int>()
        outputs@ for (i in 0 until minOf(ours.size, theirs.size)) {
            if (i in matched) continue
            val a = floats(ours[i])
            val b = floats(theirs[i])
            if (a.size != b.size) return failed("its output $i has ${a.size} numbers (${ours[i].shape.toList()}), $reference's ${b.size} (${theirs[i].shape.toList()})", steps)
            if (a.any { !it.isFinite() }) return failed("its output $i holds NaN or infinite numbers", steps)
            val scale = if (tolerance.scaled) b.maxOfOrNull { abs(it.toDouble()) }?.coerceAtLeast(tolerance.floor) ?: 1.0 else 1.0
            var max = 0.0
            for (j in a.indices) {
                val diff = abs(a[j].toDouble() - b[j].toDouble())
                max = maxOf(max, diff)
                if (diff > tolerance.atol * scale + tolerance.rtol * abs(b[j].toDouble())) {
                    val found = if (shape != theirs.map { it.shape.toList() }) null else Detections.around(i, shape).firstNotNullOfOrNull { group ->
                        Detections.compare(group.map { Detections.Output(shape[it], floats(ours[it]), floats(theirs[it])) }, tolerance)?.let { group to it }
                    }
                    if (found != null) {
                        val (group, same) = found
                        val cut = if (same.cut == 0) "" else "; ${same.cut} at the end of the list, where it is cut, are others"
                        steps += "$runtime finds the same ${shape[i][1]} detections as $reference on $shapes, ${same.moved} of them in another place$cut ($tolerance)"
                        matched += group
                        continue@outputs
                    }
                    return failed("its output $i at $j is ${a[j]}, $reference's ${b[j]}: off by ${"%.3g".format(diff)}, above ${tolerance}", steps)
                }
            }
            worst = maxOf(worst, max)
        }
        val inPlace = minOf(ours.size, theirs.size) - matched.size
        if (inPlace == 0) return Verification(true, null, steps, null)
        steps += "$runtime matches $reference on $shapes: $inPlace output${if (inPlace == 1) "" else "s"}, max diff ${"%.2e".format(worst)} (${tolerance.why})"
        return Verification(true, null, steps, worst)
    }

    /** How many times the tolerance a limit may grow to, and the steps the source's own difference is measured in */
    private const val MOST = 10.0
    private val NOISE = listOf(0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)

    private fun Tolerance.times(times: Double, why: String) = copy(atol = atol * times, rtol = rtol * times, why = why)

    private fun failed(reason: String, steps: List<String>) = Verification(false, reason, steps, null)
}
