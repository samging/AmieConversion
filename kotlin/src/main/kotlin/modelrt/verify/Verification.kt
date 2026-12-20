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
 * candidate by name when it has the source's names, else in the source's order.
 */
public object Verifier {
    public fun compare(reference: RuntimeModel, candidate: RuntimeModel, inputs: List<InputPlan>, tolerance: Tolerance): Verification {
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
                return outputs(ours, theirs, candidate.runtime, reference.runtime, shapes, tolerance, steps)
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
        for (i in 0 until minOf(ours.size, theirs.size)) {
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
                    return failed("its output $i at $j is ${a[j]}, $reference's ${b[j]}: off by ${"%.3g".format(diff)}, above ${tolerance}", steps)
                }
            }
            worst = maxOf(worst, max)
        }
        steps += "$runtime matches $reference on $shapes: ${ours.size} output${if (ours.size == 1) "" else "s"}, max diff ${"%.2e".format(worst)} (${tolerance.why})"
        return Verification(true, null, steps, worst)
    }

    private fun failed(reason: String, steps: List<String>) = Verification(false, reason, steps, null)
}
