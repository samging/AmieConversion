package modelrt.plan

import modelrt.digest.ModelDigest

/** Whether a model can go to a [Target], and why */
public sealed interface Route {
    public val target: Target

    /** It can: [steps] are the conversions, in order */
    public data class Open(override val target: Target, val steps: List<String>) : Route

    /** It can't: [reasons] say why, from its digest, the runtimes here or an earlier failed conversion */
    public data class Closed(override val target: Target, val reasons: List<String>) : Route

    public val open: Boolean get() = this is Open
}

/**
 * Where a model can go, decided from its [digest] by the [Rules]: one [Route] per target. The caller picks with a
 * `when`:
 * ```
 * when (val route = plan.route(Target.PTE)) {
 *     is Route.Open -> pipeline.pteFromOnnx(onnx, plan.shapes)
 *     is Route.Closed -> runOnOnnxRuntime(route.reasons)
 * }
 * ```
 */
public class ModelPlan internal constructor(
    public val digest: ModelDigest,
    public val shapes: Shapes,
    /** The inputs every conversion of it takes; null when none can be chosen ([inputsProblem] says why) */
    public val inputs: List<InputPlan>?,
    public val inputsProblem: String?,
    private val decide: (Target) -> Route,
) {
    private val routes = java.util.concurrent.ConcurrentHashMap<Target, Route>()

    /** The route to [target], decided the first time it is asked: a runtime is looked for only for a target asked about */
    public fun route(target: Target): Route = routes.computeIfAbsent(target, decide)

    /** The first of [preferred] it can go to, null when none */
    public fun best(vararg preferred: Target): Route.Open? = preferred.firstNotNullOfOrNull { route(it) as? Route.Open }

    override fun toString(): String = "$digest\n" + Target.entries.joinToString("\n") { t ->
        when (val r = route(t)) {
            is Route.Open -> "  $t: ${r.steps.joinToString(" -> ")}"
            is Route.Closed -> "  $t: no, ${r.reasons.joinToString("; ")}"
        }
    }
}
