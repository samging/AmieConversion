package amie.cli

import amie.Amie
import amie.convert.PteBackend
import amie.runtime.DType
import amie.runtime.Model
import amie.runtime.Tensor
import java.nio.file.Path
import kotlin.system.exitProcess

private const val USAGE = """usage:
  amie run <model.pte> [weights.ptd ...]                       run forward on inputs filled with 0.5
  amie onnx <model.onnx> [--shape 1,3,224,224] [--portable]   convert (cached) and run
  amie program <model.pt2> [--portable]                        convert an ExportedProgram (cached) and run
  amie pte <model.onnx|model.pt2> [--shape ...] [--portable]   convert (cached) and print the .pte/.ptd paths
  amie coreml <model.onnx|model.pt2> <out.mlpackage> [--shape ...]"""

fun main(args: Array<String>) {
    if (args.size < 2) fail(USAGE)
    val shape = option(args, "--shape")?.split(",")?.map { it.trim().toLong() }?.toLongArray()
    val backend = if ("--portable" in args) PteBackend.PORTABLE else PteBackend.XNNPACK
    val positional = positional(args)
    val source = Path.of(positional.getOrElse(1) { fail(USAGE) })
    val amie = Amie()

    when (positional[0]) {
        "run" -> amie.loadPte(source, positional.drop(2).map(Path::of)).use { runOnce(amie, it) }
        "onnx" -> amie.loadOnnx(source, shape, backend).use { runOnce(amie, it) }
        "program" -> amie.loadProgram(source, backend).use { runOnce(amie, it) }
        "pte" -> {
            val files = if (isOnnx(source)) amie.pteFromOnnx(source, shape, backend) else amie.pteFromProgram(source, backend)
            println(files.pte)
            files.ptd.forEach(::println)
        }
        "coreml" -> {
            val output = Path.of(positional.getOrElse(2) { fail(USAGE) })
            println(if (isOnnx(source)) amie.coreMLFromOnnx(source, output, shape) else amie.coreMLFromProgram(source, output))
        }
        else -> fail(USAGE)
    }
}

private fun runOnce(amie: Amie, model: Model) {
    val signature = model.signature()
    println("runtime: ExecuTorch ${amie.runtime.version}, methods ${model.methods}")
    val inputs = signature.inputs.mapIndexed { i, spec ->
        require(spec.isTensor && spec.dtype == DType.FLOAT32) { "input $i is not a float32 tensor; the CLI only feeds float32" }
        Tensor.full(0.5f, *spec.shape!!.toLongArray()).also { println("input $i: float32 ${spec.shape}") }
    }
    try {
        val start = System.nanoTime()
        val outputs = model.run("forward", inputs)
        val micros = (System.nanoTime() - start) / 1000
        outputs.forEachIndexed { i, out ->
            val values = if (out.dtype == DType.FLOAT32) out.toFloatArray().take(5).toString() else "(${out.dtype})"
            println("output $i: ${out.dtype} ${out.shape.toList()} $values")
            out.close()
        }
        println("forward: $micros µs")
    } finally {
        inputs.forEach { it.close() }
    }
}

private fun isOnnx(path: Path) = path.fileName.toString().endsWith(".onnx")

private fun option(args: Array<String>, name: String): String? =
    args.indexOf(name).takeIf { it >= 0 }?.let { args.getOrNull(it + 1) ?: fail("$name needs a value") }

private fun positional(args: Array<String>): List<String> {
    val result = mutableListOf<String>()
    var i = 0
    while (i < args.size) {
        when (args[i]) {
            "--shape" -> i += 2
            "--portable" -> i += 1
            else -> result += args[i++]
        }
    }
    return result
}

private fun fail(message: String): Nothing {
    System.err.println(message)
    exitProcess(2)
}
