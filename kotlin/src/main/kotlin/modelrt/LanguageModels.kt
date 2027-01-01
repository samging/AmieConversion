package modelrt

import modelrt.convert.ConversionException
import modelrt.convert.ConverterLayout
import modelrt.convert.PythonEnv
import modelrt.verify.Verification
import java.nio.file.Files
import java.nio.file.Path
import java.time.Duration
import kotlin.math.sqrt

/** A language model's weights as downloaded: the snapshot's folder and the commit it is */
public data class LlmSource(val repo: String, val path: Path, val revision: String)

/** A .gguf unpacked: the [source] an export takes, the architecture its header names, its parameters and how most of them are kept ("Q8_0") */
public data class GgufSource(val source: LlmSource, val architecture: String, val parameters: Long, val quantization: String)

/**
 * A language model as an ExecuTorch program: `forward(input_ids [1, n], cache_position [n])`, [maxSeqLen] tokens kept.
 * A [fast] one uses ExecuTorch's LLM kernels (custom_sdpa, update_cache) and int8 embeddings: the runtime has them
 */
public data class LlmProgram(val pte: Path, val ptd: List<Path>, val maxSeqLen: Int, val qlinear: String, val seconds: Double)

/** The original model's answer to a text: its token ids and the logits after the last of them, in float32 */
public data class LlmReference(val ids: LongArray, val logits: FloatArray)

/** What a model of two halves (T5) wrote of a text: the [ids] it read, the tokens [written] so far and the logits after the last of them */
public data class PairReference(val ids: LongArray, val written: LongArray, val logits: FloatArray)

/**
 * Causal language models from their Hugging Face weights to ExecuTorch, in llm2pte's environment ([amieconv.llm]):
 * [download], [export], and the [check] of a program against [reference]. An ONNX Runtime GenAI build can't take the
 * ONNX route (its operators are ONNX Runtime's own); the weights it was built from can take this one.
 */
public class LanguageModels(private val layout: ConverterLayout) {
    /** [repo]'s weights, config and tokenizer, at [revision] (its newest when null); HF_TOKEN for a gated repo */
    public fun download(repo: String, revision: String? = null): LlmSource {
        @Suppress("UNCHECKED_CAST")
        val r = weightsEnv().worker.call("amieconv.llm", "download", mapOf("repo" to repo, "revision" to revision), Duration.ofHours(3)) as Map<String, Any?>
        return LlmSource(repo, Path.of(r["path"] as String), r["revision"] as String)
    }

    /** [source] as [output] (a .pte, weights beside it when the export writes them apart), with [maxSeqLen] tokens of cache */
    public fun export(source: LlmSource, output: Path, maxSeqLen: Int = 1024, qlinear: String? = "8da4w", fast: Boolean = true): LlmProgram {
        requireEnv()
        output.toAbsolutePath().parent?.let { Files.createDirectories(it) }
        @Suppress("UNCHECKED_CAST")
        val r = layout.llmEnv.worker.call(
            "amieconv.llm", "export",
            mapOf("source" to source.path, "output" to output, "max_seq_len" to maxSeqLen, "qlinear" to qlinear, "fast" to fast), Duration.ofHours(2),
        ) as Map<String, Any?>
        if (!Files.isRegularFile(output)) throw ConversionException("llm2pte finished but wrote nothing at $output")
        return LlmProgram(output, (r["ptd"] as List<*>).map { Path.of(it as String) }, (r["max_seq_len"] as Number).toInt(), r["qlinear"] as String, (r["seconds"] as Number).toDouble())
    }

    /**
     * [gguf] (llama.cpp's file) as the source [export] and [reference] take: its config, tokenizer and weights written to
     * [folder], which is the caller's to delete. Refused (ConversionException) for an architecture or a tokenizer not known
     */
    public fun unpack(gguf: Path, folder: Path): GgufSource {
        @Suppress("UNCHECKED_CAST")
        val r = weightsEnv().worker.call("amieconv.llm", "unpack", mapOf("source" to gguf, "folder" to folder), Duration.ofMinutes(30)) as Map<String, Any?>
        return GgufSource(LlmSource(gguf.fileName.toString(), Path.of(r["path"] as String), "-"), r["architecture"] as String, (r["parameters"] as Number).toLong(), r["quantization"] as String)
    }

    /** The kind of [gguf], a projector (the "mmproj" beside a GGUF that reads pictures), and whether [unpackPictures] reads it */
    public fun projector(gguf: Path): Pair<String, Boolean> {
        @Suppress("UNCHECKED_CAST")
        val r = weightsEnv().worker.call("amieconv.pictures", "projector", mapOf("source" to gguf), Duration.ofMinutes(5)) as Map<String, Any?>
        return r["kind"] as String to (r["read"] as Boolean)
    }

    /** [gguf] and its [projector] as one source that reads pictures, for [exportPictures] and [referencePictures], in [folder] */
    public fun unpackPictures(gguf: Path, projector: Path, folder: Path): GgufSource {
        requireEnv()
        @Suppress("UNCHECKED_CAST")
        val r = layout.llmEnv.worker.call("amieconv.llm", "unpack_pictures", mapOf("source" to gguf, "projector" to projector, "folder" to folder), Duration.ofMinutes(30)) as Map<String, Any?>
        return GgufSource(LlmSource(gguf.fileName.toString(), Path.of(r["path"] as String), "-"), r["architecture"] as String, (r["parameters"] as Number).toLong(), r["quantization"] as String)
    }

    /**
     * [source] as [output], a .pte of three methods: `vision_encoder(pixels [1, 3, side, side])`, `token_embedding(ids [1, n])` and
     * `text_decoder(embeddings [1, n, width], positions [n])`, with [maxSeqLen] tokens of cache
     */
    public fun exportPictures(source: LlmSource, output: Path, maxSeqLen: Int, qlinear: String = "8da8w"): LlmProgram {
        requireEnv()
        output.toAbsolutePath().parent?.let { Files.createDirectories(it) }
        @Suppress("UNCHECKED_CAST")
        val r = layout.llmEnv.worker.call(
            "amieconv.llm", "export_pictures", mapOf("source" to source.path, "output" to output, "max_seq_len" to maxSeqLen, "qlinear" to qlinear), Duration.ofHours(2),
        ) as Map<String, Any?>
        if (!Files.isRegularFile(output)) throw ConversionException("llm2pte finished but wrote nothing at $output")
        return LlmProgram(output, emptyList(), maxSeqLen, qlinear, (r["seconds"] as Number).toDouble())
    }

    /** The original on one tile, whose numbers it writes to [pixels] (float32, 3 x side x side), and [text] about it */
    public fun referencePictures(source: LlmSource, text: String, pixels: Path): LlmReference {
        requireEnv()
        @Suppress("UNCHECKED_CAST")
        val r = layout.llmEnv.worker.call("amieconv.llm", "reference_pictures", mapOf("source" to source.path, "text" to text, "pixels" to pixels), Duration.ofMinutes(30)) as Map<String, Any?>
        return LlmReference((r["ids"] as List<*>).map { (it as Number).toLong() }.toLongArray(), (r["logits"] as List<*>).map { (it as Number).toFloat() }.toFloatArray())
    }

    /**
     * [source], a T5 that [unpack] made, as [output], a .pte of two methods: `text_encoder(ids [1, n])`, which reads a text, and
     * `text_decoder(id [1, 1], what was read [1, n, width], position [1])`, which writes the next token, [maxSeqLen] at most
     */
    public fun exportPair(source: LlmSource, output: Path, maxSeqLen: Int, qlinear: String = "8da8w"): LlmProgram {
        requireEnv()
        output.toAbsolutePath().parent?.let { Files.createDirectories(it) }
        @Suppress("UNCHECKED_CAST")
        val r = layout.llmEnv.worker.call(
            "amieconv.llm", "export_pair", mapOf("source" to source.path, "output" to output, "max_seq_len" to maxSeqLen, "qlinear" to qlinear), Duration.ofHours(2),
        ) as Map<String, Any?>
        if (!Files.isRegularFile(output)) throw ConversionException("llm2pte finished but wrote nothing at $output")
        return LlmProgram(output, (r["ptd"] as List<*>).map { Path.of(it as String) }, maxSeqLen, qlinear, (r["seconds"] as Number).toDouble())
    }

    /** What the original of [exportPair]'s program writes of a text, in float32 */
    public fun referencePair(source: LlmSource): PairReference {
        requireEnv()
        @Suppress("UNCHECKED_CAST")
        val r = layout.llmEnv.worker.call("amieconv.llm", "reference_pair", mapOf("source" to source.path), Duration.ofMinutes(30)) as Map<String, Any?>
        fun ids(name: String) = (r[name] as List<*>).map { (it as Number).toLong() }.toLongArray()
        return PairReference(ids("ids"), ids("written"), (r["logits"] as List<*>).map { (it as Number).toFloat() }.toFloatArray())
    }

    /** [source] as [output], the ExportedProgram (.pt2) a .pte is lowered from ([lower]), with [maxSeqLen] tokens of cache; the seconds it took */
    public fun exportProgram(source: LlmSource, output: Path, maxSeqLen: Int = 1024, qlinear: String? = "8da8w"): Double {
        requireEnv()
        require(output.toString().endsWith(".pt2")) { "$output is no .pt2" }
        @Suppress("UNCHECKED_CAST")
        val r = layout.llmEnv.worker.call(
            "amieconv.llm", "export",
            mapOf("source" to source.path, "output" to output, "max_seq_len" to maxSeqLen, "qlinear" to qlinear), Duration.ofHours(2),
        ) as Map<String, Any?>
        if (!Files.isRegularFile(output)) throw ConversionException("llm2pte finished but wrote nothing at $output")
        return (r["seconds"] as Number).toDouble()
    }

    /**
     * [source] as [output], an ExportedProgram (.pt2) of standard operators alone, in float32, which CoreML and AOTInductor take
     * ([modelrt.convert.Converters]): `forward(input_ids [1, tokens], position_ids [1, tokens])`, the logits after the last token.
     * It keeps nothing between runs: a text shorter than [tokens] is filled up, its last token the one of the highest position
     */
    public fun exportPlain(source: LlmSource, output: Path, tokens: Int): Double {
        requireEnv()
        require(output.toString().endsWith(".pt2")) { "$output is no .pt2" }
        output.toAbsolutePath().parent?.let { Files.createDirectories(it) }
        @Suppress("UNCHECKED_CAST")
        val r = layout.llmEnv.worker.call("amieconv.llm", "export_plain", mapOf("source" to source.path, "output" to output, "tokens" to tokens), Duration.ofHours(2)) as Map<String, Any?>
        if (!Files.isRegularFile(output)) throw ConversionException("llm2pte finished but wrote nothing at $output")
        return (r["seconds"] as Number).toDouble()
    }

    /**
     * [source] as [output], a .pte for the GPU of a Mac with Apple silicon, which [modelrt.runtime.MlxRuntime] runs: `forward(input_ids [1, n],
     * cache_position [n])`, the scores after the last token. [qlinear] is "8w" or "4w", the bits of its matrices. It computes in
     * [dtype], "bf16" or "fp16"; a model whose values don't fit in float16 (a Gemma) in bf16 whatever is asked. [maxSeqLen] is what
     * it keeps when nobody says otherwise as it is opened
     */
    public fun exportMlx(source: LlmSource, output: Path, maxSeqLen: Int = 1024, qlinear: String = "8w", dtype: String = "bf16"): LlmProgram {
        if (!Files.isExecutable(layout.mlxEnv.python)) throw ConversionException("no llm2mlx environment at ${layout.mlxConverter}: setupEnvs.sh llm2mlx in AmieConversion makes it, on a Mac with Apple silicon")
        output.toAbsolutePath().parent?.let { Files.createDirectories(it) }
        @Suppress("UNCHECKED_CAST")
        val r = layout.mlxEnv.worker.call(
            "amieconv.mlx", "export", mapOf("source" to source.path, "output" to output, "max_seq_len" to maxSeqLen, "qlinear" to qlinear, "dtype" to dtype), Duration.ofHours(2),
        ) as Map<String, Any?>
        if (!Files.isRegularFile(output)) throw ConversionException("llm2mlx finished but wrote nothing at $output")
        return LlmProgram(output, emptyList(), maxSeqLen, qlinear, (r["seconds"] as Number).toDouble())
    }

    /** [program], a .pt2 of [exportProgram], as [output] (a .pte): the files written, the .pte first */
    public fun lower(program: Path, output: Path): List<Path> {
        requireEnv()
        @Suppress("UNCHECKED_CAST")
        val r = layout.llmEnv.worker.call("amieconv.llm", "lower", mapOf("source" to program, "output" to output), Duration.ofHours(2)) as Map<String, Any?>
        if (!Files.isRegularFile(output)) throw ConversionException("llm2pte finished but wrote nothing at $output")
        return listOf(output) + (r["ptd"] as List<*>).map { Path.of(it as String) }
    }

    /** The original model on [text], in float32 */
    public fun reference(source: LlmSource, text: String = CHECK_TEXT): LlmReference {
        @Suppress("UNCHECKED_CAST")
        val r = weightsEnv().worker.call("amieconv.llm", "reference", mapOf("source" to source.path, "text" to text), Duration.ofMinutes(30)) as Map<String, Any?>
        return LlmReference((r["ids"] as List<*>).map { (it as Number).toLong() }.toLongArray(), (r["logits"] as List<*>).map { (it as Number).toFloat() }.toFloatArray())
    }

    /**
     * The environment that reads weights: llm2pte, which has read every kind of GGUF there is support for, or llm2mlx for one who has
     * only that, whose later transformers reads the common ones the same
     */
    private fun weightsEnv(): PythonEnv {
        if (!Files.isExecutable(layout.llmEnv.python) && Files.isExecutable(layout.mlxEnv.python)) return layout.mlxEnv
        requireEnv()
        return layout.llmEnv
    }

    private fun requireEnv() {
        if (!Files.isExecutable(layout.llmEnv.venv.resolve("bin/python"))) throw ConversionException(
            "no llm2pte environment at ${layout.llmConverter}: ./setupEnvs.sh in AmieConversion makes it (optimum-executorch)")
    }

    public companion object {
        /** What the check asks: a sentence whose next word is not in doubt */
        public const val CHECK_TEXT: String = "The capital of France is"

        /** The program's logits point the same way as the original's (cosine), past this */
        public const val MIN_COSINE: Double = 0.95

        /** The program's next token is among the original's best this many */
        public const val TOP: Int = 5

        /**
         * Under this cosine the program's logits no longer point the original's way: it is broken (a wrong export),
         * not only less exact. Between this and [MIN_COSINE] it runs, less like the original
         */
        public const val MIN_WORKING_COSINE: Double = 0.80

        /**
         * Whether [program]'s logits after the reference's ids agree with [reference]'s: int4 weights move every logit
         * a little, so not number by number but by direction (cosine) and by the token it would say next
         */
        public fun check(program: FloatArray, reference: LlmReference): Verification {
            val m = measure(program, reference)
            if (m.broken != null) return Verification(false, m.broken, m.steps, null)
            return when {
                m.cosine < MIN_COSINE -> Verification(false, "its logits are at cosine %.4f to the original's, below $MIN_COSINE".format(m.cosine), m.steps, null)
                m.next !in m.best -> Verification(false, "its next token ${m.next} is not among the original's best $TOP (${m.best})", m.steps, null)
                else -> Verification(true, null, m.steps, 1 - m.cosine)
            }
        }

        /**
         * Whether [program] works at all: the original's vocabulary, finite logits, and its direction past
         * [MIN_WORKING_COSINE]. One that works but fails [check] answers, only less like the original (a small model
         * loses more to int4 weights): it is the model's loss, not a broken program
         */
        public fun works(program: FloatArray, reference: LlmReference): Verification {
            val m = measure(program, reference)
            if (m.broken != null) return Verification(false, m.broken, m.steps, null)
            if (m.cosine < MIN_WORKING_COSINE) return Verification(false,
                "its logits are at cosine %.4f to the original's, below $MIN_WORKING_COSINE: they no longer resemble the original's".format(m.cosine), m.steps, null)
            return Verification(true, null, m.steps, 1 - m.cosine)
        }

        private class Measure(val broken: String?, val cosine: Double, val next: Int, val best: List<Int>, val steps: List<String>)

        private fun measure(program: FloatArray, reference: LlmReference): Measure {
            val ref = reference.logits
            if (program.size != ref.size) return Measure("it answers ${program.size} logits, the original ${ref.size}", 0.0, -1, emptyList(), emptyList())
            if (program.any { !it.isFinite() }) return Measure("its logits hold NaN or infinite numbers", 0.0, -1, emptyList(), emptyList())
            var dot = 0.0; var a = 0.0; var b = 0.0
            for (i in ref.indices) { dot += program[i] * ref[i]; a += program[i] * program[i]; b += ref[i] * ref[i] }
            val cosine = dot / (sqrt(a) * sqrt(b))
            val next = program.indices.maxBy { program[it] }
            val best = ref.indices.sortedByDescending { ref[it] }.take(TOP)
            val step = "on ${reference.ids.size} tokens: cosine %.4f to the original's logits (at least $MIN_COSINE), next token $next, the original's best $TOP $best".format(cosine)
            return Measure(null, cosine, next, best, listOf(step))
        }
    }
}
