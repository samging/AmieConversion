package modelrt.runtime

import modelrt.digest.TensorDigest
import modelrt.python.Json
import modelrt.python.list
import modelrt.python.str
import java.nio.file.Files
import java.nio.file.Path
import java.util.zip.ZipFile

/**
 * The inputs and outputs a conversion recorded (amieconv's `model_meta.json`): in an AOTInductor package and an
 * ExportedProgram, and beside a `.pte` as `<name>.meta.json`, since a .pte has no names of its own. AOTI4onnx's own
 * `{"input_shape", "output_shape", "dtype"}` (one input, one output) is read too.
 */
internal class ModelMeta(val inputs: List<TensorSpec>, val outputs: List<TensorSpec>) {
    companion object {
        const val NAME = "model_meta.json"

        fun beside(pte: Path): ModelMeta? {
            val file = pte.resolveSibling(pte.fileName.toString().substringBeforeLast('.') + ".meta.json")
            return if (Files.isRegularFile(file)) runCatching { parse(Files.readString(file)) }.getOrNull() else null
        }

        fun inZip(pt2: Path): ModelMeta? = try {
            ZipFile(pt2.toFile()).use { zip ->
                val entry = zip.entries().asSequence().firstOrNull { it.name == NAME || it.name.endsWith("/$NAME") } ?: return null
                parse(zip.getInputStream(entry).use { String(it.readAllBytes()) })
            }
        } catch (e: java.io.IOException) {
            null
        }

        @Suppress("UNCHECKED_CAST")
        fun parse(text: String): ModelMeta? {
            val json = Json.parse(text) as? Map<String, Any?> ?: return null
            fun specs(key: String, legacy: String): List<TensorSpec> =
                json.list(key)?.map { t ->
                    t as Map<String, Any?>
                    TensorSpec(t.str("name") ?: legacy, TensorDigest.DTYPES[t.str("dtype")], (t["shape"] as? List<Number>)?.map { it.toLong() })
                } ?: (json["${legacy}_shape"] as? List<Number>)?.let { s ->
                    listOf(TensorSpec(legacy, TensorDigest.DTYPES[json.str("dtype")] ?: DType.FLOAT32, s.map { it.toLong() }))
                } ?: emptyList()
            return ModelMeta(specs("inputs", "input"), specs("outputs", "output"))
        }
    }
}
