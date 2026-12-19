package modelrt.python

/**
 * The JSON of the worker protocol: maps, lists, strings, numbers, booleans and null. Numbers parse to Long when they
 * are whole, else Double.
 */
internal object Json {
    fun write(value: Any?): String = StringBuilder().also { write(value, it) }.toString()

    private fun write(value: Any?, out: StringBuilder) {
        when (value) {
            null -> out.append("null")
            is String -> string(value, out)
            is Boolean -> out.append(value)
            is Double -> out.append(if (value.isFinite()) value.toString() else throw IllegalArgumentException("$value is no JSON number"))
            is Float -> write(value.toDouble(), out)
            is Number -> out.append(value.toLong())
            is Enum<*> -> string(value.name.lowercase(), out)
            is java.nio.file.Path -> string(value.toAbsolutePath().normalize().toString(), out)
            is Map<*, *> -> {
                out.append('{')
                value.entries.forEachIndexed { i, (k, v) ->
                    if (i > 0) out.append(',')
                    string(k.toString(), out)
                    out.append(':')
                    write(v, out)
                }
                out.append('}')
            }
            is Iterable<*> -> {
                out.append('[')
                value.forEachIndexed { i, v -> if (i > 0) out.append(','); write(v, out) }
                out.append(']')
            }
            is LongArray -> write(value.toList(), out)
            is IntArray -> write(value.toList(), out)
            is Array<*> -> write(value.toList(), out)
            else -> throw IllegalArgumentException("${value.javaClass.name} has no JSON form")
        }
    }

    private fun string(s: String, out: StringBuilder) {
        out.append('"')
        for (c in s) {
            when (c) {
                '"' -> out.append("\\\"")
                '\\' -> out.append("\\\\")
                '\n' -> out.append("\\n")
                '\r' -> out.append("\\r")
                '\t' -> out.append("\\t")
                else -> if (c < ' ') out.append("\\u%04x".format(c.code)) else out.append(c)
            }
        }
        out.append('"')
    }

    fun parse(text: String): Any? = Parser(text).run {
        val v = value()
        skip()
        require(at == text.length) { "trailing characters at $at" }
        v
    }

    private class Parser(val s: String) {
        var at = 0

        fun skip() {
            while (at < s.length && s[at].isWhitespace()) at++
        }

        fun value(): Any? {
            skip()
            require(at < s.length) { "JSON ends early" }
            return when (val c = s[at]) {
                '{' -> obj()
                '[' -> arr()
                '"' -> str()
                't' -> literal("true", true)
                'f' -> literal("false", false)
                'n' -> literal("null", null)
                else -> if (c == '-' || c.isDigit()) num() else throw IllegalArgumentException("unexpected '$c' at $at")
            }
        }

        fun literal(word: String, v: Any?): Any? {
            require(s.startsWith(word, at)) { "expected $word at $at" }
            at += word.length
            return v
        }

        fun obj(): Map<String, Any?> {
            at++
            val map = LinkedHashMap<String, Any?>()
            skip()
            if (s[at] == '}') { at++; return map }
            while (true) {
                skip()
                val k = str()
                skip()
                require(s[at] == ':') { "expected : at $at" }
                at++
                map[k] = value()
                skip()
                when (s[at++]) {
                    ',' -> continue
                    '}' -> return map
                    else -> throw IllegalArgumentException("expected , or } at ${at - 1}")
                }
            }
        }

        fun arr(): List<Any?> {
            at++
            val list = ArrayList<Any?>()
            skip()
            if (s[at] == ']') { at++; return list }
            while (true) {
                list += value()
                skip()
                when (s[at++]) {
                    ',' -> continue
                    ']' -> return list
                    else -> throw IllegalArgumentException("expected , or ] at ${at - 1}")
                }
            }
        }

        fun str(): String {
            require(s[at] == '"') { "expected a string at $at" }
            at++
            val out = StringBuilder()
            while (true) {
                val c = s[at++]
                when (c) {
                    '"' -> return out.toString()
                    '\\' -> when (val e = s[at++]) {
                        'n' -> out.append('\n'); 't' -> out.append('\t'); 'r' -> out.append('\r')
                        'b' -> out.append('\b'); 'f' -> out.append('\u000c')
                        'u' -> { out.append(s.substring(at, at + 4).toInt(16).toChar()); at += 4 }
                        else -> out.append(e)
                    }
                    else -> out.append(c)
                }
            }
        }

        fun num(): Number {
            val start = at
            if (s[at] == '-') at++
            while (at < s.length && (s[at].isDigit() || s[at] in ".eE+-")) at++
            val text = s.substring(start, at)
            return if (text.any { it in ".eE" }) text.toDouble() else text.toLongOrNull() ?: text.toDouble()
        }
    }
}

/** A JSON object's field, typed: the worker's answers are read with these */
@Suppress("UNCHECKED_CAST")
internal fun Map<String, Any?>.obj(key: String): Map<String, Any?>? = this[key] as? Map<String, Any?>

@Suppress("UNCHECKED_CAST")
internal fun Map<String, Any?>.list(key: String): List<Any?>? = this[key] as? List<Any?>

internal fun Map<String, Any?>.str(key: String): String? = this[key]?.toString()
