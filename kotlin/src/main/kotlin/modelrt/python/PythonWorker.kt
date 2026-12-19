package modelrt.python

import modelrt.convert.ConversionException
import modelrt.convert.PythonEnv
import java.io.BufferedReader
import java.io.BufferedWriter
import java.io.IOException
import java.nio.file.Files
import java.nio.file.Path
import java.time.Duration
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong

/** A function of AmieConversion's Python that raised: its Python [type], [pythonMessage] and [trace]. */
public class PythonCallException(
    public val call: String,
    public val type: String,
    public val pythonMessage: String,
    public val trace: String,
) : ConversionException("$call failed: $type: $pythonMessage")

/**
 * One Python environment's worker (`amieconv/worker.py`): a process started on the first call and kept, which imports
 * the converters as modules and runs their functions by name. Calls are one at a time; each sends keyword arguments as
 * JSON and gets JSON back, so nothing is passed as command-line text.
 *
 * What the libraries print goes to the worker's stderr, kept (the last lines) for the error of a call that dies, and
 * given to [log]. A call that outlives its timeout kills the worker; the next call starts a new one.
 */
public class PythonWorker internal constructor(
    private val env: PythonEnv,
    private val script: Path,
    /** Directories the converter's modules are imported from */
    private val importPaths: List<Path>,
) : AutoCloseable {
    @Volatile public var log: ((String) -> Unit)? = null

    private var process: Process? = null
    private var input: BufferedWriter? = null
    private var answers: LinkedBlockingQueue<Any>? = null
    private val tail = ArrayDeque<String>()
    private val ids = AtomicLong()

    /** Whether the process is running now. */
    public val running: Boolean @Synchronized get() = process?.isAlive == true

    /** [module].[function](**kwargs) in the worker; its JSON answer. Throws [PythonCallException] for what it raised. */
    @Synchronized
    public fun call(module: String, function: String, kwargs: Map<String, Any?> = emptyMap(), timeout: Duration = Duration.ofMinutes(60)): Any? {
        val name = "$module.$function"
        val request = mapOf("id" to ids.incrementAndGet(), "module" to module, "function" to function, "kwargs" to kwargs)
        val answer = exchange(request, name, timeout)
        answer.obj("error")?.let { e ->
            throw PythonCallException(name, e.str("type") ?: "Error", e.str("message") ?: "", e.str("trace") ?: "")
        }
        return answer["result"]
    }

    private fun exchange(request: Map<String, Any?>, name: String, timeout: Duration): Map<String, Any?> {
        val queue = started()
        try {
            input!!.write(Json.write(request))
            input!!.newLine()
            input!!.flush()
        } catch (e: IOException) {
            val why = died()
            throw ConversionException("${env.name} worker could not take $name: ${e.message}$why")
        }
        val line = queue.poll(timeout.toMillis(), TimeUnit.MILLISECONDS)
        if (line == null) {
            stop()
            throw ConversionException("${env.name}: $name timed out after $timeout; the worker was stopped")
        }
        if (line == EOF) throw ConversionException("${env.name} worker ended during $name${died()}")
        @Suppress("UNCHECKED_CAST")
        return Json.parse(line as String) as Map<String, Any?>
    }

    private fun started(): LinkedBlockingQueue<Any> {
        process?.takeIf { it.isAlive }?.let { return answers!! }
        env.check()
        if (!Files.isRegularFile(script)) throw ConversionException("no AmieConversion worker at $script")
        synchronized(tail) { tail.clear() }
        val builder = ProcessBuilder(env.python.toString(), "-E", "-s", script.toAbsolutePath().toString())
            .directory(env.directory.toFile())
        env.isolate(builder.environment())
        val p = try {
            builder.start()
        } catch (e: IOException) {
            throw ConversionException("could not start ${env.python}: ${e.message}")
        }
        val queue = LinkedBlockingQueue<Any>()
        daemon("modelrt-${env.name}-out") {
            p.inputStream.bufferedReader().use { r -> r.lineSequence().forEach { queue.put(it) } }
            queue.put(EOF)
        }
        daemon("modelrt-${env.name}-err") { drain(p.errorStream.bufferedReader()) }
        process = p
        input = p.outputStream.bufferedWriter()
        answers = queue
        workers += this
        val init = exchange(mapOf("id" to ids.incrementAndGet(), "init" to mapOf("paths" to importPaths.map { it.toString() })), "init", Duration.ofMinutes(2))
        init.obj("error")?.let { throw ConversionException("${env.name} worker did not start: ${it.str("message")}") }
        return queue
    }

    private fun drain(reader: BufferedReader) = reader.use { r ->
        r.lineSequence().forEach { line ->
            synchronized(tail) {
                tail.addLast(line)
                while (tail.size > TAIL) tail.removeFirst()
            }
            log?.invoke(line)
        }
    }

    private fun died(): String {
        val p = process
        p?.waitFor(2, TimeUnit.SECONDS)
        val exit = p?.takeIf { !it.isAlive }?.exitValue()
        val last = synchronized(tail) { tail.toList() }.takeLast(40)
        stop()
        return (exit?.let { " (exit $it)" } ?: "") + if (last.isEmpty()) "" else ":\n" + last.joinToString("\n")
    }

    /** The last lines the worker wrote to stderr. */
    public fun stderrTail(): List<String> = synchronized(tail) { tail.toList() }

    @Synchronized
    private fun stop() {
        input?.runCatching { close() }
        process?.let { p ->
            if (!p.waitFor(200, TimeUnit.MILLISECONDS)) p.destroy()
            if (!p.waitFor(2, TimeUnit.SECONDS)) p.destroyForcibly()
        }
        process = null
        input = null
        answers = null
    }

    /** Ends the worker; a later call starts another. */
    override fun close(): Unit = stop()

    private companion object {
        const val TAIL = 200
        val EOF = Any()
        val workers: MutableSet<PythonWorker> = java.util.Collections.newSetFromMap(java.util.concurrent.ConcurrentHashMap())

        init {
            Runtime.getRuntime().addShutdownHook(Thread { workers.forEach { it.process?.destroyForcibly() } })
        }

        fun daemon(name: String, body: () -> Unit) = Thread(body, name).apply { isDaemon = true }.start()
    }
}
