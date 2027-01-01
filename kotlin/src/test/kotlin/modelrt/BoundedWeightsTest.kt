package modelrt

import modelrt.convert.ConversionCache
import modelrt.convert.ConverterLayout
import modelrt.convert.PteBackend
import modelrt.runtime.BoundedWeightsException
import modelrt.runtime.ExecuTorchRuntime
import modelrt.runtime.Model
import modelrt.runtime.PackedWeights
import modelrt.runtime.Tensor
import java.io.RandomAccessFile
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardOpenOption
import java.util.concurrent.Callable
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlin.io.path.name
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotEquals
import kotlin.test.assertTrue

/** A program whose packed weights are in a file (ExecuTorchRuntime.loadBounded): what it answers, and what becomes of the file */
class BoundedWeightsTest {
    private val dir: Path = Files.createTempDirectory("modelrt-bounded")
    private val file: Path = dir.resolve("model.packed")
    private val runtime = ExecuTorchRuntime.default(layout.root)
    private val pte: Path = linear.first
    private val ptd: List<Path> = linear.second

    @AfterTest
    fun cleanup() {
        ExecuTorchRuntime.freeOn = { Files.getFileStore(it).usableSpace }
        dir.toFile().setWritable(true)
        dir.toFile().deleteRecursively()
    }

    private fun Model.answer(by: Float = 10f): FloatArray = Tensor.of(FloatArray(10) { it / by }, 1, 10).use { x -> forward(x).single().use { it.toFloatArray() } }
    private fun bounded(): Model = runtime.loadBounded(pte, file, ptd)
    private val expected: FloatArray by lazy { runtime.load(pte, ptd).use { it.answer() } }
    private fun left(): List<String> = Files.list(dir).use { all -> all.map { it.name }.sorted().toList() }

    /** It answers as the program in memory does, and its weights are in the file */
    private fun assertBounded(model: Model) {
        val where = model.packed()
        assertTrue(where.mapped > 0, "$where")
        assertEquals(0L, where.inMemory, "$where")
        assertEquals(0L, where.again, "$where")
        assertContentEquals(expected, model.answer())
    }

    @Test
    fun `it answers the same numbers as in memory, to the bit`() = bounded().use { model ->
        assertBounded(model)
        for (by in listOf(1f, -3f, 0.001f, 1e6f)) assertContentEquals(runtime.load(pte, ptd).use { it.answer(by) }, model.answer(by), "inputs / $by")
    }

    @Test
    fun `it runs again and again with the same answer`() = bounded().use { model -> repeat(50) { assertContentEquals(expected, model.answer()) } }

    @Test
    fun `a model in memory says none of its weights are in a file`() = runtime.load(pte, ptd).use { model ->
        assertEquals(PackedWeights(0, 0, 0, 0), model.packed())
        model.answer()
        assertEquals(PackedWeights(0, 0, 0, 0), model.packed())
    }

    @Test
    fun `the first load leaves one whole read-only file, the lock and nothing else`() {
        bounded().close()
        assertEquals(listOf("model.packed", "model.packed.lock"), left())
        assertTrue(Files.size(file) > 0)
        assertEquals(0, Files.getPosixFilePermissions(file).count { it.name.endsWith("WRITE") }, "a file that can be written is locked by its first reader")
    }

    @Test
    fun `the next load uses the file as it is`() {
        bounded().close()
        val (time, bytes) = Files.getLastModifiedTime(file) to Files.readAllBytes(file)
        repeat(3) { bounded().use(::assertBounded) }
        assertEquals(time, Files.getLastModifiedTime(file))
        assertContentEquals(bytes, Files.readAllBytes(file))
    }

    @Test
    fun `folders that aren't there are made`() {
        val deep = dir.resolve("a/b/c/model.packed")
        runtime.loadBounded(pte, deep, ptd).use(::assertBounded)
        assertTrue(Files.exists(deep))
    }

    @Test
    fun `the weights beside the program are found`() = runtime.loadBounded(pte, file).use(::assertBounded)

    @Test
    fun `a path with spaces and other letters works`() = runtime.loadBounded(pte, dir.resolve("Application Support/žluťoučký 模型.packed"), ptd).use(::assertBounded)

    @Test
    fun `the last numbers of a tensor are read alone`() = Tensor.of(FloatArray(6) { it.toFloat() }, 1, 2, 3).use { t ->
        assertContentEquals(floatArrayOf(3f, 4f, 5f), t.lastFloats(3))
        assertContentEquals(t.toFloatArray(), t.lastFloats(6))
        assertEquals(0, t.lastFloats(0).size)
        assertFailsWith<IllegalArgumentException> { t.lastFloats(7) }
        assertFailsWith<IllegalArgumentException> { t.lastFloats(-1) }
        Unit
    }

    // ---- A file that is not whole ----

    private fun spoiled(how: (Path) -> Unit) {
        bounded().close()
        val whole = Files.readAllBytes(file)
        file.toFile().setWritable(true)
        how(file)
        file.toFile().setReadOnly()
        bounded().use(::assertBounded)
        assertEquals(whole.size.toLong(), Files.size(file), "it is written again")
        assertEquals(listOf("model.packed", "model.packed.lock"), left())
    }

    @Test
    fun `a file cut short is written again`() = spoiled { RandomAccessFile(it.toFile(), "rw").use { f -> f.setLength(f.length() / 2) } }

    @Test
    fun `a file that lost its last byte is written again`() = spoiled { RandomAccessFile(it.toFile(), "rw").use { f -> f.setLength(f.length() - 1) } }

    @Test
    fun `an empty file is written again`() = spoiled { Files.write(it, ByteArray(0)) }

    @Test
    fun `a file of something else is written again`() = spoiled { Files.writeString(it, "not weights. ".repeat(5000)) }

    @Test
    fun `a file whose index points outside it is written again`() = spoiled { path ->
        // The last 20 bytes: where the index starts, how many entries, a mark, a version
        RandomAccessFile(path.toFile(), "rw").use { f -> f.seek(f.length() - 20); f.write(ByteArray(8) { 0x7f }) }
    }

    @Test
    fun `a file made by another version of ExecuTorch is written again`() = spoiled { path ->
        RandomAccessFile(path.toFile(), "rw").use { f -> f.seek(f.length() - 4); f.write(byteArrayOf(99, 0, 0, 0)) }
    }

    @Test
    fun `a file packed for another processor is written again`() = spoiled { path ->
        // The last four bytes of an entry of the index are the seed of the code that packed it
        RandomAccessFile(path.toFile(), "rw").use { f -> f.seek(f.length() - 24); f.write(ByteArray(4) { 0x55 }) }
    }

    @Test
    fun `what a program that was stopped left half written is not used`() {
        Files.writeString(dir.resolve("model.packed.part"), "half")
        bounded().use(::assertBounded)
        assertEquals(listOf("model.packed", "model.packed.lock"), left())
    }

    // ---- Where it can't be kept ----

    @Test
    fun `a path ExecuTorch would cut is refused`() {
        val long = dir.resolve("x".repeat(200)).resolve("y".repeat(100))
        val e = assertFailsWith<Exception> { runtime.loadBounded(pte, long, ptd) }
        assertTrue("over 255 characters" in e.message!!, e.message)
        runtime.load(pte, ptd).use { assertContentEquals(expected, it.answer()) }
    }

    @Test
    fun `a disk without room is refused before anything is written`() {
        ExecuTorchRuntime.freeOn = { 1000L shl 20 shr 3 }
        val e = assertFailsWith<BoundedWeightsException> { bounded() }
        assertTrue("MB free" in e.message!! && "has 125 MB" in e.message!!, e.message)
        assertEquals(listOf("model.packed.lock"), left())
        // And once there is room it goes on
        ExecuTorchRuntime.freeOn = { Long.MAX_VALUE }
        bounded().use(::assertBounded)
    }

    @Test
    fun `a file that is there needs no room`() {
        bounded().close()
        ExecuTorchRuntime.freeOn = { 0 }
        bounded().use(::assertBounded)
    }

    @Test
    fun `the room asked for is more than the weights`() {
        val files = Files.size(pte) + ptd.sumOf(Files::size)
        assertTrue(ExecuTorchRuntime.roomFor(pte, ptd) > files)
        bounded().close()
        assertTrue(Files.size(file) < ExecuTorchRuntime.roomFor(pte, ptd))
    }

    @Test
    fun `a folder that can't be written is refused`() {
        dir.toFile().setWritable(false)
        if (Files.isWritable(dir)) return  // root writes anywhere
        assertFailsWith<Exception> { bounded() }
        dir.toFile().setWritable(true)
        bounded().use(::assertBounded)
    }

    @Test
    fun `a program or weights that aren't there are refused, and leave nothing`() {
        assertFailsWith<IllegalArgumentException> { runtime.loadBounded(dir.resolve("none.pte"), file, ptd) }
        assertFailsWith<IllegalArgumentException> { runtime.loadBounded(pte, file, listOf(dir.resolve("none.ptd"))) }
        assertFalse(Files.exists(file))
        bounded().use(::assertBounded)
    }

    @Test
    fun `a program that is broken is refused, and leaves no file`() {
        val broken = dir.resolve("broken.pte").also { Files.writeString(it, "no program") }
        assertFailsWith<Exception> { runtime.loadBounded(broken, file) }
        assertFalse(Files.exists(file))
        assertFalse("model.packed.part" in left())
    }

    // ---- While it is open ----

    @Test
    fun `it goes on when its file is deleted`() = bounded().use { model ->
        Files.delete(file)
        repeat(5) { assertContentEquals(expected, model.answer()) }
        bounded().use { second -> assertContentEquals(expected, second.answer()) }
        assertContentEquals(expected, model.answer())
    }

    @Test
    fun `a closed model answers nothing, closing twice is fine`() {
        val model = bounded()
        model.close()
        model.close()
        assertFailsWith<IllegalStateException> { model.answer() }
        assertFailsWith<IllegalStateException> { model.packed() }
        bounded().use(::assertBounded)
    }

    @Test
    fun `several are open on one file, and closing one leaves the others`() {
        val models = List(4) { bounded() }
        models.forEach { assertContentEquals(expected, it.answer()) }
        models.take(3).forEach { it.close(); assertContentEquals(expected, models.last().answer()) }
        models.last().close()
        bounded().use(::assertBounded)
    }

    @Test
    fun `a model in memory and one in a file don't touch each other`() = runtime.load(pte, ptd).use { plain ->
        bounded().use { model ->
            assertContentEquals(expected, plain.answer())
            assertBounded(model)
            assertEquals(0L, plain.packed().mapped)
        }
        assertContentEquals(expected, plain.answer())
    }

    @Test
    fun `two programs each have their own file`() {
        val cnn = cnn
        val other = dir.resolve("cnn.packed")
        bounded().use { one ->
            runtime.loadBounded(cnn.first, other, cnn.second).use { two ->
                assertBounded(one)
                assertTrue(two.packed().mapped > 0)
                Tensor.full(0.5f, 1, 3, 16, 16).use { x ->
                    val plain = runtime.load(cnn.first, cnn.second).use { m -> m.forward(x).single().use { it.toFloatArray() } }
                    assertContentEquals(plain, two.forward(x).single().use { it.toFloatArray() })
                }
                assertBounded(one)
            }
        }
        assertNotEquals(Files.size(file), Files.size(other))
    }

    @Test
    fun `a program without weights for XNNPACK opens too`() {
        val (plain, weights) = pipeline.pteFromProgram(program, PteBackend.PORTABLE).let { it.pte to it.ptd }
        repeat(2) {
            runtime.loadBounded(plain, file, weights).use { model ->
                assertEquals(0L, model.packed().inMemory)
                assertContentEquals(runtime.load(plain, weights).use { it.answer() }, model.answer())
            }
        }
    }

    // ---- At the same time ----

    @Test
    fun `threads that open it first at the same moment write it once`() {
        val go = CountDownLatch(1)
        val pool = Executors.newFixedThreadPool(8)
        try {
            val all = List(8) { pool.submit(Callable { go.await(); bounded().use { it.packed() to it.answer() } }) }
            go.countDown()
            all.forEach { f -> f.get(60, TimeUnit.SECONDS).let { (where, answer) -> assertTrue(where.mapped > 0 && where.inMemory == 0L, "$where"); assertContentEquals(expected, answer) } }
        } finally {
            pool.shutdownNow()
        }
        assertEquals(listOf("model.packed", "model.packed.lock"), left())
    }

    @Test
    fun `threads ask one bounded model`() = bounded().use { model ->
        val wrong = java.util.concurrent.atomic.AtomicInteger()
        List(8) { thread { repeat(25) { if (!model.answer().contentEquals(expected)) wrong.incrementAndGet() } } }.forEach { it.join() }
        assertEquals(0, wrong.get())
    }

    /** Another JVM that opens [file], says what it holds and what it answered, and waits for a line before it ends */
    private fun process(): Process = ProcessBuilder(
        Path.of(System.getProperty("java.home"), "bin", "java").toString(), "--enable-native-access=ALL-UNNAMED", "-cp", System.getProperty("java.class.path"),
        "modelrt.BoundedWeightsProcess", runtime.libraryPath.toString(), pte.toString(), file.toString(),
    ).redirectError(ProcessBuilder.Redirect.INHERIT).start()

    private fun Process.said(): String = inputReader().readLine() ?: "ended with ${waitFor()}"
    private fun Process.end() { outputWriter().use { it.write("\n") }; assertTrue(waitFor(30, TimeUnit.SECONDS)); assertEquals(0, exitValue()) }

    @Test
    fun `processes that open it at the same moment are all bounded`() {
        val all = List(3) { process() }
        try {
            val said = all.map { it.said() }
            said.forEach { assertEquals("bounded ${expected.toList()}", it) }
            // And this one beside them, while they have it open
            bounded().use(::assertBounded)
        } finally {
            all.forEach { it.end() }
        }
        assertEquals(listOf("model.packed", "model.packed.lock"), left())
    }

    @Test
    fun `a process that is killed while it has the file open leaves it whole`() {
        val other = process()
        assertEquals("bounded ${expected.toList()}", other.said())
        other.destroyForcibly().waitFor()
        bounded().use(::assertBounded)
    }

    @Test
    fun `it waits for another process that is writing the file`() {
        val lock = dir.resolve("model.packed.lock")
        val other = FileChannel.open(lock, StandardOpenOption.CREATE, StandardOpenOption.WRITE).use { channel ->
            val held = channel.lock()
            val started = process()
            Thread.sleep(1500)
            assertTrue(started.isAlive && !Files.exists(file), "it must wait for the lock")
            held.release()
            started
        }
        assertEquals("bounded ${expected.toList()}", other.said())
        other.end()
    }

    internal companion object {
        val layout = ConverterLayout.discover()
        val pipeline = ModelPipeline(layout, ConversionCache(Files.createTempDirectory("modelrt-bounded-cache")))
        val program: Path = layout.root!!.resolve("pt2Topte/model.pt2")
        val linear: Pair<Path, List<Path>> by lazy { pipeline.pteFromProgram(program).let { it.pte to it.ptd } }
        val cnn: Pair<Path, List<Path>> by lazy { pipeline.pteFromOnnx(Fixtures.smallCnn(layout), longArrayOf(1, 3, 16, 16)).let { it.pte to it.ptd } }
    }
}

/** The other process of [BoundedWeightsTest] */
object BoundedWeightsProcess {
    @JvmStatic
    fun main(args: Array<String>) {
        val (library, pte, file) = args.map(Path::of)
        ExecuTorchRuntime.load(library).loadBounded(pte, file).use { model ->
            val answer = Tensor.of(FloatArray(10) { it / 10f }, 1, 10).use { x -> model.forward(x).single().use { it.toFloatArray() } }
            val where = model.packed()
            println((if (where.mapped > 0 && where.inMemory == 0L && where.again == 0L) "bounded " else "not bounded $where ") + answer.toList())
            readlnOrNull()
        }
    }
}
