package modelrt

import modelrt.convert.ConversionException
import modelrt.convert.ConverterLayout
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** installerGlobal.json is what says where the converters are */
class ConverterLayoutTest {
    private val root = Files.createTempDirectory("modelrt-layout").toRealPath()

    init {
        for (name in listOf("amieconv", "AOTI4onnx", "pt2Topte", "pt2ToMlmodel", "llm2pte")) Files.createDirectory(root.resolve(name))
    }

    private fun says(json: String) = Files.writeString(root.resolve(ConverterLayout.INSTALLER), json)

    private fun venv(dir: Path): Path = dir.also {
        val python = Files.createDirectories(it.resolve("bin")).resolve("python")
        assertTrue(Files.createFile(python).toFile().setExecutable(true))
    }

    @Test
    fun `the converters and their environments are where the file says`() {
        val elsewhere = Files.createTempDirectory("modelrt-elsewhere").toRealPath()
        venv(root.resolve("pt2Topte/.venv"))
        val named = venv(root.resolve("envs/pte"))
        says("""{"AOTI4onnx": {"path": "$elsewhere"}, "pt2Topte": {"path": "pt2Topte", "virtual_env": "envs/pte"}, "llm2pte": {"path": "$elsewhere"}}""")
        val layout = ConverterLayout.of(root)
        assertEquals(elsewhere, layout.onnxConverter)
        assertEquals(elsewhere, layout.llmConverter)
        assertEquals(named, layout.pteEnv.venv)
        assertEquals(root.resolve("pt2ToMlmodel"), layout.coremlConverter, "not named: the folder of its name")
        assertTrue(ConverterLayout.isRoot(root))
    }

    @Test
    fun `a file that names nothing there, or none at all, leaves the folders of their names`() {
        val venv = venv(root.resolve("AOTI4onnx/.venv"))
        for (json in listOf(null, """{"AOTI4onnx": {"path": "gone", "virtual_env": null}}""")) {
            json?.let(::says)
            val layout = ConverterLayout.of(root)
            assertEquals(root.resolve("AOTI4onnx"), layout.onnxConverter)
            assertEquals(venv, layout.onnxEnv.venv)
        }
    }

    @Test
    fun `a layout knows when the file has changed`() {
        val layout = ConverterLayout.of(root)
        assertTrue(layout.isCurrent)
        says("{}")
        assertFalse(layout.isCurrent)
        assertTrue(ConverterLayout.of(root).isCurrent)
    }

    @Test
    fun `a broken file is named`() {
        for (json in listOf("{", "[]")) {
            says(json)
            assertTrue(ConverterLayout.INSTALLER in assertFailsWith<ConversionException> { ConverterLayout.of(root) }.message!!)
        }
    }
}
