package modelrt

import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class LanguageModelCheckTest {
    private val reference = LlmReference(longArrayOf(1, 2, 3), FloatArray(100) { i -> if (i == 42) 30f else (i % 7).toFloat() })

    @Test
    fun int4NoiseThatKeepsTheDirectionAndTheNextTokenPasses() {
        val noisy = FloatArray(100) { i -> reference.logits[i] + ((i * 37) % 5 - 2) * 0.2f }
        val check = LanguageModels.check(noisy, reference)
        assertTrue(check.passed, check.toString())
    }

    @Test
    fun anotherNextTokenOrAnotherDirectionOrNaNFails() {
        val elsewhere = reference.logits.copyOf().also { it[42] = 0f; it[99] = 30f }
        assertFalse(LanguageModels.check(elsewhere, reference).passed, "the next token is not among the original's best")
        assertFalse(LanguageModels.check(FloatArray(100) { -reference.logits[it] }, reference).passed, "opposite logits")
        assertFalse(LanguageModels.check(reference.logits.copyOf().also { it[0] = Float.NaN }, reference).passed)
        assertFalse(LanguageModels.check(FloatArray(10), reference).passed, "another vocabulary")
    }

    @Test
    fun aLessExactProgramWorksButFailsTheCheck() {
        // The next token kept, the rest moved more than int4 noise: cosine about 0.9
        val loose = FloatArray(100) { i -> reference.logits[i] + ((i * 37) % 11 - 5) * 0.7f }
        assertFalse(LanguageModels.check(loose, reference).passed, LanguageModels.check(loose, reference).toString())
        assertTrue(LanguageModels.works(loose, reference).passed, LanguageModels.works(loose, reference).toString())
    }

    @Test
    fun aBrokenProgramDoesNotWork() {
        assertFalse(LanguageModels.works(FloatArray(100) { -reference.logits[it] }, reference).passed, "opposite logits")
        assertFalse(LanguageModels.works(reference.logits.copyOf().also { it[0] = Float.NaN }, reference).passed)
        assertFalse(LanguageModels.works(FloatArray(10), reference).passed, "another vocabulary")
    }
}
