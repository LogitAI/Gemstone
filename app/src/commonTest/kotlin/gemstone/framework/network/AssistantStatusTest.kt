package gemstone.framework.network

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull


class AssistantStatusTest {
    private val first = AssistantInfo("x/first", 200, false)
    private val second = AssistantInfo("x/second", 100, false)
    private fun model(vararg assistants: AssistantInfo, speculation: String = "auto") =
        ModelInfo("m", "M", "", assistants.toList(), speculation)

    @Test
    fun theModelListGivesTheAssistantsWithTheirSizes() {
        val body = """{"m": {"model_name": "M", "model_description": "", "speculation": "auto", "assistants": [
            {"hf_id": "x/first", "kind": "autoregressive", "download_size": 200, "downloaded": false},
            {"hf_id": "x/second", "kind": "diffusion", "download_size": 100, "downloaded": true}, {"kind": "no id"}]}}"""
        assertEquals(model(first, second.copy(downloaded = true)), ModelCatalog.parse(body).models.single())
    }

    @Test
    fun nothingIsOfferedWithoutAnAssistantOrWhereTheEngineWouldNotUseIt() {
        assertNull(AssistantStatus.of(null, emptyMap()))
        assertNull(AssistantStatus.of(model(), emptyMap()))
        assertNull(AssistantStatus.of(model(first, speculation = "off"), emptyMap()))
        assertNull(AssistantStatus.of(ModelCatalog.parse("""{"m": {"assistants": [{"hf_id": "x/first"}]}}""").models.single(), emptyMap()))
    }

    @Test
    fun thePreferredOneIsOfferedUntilOneIsThere() {
        assertEquals(AssistantStatus.Available(first), AssistantStatus.of(model(first, second), emptyMap()))
        val stored = second.copy(downloaded = true)
        assertEquals(AssistantStatus.Downloaded(stored), AssistantStatus.of(model(first, stored), emptyMap()))
        assertEquals(AssistantStatus.Available(first), AssistantStatus.of(model(first), mapOf("another" to 5L)))
    }

    @Test
    fun aDownloadShowsHowFarItIs() {
        fun fraction(assistant: AssistantInfo, bytes: Long) =
            (AssistantStatus.of(model(assistant), mapOf(assistant.id to bytes)) as AssistantStatus.Downloading).fraction
        assertEquals(0f, fraction(first, 0))
        assertEquals(0.25f, fraction(first, 50))
        assertEquals(1f, fraction(first, 999))
        assertNull(fraction(first.copy(downloadSize = 0), 50))
        assertEquals(AssistantStatus.Downloading(first, 0.25f, cancelling = true),
            AssistantStatus.of(model(first), mapOf(first.id to 50L), listOf(first.id)))
        assertEquals(AssistantStatus.Available(first), AssistantStatus.of(model(first), emptyMap(), listOf(first.id)))
    }

    @Test
    fun progressAddsUpTheFilesAndAnErrorEndsIt() {
        val progress = PullProgress()
        assertEquals(0, progress.accept("""{"status": "pulling manifest"}"""))
        assertEquals(10, progress.accept("""{"digest": "a", "total": 10, "completed": 10}"""))
        assertEquals(15, progress.accept("""{"digest": "b", "total": 90, "completed": 5}"""))
        assertEquals(50, progress.accept("""{"digest": "b", "total": 90, "completed": 40}"""))
        assertEquals("offline", assertFailsWith<IllegalStateException> { progress.accept("""{"error": "offline"}""") }.message)
    }

    @Test
    fun sizesAreShort() {
        assertEquals(listOf("191 MB", "1.0 GB", "1.5 GB", "0 MB"),
            listOf(191_311_092L, 999_900_000L, 1_519_182_365L, 0L).map(::formatSize))
    }
}
