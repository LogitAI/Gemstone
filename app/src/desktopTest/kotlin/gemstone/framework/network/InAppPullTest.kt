package gemstone.framework.network

import gemstone.framework.ui.viewmodel.AIModelViewModel
import gemstone.framework.ui.viewmodel.ChatMessage
import gemstone.framework.ui.viewmodel.NotificationViewModel
import gemstone.framework.ui.viewmodel.webSocketClient
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.emptyFlow
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlin.test.fail


/**
 * SPEC S3.1 (#42): on the in-app transport, pulling a model calls the in-app engine (not the server),
 * notifies the result and reloads the device's model list.
 */
class InAppPullTest {
    private class FakeEngine(private val fails: Boolean = false, private val withHelper: Boolean = false) : InAppEngine {
        val pulled = mutableListOf<String>()
        private val stored = mutableListOf<ModelInfo>()

        override suspend fun models(): List<ModelInfo> = stored.toList() + if (!withHelper) emptyList() else
            listOf(ModelInfo("big", "Big", "", listOf(AssistantInfo(HELPER, 200, helperStored)), "auto"))

        override fun chat(modelId: String, history: List<ChatMessage>, message: String): Flow<String> = emptyFlow()

        override suspend fun delete(modelId: String): Result<Unit> {
            if (fails) return Result.failure(LookupError("model '$modelId' is not on this device"))
            helperStored = false
            deleted += modelId
            return Result.success(Unit)
        }

        var helperStored = false
        var hangs: CompletableDeferred<Unit>? = null
        val deleted = mutableListOf<String>()
        val status = mutableListOf<AssistantStatus?>()

        override suspend fun pullPlan(modelId: String): Result<DownloadPlan> = Result.success(plan(modelId))

        override suspend fun pull(modelId: String, onProgress: (Long) -> Unit): Result<Unit> {
            pulled += modelId
            if (modelId == HELPER) {
                onProgress(50)
                hangs?.await()
                status += AIModelViewModel.assistantStatus
                if (!fails) helperStored = true
                return if (fails) Result.failure(LookupError("offline")) else Result.success(Unit)
            }
            if (fails) return Result.failure(LookupError("model '$modelId' not found"))
            stored += ModelInfo(id = modelId, name = modelId, description = "pulled")
            return Result.success(Unit)
        }
    }

    private companion object {
        const val HELPER = "someone/helper"
        fun plan(id: String) = DownloadPlan(id, 200, 200, 1000, downloaded = false)
    }

    private class LookupError(message: String) : Exception(message)

    @AfterTest
    fun reset() {
        ChatTransports.active = webSocketClient
        NotificationViewModel.clear()
        AIModelViewModel.availableAIModels = emptyList()  // the next test waits for its own list
    }

    private fun waitFor(what: String, condition: () -> Boolean) {
        val deadline = System.currentTimeMillis() + 10_000
        while (!condition()) {
            if (System.currentTimeMillis() > deadline) fail("timed out waiting for $what")
            Thread.sleep(20)
        }
    }

    @Test
    fun pullOnTheInAppTransportDownloadsThroughTheEngineAndRefreshesTheList() {
        val engine = FakeEngine()
        ChatTransports.active = InAppChatTransport(engine)
        NotificationViewModel.clear()
        val before = NetworkActivity.requests

        AIModelViewModel.downloadModel(plan("HuggingFaceTB/SmolLM2-135M-Instruct"))
        waitFor("the pulled model in the list") {
            AIModelViewModel.availableAIModels.any { it.id == "HuggingFaceTB/SmolLM2-135M-Instruct" }
        }

        assertEquals(listOf("HuggingFaceTB/SmolLM2-135M-Instruct"), engine.pulled)
        assertEquals("Model downloaded", NotificationViewModel.items.last().title)
        assertEquals(before, NetworkActivity.requests, "the in-app pull sends no request to a server")
    }

    @Test
    fun aFailedInAppPullIsNotified() {
        val engine = FakeEngine(fails = true)
        ChatTransports.active = InAppChatTransport(engine)
        NotificationViewModel.clear()

        AIModelViewModel.downloadModel(plan("nobody/does-not-exist"))
        waitFor("the failure notification") { NotificationViewModel.items.isNotEmpty() }

        val note = NotificationViewModel.items.last()
        assertEquals("Model download failed", note.title)
        assertTrue("not found" in note.message, note.message)
        assertEquals(listOf("nobody/does-not-exist"), engine.pulled)
    }

    @Test
    fun aModelThatIsThereOrDoesNotFitIsNotDownloaded() {
        val engine = FakeEngine()
        ChatTransports.active = InAppChatTransport(engine)
        AIModelViewModel.downloadModel(plan("a/b").copy(downloaded = true))
        AIModelViewModel.downloadModel(plan("a/b").copy(freeSpace = 199))
        assertTrue(AIModelViewModel.modelDownloads.isEmpty())
        assertTrue(engine.pulled.isEmpty())
    }

    private fun withHelper(fails: Boolean = false): FakeEngine {
        val engine = FakeEngine(fails, withHelper = true)
        ChatTransports.active = InAppChatTransport(engine)
        NotificationViewModel.clear()
        AIModelViewModel.refreshAIModels()
        waitFor("the button") { AIModelViewModel.assistantStatus is AssistantStatus.Available }
        return engine
    }

    @Test
    fun aHelperModelIsDownloadedWithProgressAndRemovedOnlyAfterConfirming() {
        val engine = withHelper()
        val helper = AssistantInfo(HELPER, 200, false)

        AIModelViewModel.downloadAssistant(helper)
        waitFor("the finished download") { AIModelViewModel.assistantStatus is AssistantStatus.Downloaded }
        assertEquals(listOf<AssistantStatus?>(AssistantStatus.Downloading(helper, 0.25f)), engine.status)
        assertEquals("Model downloaded", NotificationViewModel.items.last().title)

        AIModelViewModel.requestAssistantRemoval(helper)
        AIModelViewModel.cancelAssistantRemoval()
        AIModelViewModel.confirmAssistantRemoval()  // nothing is pending any more
        assertTrue(engine.helperStored)
        AIModelViewModel.requestAssistantRemoval(helper)
        AIModelViewModel.confirmAssistantRemoval()
        waitFor("the button again") { AIModelViewModel.assistantStatus is AssistantStatus.Available }
        assertEquals(null, AIModelViewModel.pendingAssistantRemoval)
    }

    @Test
    fun aCancelledHelperDownloadLeavesNothingAndCanStartAgain() {
        val engine = withHelper()
        val helper = AssistantInfo(HELPER, 200, false)
        AIModelViewModel.cancelDownload(HELPER)  // nothing to cancel
        engine.hangs = CompletableDeferred()
        AIModelViewModel.downloadAssistant(helper)
        waitFor("the progress") { AIModelViewModel.assistantStatus == AssistantStatus.Downloading(helper, 0.25f) }

        AIModelViewModel.cancelDownload(HELPER)
        waitFor("the button again") { AIModelViewModel.assistantStatus is AssistantStatus.Available }
        assertEquals(listOf(HELPER), engine.deleted, "what it had is removed")
        assertTrue(NotificationViewModel.items.isEmpty(), "the user knows: no notification")

        engine.hangs = null
        AIModelViewModel.downloadAssistant(helper)
        waitFor("the finished download") { AIModelViewModel.assistantStatus is AssistantStatus.Downloaded }
        assertEquals(listOf(HELPER), engine.deleted)
    }

    @Test
    fun aFailedHelperDownloadOrRemovalIsNotifiedAndTheButtonStays() {
        withHelper(fails = true)
        val helper = AssistantInfo(HELPER, 200, false)
        AIModelViewModel.downloadAssistant(helper)
        waitFor("the failure") { NotificationViewModel.items.any { it.title == "Model download failed" } }
        waitFor("the button again") { AIModelViewModel.assistantStatus is AssistantStatus.Available }

        AIModelViewModel.requestAssistantRemoval(helper)
        AIModelViewModel.confirmAssistantRemoval()
        waitFor("the failed removal") { NotificationViewModel.items.any { it.title == "Model removal failed" } }
    }
}
