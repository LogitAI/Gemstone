package gemstone.framework.network

import gemstone.framework.ui.viewmodel.AIModelViewModel
import gemstone.framework.ui.viewmodel.ChatMessage
import gemstone.framework.ui.viewmodel.NotificationViewModel
import gemstone.framework.ui.viewmodel.webSocketClient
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
    private class FakeEngine(private val fails: Boolean = false) : InAppEngine {
        val pulled = mutableListOf<String>()
        private val stored = mutableListOf<ModelInfo>()

        override suspend fun models(): List<ModelInfo> = stored.toList()

        override fun chat(modelId: String, history: List<ChatMessage>, message: String): Flow<String> = emptyFlow()

        override suspend fun pull(modelId: String): Result<Unit> {
            pulled += modelId
            if (fails) return Result.failure(LookupError("model '$modelId' not found"))
            stored += ModelInfo(id = modelId, name = modelId, description = "pulled")
            return Result.success(Unit)
        }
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

        AIModelViewModel.pullModel("HuggingFaceTB/SmolLM2-135M-Instruct")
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

        AIModelViewModel.pullModel("nobody/does-not-exist")
        waitFor("the failure notification") { NotificationViewModel.items.isNotEmpty() }

        val note = NotificationViewModel.items.last()
        assertEquals("Model download failed", note.title)
        assertTrue("not found" in note.message, note.message)
        assertEquals(listOf("nobody/does-not-exist"), engine.pulled)
    }
}
