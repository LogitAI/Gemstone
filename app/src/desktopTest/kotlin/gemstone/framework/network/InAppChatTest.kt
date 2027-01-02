package gemstone.framework.network

import gemstone.framework.ui.viewmodel.AIModelViewModel
import gemstone.framework.ui.viewmodel.ChatMessage
import gemstone.framework.ui.viewmodel.ChatViewModel
import gemstone.framework.ui.viewmodel.webSocketClient
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicInteger
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlin.test.fail
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds


/**
 * SPEC S3.1 / S3.2 (#42, #190): with the in-app transport active, listing the models, selecting one and
 * completing a chat send no request; the same steps on the server transport do, so the counter is seen
 * to observe them. The engine here is a fake; the real one runs Gemstone's Python engine in the app.
 */
class InAppChatTest {
    private class FakeEngine(
        val started: CompletableDeferred<Unit> = CompletableDeferred(Unit),
        val reply: List<String> = listOf("<think>", "weighing", "</think>", "Hello", " offline", "<EOS>"),
    ) : InAppEngine {
        val prompts = mutableListOf<String>()
        val models = mutableListOf<String>()

        val prepared = CopyOnWriteArrayList<String>()

        override suspend fun prepare(modelId: String): Result<Unit> {
            prepared += modelId
            return Result.success(Unit)
        }

        val releases = AtomicInteger()

        override suspend fun releaseMemory(): Result<Unit> {
            releases.incrementAndGet()
            return Result.success(Unit)
        }

        override suspend fun models(): List<ModelInfo> {
            started.await()
            return listOf(ModelInfo(id = "on-device/tiny", name = "Tiny (on device)", description = "a model stored on the device"))
        }

        override fun chat(modelId: String, history: List<ChatMessage>, message: String): Flow<String> = flow {
            models += modelId
            prompts += message
            for (chunk in reply) emit(chunk)
        }

        override suspend fun pullPlan(modelId: String): Result<DownloadPlan> = Result.failure(NotImplementedError())

        override suspend fun pull(modelId: String, onProgress: (Long) -> Unit): Result<Unit> =
            Result.failure(UnsupportedOperationException("no pull in this test"))

        override suspend fun delete(modelId: String): Result<Unit> =
            Result.failure(UnsupportedOperationException("no delete in this test"))
    }

    @AfterTest
    fun reset() {
        // Deselecting opens a session on the active transport from a launched coroutine. Done on the server
        // transport, that request could land inside the next test's "no request" window; so it is done on
        // an in-app transport, and the server comes back only after that session is open.
        // Deselecting does nothing when no model is selected (the server test selects none), so there is
        // then no session to wait for.
        val quiet = InAppChatTransport(FakeEngine())
        ChatTransports.active = quiet
        ChatViewModel.reset()
        val opensSession = AIModelViewModel.selectedAIModel.isNotEmpty()
        AIModelViewModel.deselectAIModel()
        if (opensSession) waitFor("the teardown session") { quiet.sessionId != null }
        ChatTransports.active = webSocketClient
        NetworkActivity.refuseConnections = false
    }

    private fun waitFor(what: String, pause: Long = 20, condition: () -> Boolean) {
        val deadline = System.currentTimeMillis() + 10_000
        while (!condition()) {
            if (System.currentTimeMillis() > deadline) fail("timed out waiting for $what")
            Thread.sleep(pause)
        }
    }

    @Test
    fun aChatOnTheInAppEngineOpensNoConnection() {
        val engine = FakeEngine()
        ChatTransports.active = InAppChatTransport(engine)
        val before = NetworkActivity.requests

        AIModelViewModel.refreshAIModels()  // launched on the view model's scope, not awaited
        waitFor("the in-app model list") { AIModelViewModel.availableAIModels.isNotEmpty() }
        assertEquals(listOf("on-device/tiny"), AIModelViewModel.availableAIModels.map { it.id })
        AIModelViewModel.selectAIModel(AIModelViewModel.availableAIModels.single())

        ChatViewModel.setMessageInput("Hi")
        ChatViewModel.sendMessage()
        waitFor("the reply") { ChatViewModel.uiState.value.messages.isNotEmpty() }

        val turn = ChatViewModel.uiState.value.messages.last()
        assertEquals("Hi", turn.user)
        assertEquals("Hello offline", turn.assistant)
        assertEquals("weighing", turn.thoughts)
        assertEquals(listOf("Hi"), engine.prompts)
        assertEquals(listOf("on-device/tiny"), engine.models)
        assertEquals(before, NetworkActivity.requests, "the in-app transport opened a connection")
    }

    @Test
    fun theDefaultModelIsLoadedOnceBeforeAnyMessage() {
        val engine = FakeEngine()
        ChatTransports.active = InAppChatTransport(engine)
        AIModelViewModel.refreshAIModels()
        waitFor("the model to be loaded") { engine.prepared.isNotEmpty() }
        AIModelViewModel.refreshAIModels()
        AIModelViewModel.selectAIModel(AIModelViewModel.availableAIModels.single())  // the same one
        Thread.sleep(200)
        assertEquals(listOf("on-device/tiny"), engine.prepared.toList())
        assertEquals(emptyList(), engine.prompts)
    }

    @Test
    fun theModelIsGivenBackAWhileAfterTheAppLeftTheScreenAndLoadedAgainOnReturn() {
        val engine = FakeEngine()
        ChatTransports.active = InAppChatTransport(engine)
        AIModelViewModel.refreshAIModels()
        waitFor("the model to be loaded") { engine.prepared.size == 1 }
        try {
            AIModelViewModel.onBackground()  // a short look at another app
            AIModelViewModel.onForeground()
            AIModelViewModel.backgroundGrace = 50.milliseconds
            Thread.sleep(200)
            assertEquals(0, engine.releases.get())
            assertEquals(1, engine.prepared.size)

            AIModelViewModel.onBackground()
            waitFor("the memory to be released") { engine.releases.get() == 1 }
            AIModelViewModel.onForeground()
            waitFor("the model to be loaded again") { engine.prepared.size == 2 }

            AIModelViewModel.onLowMemory()
            waitFor("the memory to be released") { engine.releases.get() == 2 }
            AIModelViewModel.refreshAIModels()
            Thread.sleep(200)
            assertEquals(2, engine.prepared.size)  // not at once again while the memory is short
        } finally {
            AIModelViewModel.backgroundGrace = 30.seconds
        }
    }

    @Test
    fun aMessageSentBeforeTheEngineIsUpWaitsForItsModels() {
        val engine = FakeEngine(CompletableDeferred())
        ChatTransports.active = InAppChatTransport(engine)
        AIModelViewModel.availableAIModels = emptyList()
        AIModelViewModel.defaultAIModel = "default"
        ChatViewModel.setMessageInput("Hi")
        ChatViewModel.sendMessage()
        Thread.sleep(200)
        assertEquals(emptyList(), engine.prompts)
        assertEquals(null, ChatViewModel.uiState.value.error)
        engine.started.complete(Unit)
        waitFor("the reply") { ChatViewModel.uiState.value.messages.lastOrNull()?.assistant == "Hello offline" }
        assertEquals(listOf("on-device/tiny"), engine.models)
    }

    @Test
    fun nothingIsLostWhenTheUserTypesWhileAReplyArrives() {
        // #390: the reply, the state of the connection and the input are written from different threads
        val words = List(2_000) { "w$it " }
        val engine = FakeEngine(reply = words + "<EOS>")
        ChatTransports.active = InAppChatTransport(engine)
        ChatViewModel.setMessageInput("Hi")
        ChatViewModel.sendMessage()
        waitFor("the prompt to be sent") { engine.prompts.isNotEmpty() }
        var typed = ""
        var i = 0
        waitFor("the reply", pause = 0) {
            typed = "typed ${i++}"
            ChatViewModel.setMessageInput(typed)
            assertEquals(typed, ChatViewModel.uiState.value.messageInput)
            ChatViewModel.uiState.value.messages.isNotEmpty()
        }
        assertEquals(words.joinToString("").trim(), ChatViewModel.uiState.value.messages.single().assistant)
        assertEquals(typed, ChatViewModel.uiState.value.messageInput)
    }

    @Test
    fun everyReplyOfManyShortOnesIsShown() {
        // #390: the end of a reply and the end of its connection come at the same moment
        ChatTransports.active = InAppChatTransport(FakeEngine())
        repeat(500) { turn ->
            ChatViewModel.setMessageInput("Hi")
            ChatViewModel.sendMessage()
            waitFor("reply $turn", pause = 0) { ChatViewModel.uiState.value.messages.size > turn }
        }
    }

    @Test
    fun aChatWithTheNetworkRefusedCompletesInApp() {
        // SPEC S3.2 (#190): the network is off (every connection the app's HTTP client attempts is refused
        // and counted) and the model is in local storage; the chat still completes on the in-app engine.
        NetworkActivity.refuseConnections = true
        val engine = FakeEngine()
        ChatTransports.active = InAppChatTransport(engine)
        val before = NetworkActivity.requests

        AIModelViewModel.refreshAIModels()
        waitFor("the in-app model list") { AIModelViewModel.availableAIModels.isNotEmpty() }
        AIModelViewModel.selectAIModel(AIModelViewModel.availableAIModels.single())

        ChatViewModel.setMessageInput("Hi")
        ChatViewModel.sendMessage()
        waitFor("the reply") { ChatViewModel.uiState.value.messages.lastOrNull()?.assistant == "Hello offline" }

        assertEquals(listOf("Hi"), engine.prompts)
        assertEquals(0, NetworkActivity.requests - before, "a connection was attempted with the network off")
    }

    @Test
    fun theServerTransportIsCounted() {
        // The other half of the check: without it a counter that never moves would pass the test above.
        ChatTransports.active = webSocketClient
        val before = NetworkActivity.requests
        AIModelViewModel.refreshAIModels()  // whether or not a server answers, a request is sent
        val deadline = System.currentTimeMillis() + 10_000
        while (NetworkActivity.requests == before && System.currentTimeMillis() < deadline) Thread.sleep(20)
        assertTrue(NetworkActivity.requests > before, "a model-list request on the server transport was not counted")
    }
}
