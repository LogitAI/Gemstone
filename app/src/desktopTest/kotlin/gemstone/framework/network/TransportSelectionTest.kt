package gemstone.framework.network

import gemstone.framework.ui.viewmodel.ChatMessage
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.emptyFlow
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertSame
import kotlin.test.assertTrue


/**
 * SPEC S3.1 (#42): the transport follows the saved server address. An empty address picks the in-app
 * transport when the platform provides one ([ChatTransports.inAppFactory]); otherwise, and for any
 * non-empty address, the server transport.
 */
class TransportSelectionTest {
    private class FakeEngine : InAppEngine {
        override suspend fun models(): List<ModelInfo> = emptyList()
        override fun chat(modelId: String, history: List<ChatMessage>, message: String): Flow<String> = emptyFlow()

        override suspend fun pullPlan(modelId: String): Result<DownloadPlan> = Result.failure(NotImplementedError())

        override suspend fun pull(modelId: String, onProgress: (Long) -> Unit): Result<Unit> =
            Result.failure(UnsupportedOperationException("no pull in this test"))

        override suspend fun delete(modelId: String): Result<Unit> =
            Result.failure(UnsupportedOperationException("no delete in this test"))
    }

    @AfterTest
    fun reset() {
        ChatTransports.inAppFactory = null
        ChatTransports.active = ChatTransports.server
    }

    @Test
    fun emptyAddressPicksInAppWhenFactorySet() {
        val inApp = InAppChatTransport(FakeEngine())
        ChatTransports.inAppFactory = { inApp }
        ChatTransports.selectFor("")
        assertSame(inApp, ChatTransports.active)
    }

    @Test
    fun emptyAddressPicksServerWithoutFactory() {
        ChatTransports.inAppFactory = null
        ChatTransports.active = InAppChatTransport(FakeEngine())
        ChatTransports.selectFor("")
        assertSame<ChatTransport>(ChatTransports.server, ChatTransports.active)
    }

    @Test
    fun nonEmptyAddressPicksServer() {
        ChatTransports.inAppFactory = { InAppChatTransport(FakeEngine()) }
        ChatTransports.active = InAppChatTransport(FakeEngine())
        ChatTransports.selectFor("192.168.0.2:23100")
        assertSame<ChatTransport>(ChatTransports.server, ChatTransports.active)
    }

    @Test
    fun repeatedEmptyAddressKeepsTheInAppTransport() {
        var made = 0
        ChatTransports.inAppFactory = { made++; InAppChatTransport(FakeEngine()) }
        ChatTransports.selectFor("")
        val first = ChatTransports.active
        ChatTransports.selectFor("")
        assertSame(first, ChatTransports.active)
        assertTrue(made == 1, "the factory runs once while the in-app transport stays active")
    }
}
