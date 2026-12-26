package gemstone.framework.ui

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.size
import androidx.compose.ui.Modifier
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.runComposeUiTest
import androidx.compose.ui.unit.dp
import gemstone.framework.network.AssistantInfo
import gemstone.framework.network.ChatTransports
import gemstone.framework.network.DownloadPlan
import gemstone.framework.network.InAppChatTransport
import gemstone.framework.network.InAppEngine
import gemstone.framework.network.ModelInfo
import gemstone.framework.ui.compose.screen.chat.SideScreen
import gemstone.framework.ui.compose.screen.settings.RemoveAssistantDialog
import gemstone.framework.ui.compose.theme.GemstoneTheme
import gemstone.framework.ui.viewmodel.AIModelViewModel
import gemstone.framework.ui.viewmodel.ChatMessage
import gemstone.framework.ui.viewmodel.NotificationViewModel
import gemstone.framework.ui.viewmodel.webSocketClient
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.emptyFlow
import kotlin.test.AfterTest
import kotlin.test.Test


/** SPEC S2.5 (#324): the sidebar's row for the drafter of the selected model, from the button to its removal. */
@OptIn(ExperimentalTestApi::class)
class AssistantRowTest {
    private class Engine : InAppEngine {
        @Volatile var stored = false
        val arrived = CompletableDeferred<Unit>()

        override suspend fun models(): List<ModelInfo> =
            listOf(ModelInfo("big", "Big", "", listOf(AssistantInfo("someone/helper", 191_311_092, stored)), "auto"))

        override fun chat(modelId: String, history: List<ChatMessage>, message: String): Flow<String> = emptyFlow()

        override suspend fun pullPlan(modelId: String): Result<DownloadPlan> = Result.failure(NotImplementedError())

        override suspend fun pull(modelId: String, onProgress: (Long) -> Unit): Result<Unit> {
            onProgress(47_900_000)
            arrived.await()
            stored = true
            return Result.success(Unit)
        }

        override suspend fun delete(modelId: String): Result<Unit> {
            stored = false
            return Result.success(Unit)
        }
    }

    @AfterTest
    fun reset() {
        ChatTransports.active = webSocketClient
        AIModelViewModel.availableAIModels = emptyList()
        NotificationViewModel.clear()
    }

    private fun ComposeUiTest.waitForText(text: String) =
        waitUntil(text, 10_000) { runCatching { onNodeWithText(text).assertExists() }.isSuccess }

    @Test
    fun theDrafterIsDownloadedShownAndRemoved() = runComposeUiTest {
        val engine = Engine()
        ChatTransports.active = InAppChatTransport(engine)
        setContent {
            GemstoneTheme {
                Column(Modifier.size(400.dp, 800.dp)) { SideScreen(sideBarMode = false) }
                RemoveAssistantDialog()
            }
        }
        val button = "Download helper model for faster replies (191 MB)"
        waitForText(button)
        onNodeWithText(button).performClick()
        waitForText("Downloading helper model... 25%")
        onNodeWithContentDescription("Cancel the download").performClick()
        waitForText(button)
        onNodeWithText(button).performClick()
        waitForText("Downloading helper model... 25%")
        engine.arrived.complete(Unit)
        waitForText("Helper model for faster replies is ready")

        onNodeWithContentDescription("Remove the helper model").performClick()
        waitForText("This deletes someone/helper where your models are stored. Replies still work without it.")
        onNodeWithText("Delete").performClick()
        waitForText(button)
    }
}
