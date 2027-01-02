package gemstone.framework.ui

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.size
import androidx.compose.ui.Modifier
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.hasSetTextAction
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextReplacement
import androidx.compose.ui.test.runComposeUiTest
import androidx.compose.ui.unit.dp
import gemstone.framework.network.ChatTransports
import gemstone.framework.network.DownloadPlan
import gemstone.framework.network.InAppChatTransport
import gemstone.framework.network.InAppEngine
import gemstone.framework.network.ModelInfo
import gemstone.framework.network.ModelOffer
import gemstone.framework.ui.compose.screen.chat.SideScreen
import gemstone.framework.ui.compose.screen.settings.RemoveModelDialog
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
import kotlin.test.assertEquals


/** SPEC S2.5 (#328): a chat model by its name, from the check of its size to its removal. */
@OptIn(ExperimentalTestApi::class)
class ModelManagementTest {
    private class Engine : InAppEngine {
        @Volatile var stored = false
        var pulls = 0
        val arrived = CompletableDeferred<Unit>()

        override suspend fun models(): List<ModelInfo> =
            if (stored) listOf(ModelInfo("org/big", "Big", "", downloaded = true)) else emptyList()

        override fun chat(modelId: String, history: List<ChatMessage>, message: String): Flow<String> = emptyFlow()

        override suspend fun offers(): List<ModelOffer> = listOf(
            ModelOffer("org/big", "Big", "Recommended for Korean", 3_530_000_000, 7_000_000_000, true),
            ModelOffer("org/huge", "Huge", "", 60_000_000_000, 64_000_000_000, false),
        ).filter { it.id != "org/big" || !stored }

        override suspend fun pullPlan(modelId: String): Result<DownloadPlan> = when (modelId) {
            "org/big" -> Result.success(DownloadPlan("org/big", 3_530_000_000, 3_530_000_000, 20_000_000_000, stored))
            "org/huge" -> Result.success(DownloadPlan("org/huge", 60_000_000_000, 60_000_000_000, 20_000_000_000, false))
            else -> Result.failure(Exception("model '$modelId' not found on the Hugging Face Hub"))
        }

        override suspend fun pull(modelId: String, onProgress: (Long) -> Unit): Result<Unit> {
            pulls++
            onProgress(1_765_000_000)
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
        if (AIModelViewModel.managingModels) AIModelViewModel.toggleModelManagement()
        AIModelViewModel.changeWantedModel("")
        AIModelViewModel.availableAIModels = emptyList()
        NotificationViewModel.clear()
    }

    private fun ComposeUiTest.waitForText(text: String) =
        waitUntil(text, 10_000) { runCatching { onNodeWithText(text).assertExists() }.isSuccess }

    private fun ComposeUiTest.check(name: String) {
        onNode(hasSetTextAction()).performTextReplacement(name)
        waitForText("Check the size")
        onNodeWithText("Check the size").performClick()
    }

    @Test
    fun anOfferIsCheckedByAButtonAndMarkedWithoutEnoughMemory() = runComposeUiTest {
        val engine = Engine()
        ChatTransports.active = InAppChatTransport(engine)
        setContent {
            GemstoneTheme { Column(Modifier.size(400.dp, 800.dp)) { SideScreen(sideBarMode = false) } }
        }
        onNodeWithContentDescription("Model Settings").performClick()
        waitForText("Huge needs 64.0 GB of memory, more than there is")
        onNodeWithText("Recommended for Korean").assertExists()
        onNodeWithText("Big: 3.5 GB to download, needs 7.0 GB of memory").performClick()
        waitForText("org/big: 3.5 GB to download, 20.0 GB free")
        assertEquals(0, engine.pulls)
    }

    @Test
    fun aModelIsCheckedDownloadedCancelledAndRemoved() = runComposeUiTest {
        val engine = Engine()
        ChatTransports.active = InAppChatTransport(engine)
        setContent {
            GemstoneTheme {
                Column(Modifier.size(400.dp, 800.dp)) { SideScreen(sideBarMode = false) }
                RemoveModelDialog()
            }
        }
        onNodeWithContentDescription("Model Settings").performClick()
        check("org/none")
        waitForText("model 'org/none' not found on the Hugging Face Hub")
        check("org/huge")
        waitForText("Not enough space: this model needs 60.0 GB and 20.0 GB is free")
        check(" org/big ")
        waitForText("org/big: 3.5 GB to download, 20.0 GB free")
        assertEquals(0, engine.pulls)

        onNodeWithText("Download (3.5 GB)").performClick()
        waitForText("org/big: 50%")
        onNodeWithContentDescription("Cancel the download").performClick()
        waitUntil("the cancelled download is gone", 10_000) { AIModelViewModel.modelDownloads.isEmpty() }

        check("org/big")
        waitForText("Download (3.5 GB)")
        onNodeWithText("Download (3.5 GB)").performClick()
        waitForText("org/big: 50%")
        engine.arrived.complete(Unit)
        waitUntil("the model", 10_000) { runCatching { onNodeWithContentDescription("Remove Big").assertExists() }.isSuccess }
        check("org/big")
        waitForText("This model is already downloaded")

        onNodeWithContentDescription("Remove Big").performClick()
        waitForText("This deletes Big where your models are stored. Your chats stay.")
        onNodeWithText("Delete").performClick()
        waitUntil("no model", 10_000) { AIModelViewModel.availableAIModels.isEmpty() }
    }
}
