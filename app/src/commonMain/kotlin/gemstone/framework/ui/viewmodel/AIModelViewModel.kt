package gemstone.framework.ui.viewmodel

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import gemstone.framework.network.AssistantInfo
import gemstone.framework.network.AssistantStatus
import gemstone.framework.network.ModelCatalog
import gemstone.framework.network.ModelInfo
import gemstone.framework.network.http.ModelsApi
import gemstone.framework.network.ChatTransport
import gemstone.framework.network.ChatTransports
import gemstone.framework.network.InAppChatTransport
import gemstone.framework.network.websocket.ChatWebSocketClient
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext


/** The server transport (S1.4); [ChatTransports.active] is the one in use (S3.1). */
val webSocketClient: ChatWebSocketClient get() = ChatTransports.server


object AIModelViewModel {
    /** Server alias used when no model list is known (server unreachable). */
    private const val FALLBACK_MODEL_ID = ModelCatalog.DEFAULT_ALIAS
    private const val FALLBACK_DESCRIPTION = "Default model"

    private val modelsApi = ModelsApi()

    /** Id sent when no model is selected; set from the server's `default` alias. */
    var defaultAIModel by mutableStateOf(FALLBACK_MODEL_ID)
    var defaultAIModelDescription by mutableStateOf(FALLBACK_DESCRIPTION)

    var selectedAIModel by mutableStateOf("")
    var selectedAIModelDescription by mutableStateOf(defaultAIModelDescription)
    var availableAIModels by mutableStateOf(listOf<ModelInfo>())
    /** True when the last model-list request failed (the sidebar then shows only "All"). */
    var modelsUnavailable by mutableStateOf(false)
    val selectedAIModelOrDefault
        get() = selectedAIModel.ifEmpty { defaultAIModel }

    /** Loads the model list from the active transport; safe to call again as a refresh. Never throws. */
    fun refreshAIModels() {
        ChatViewModel.runBlocking {
            applyCatalog(fetchCatalog())
        }
    }

    /** The server's list, or the models stored on the device for the in-app transport (S3.2: no request). */
    private suspend fun fetchCatalog(): Result<ModelCatalog> = when (val transport = ChatTransports.active) {
        is InAppChatTransport -> runCatching {
            val models = transport.models()
            ModelCatalog(models, models.firstOrNull()?.id)
        }
        else -> modelsApi.fetch()
    }

    /** Bytes so far of each assistant model being downloaded, by its id. */
    private val assistantDownloads = mutableStateMapOf<String, Long>()
    private val cancelledDownloads = mutableStateMapOf<String, Unit>()
    private val assistantJobs = mutableMapOf<String, Job>()
    /** The assistant model the user asked to remove, until confirmed or cancelled. */
    var pendingAssistantRemoval by mutableStateOf<AssistantInfo?>(null)
        private set

    /** What to offer for the assistant model of the selected model, or null (SPEC S2.5). */
    val assistantStatus: AssistantStatus?
        get() = AssistantStatus.of(availableAIModels.firstOrNull { it.id == selectedAIModelOrDefault }, assistantDownloads, cancelledDownloads.keys)

    /** Downloads [assistant] where the models are (the server or this device) and refreshes the list. */
    fun downloadAssistant(assistant: AssistantInfo) {
        if (assistant.id in assistantDownloads) return
        assistantDownloads[assistant.id] = 0L
        val transport = ChatTransports.active
        val job = ChatViewModel.runBlocking {
            try {
                val progress = { bytes: Long -> assistantDownloads[assistant.id] = bytes }
                val result = if (transport is InAppChatTransport) transport.pull(assistant.id, progress)
                    else modelsApi.pull(assistant.id, progress)
                NotificationViewModel.notifyModelDownload(assistant.id, result.isSuccess, result.exceptionOrNull()?.message)
                if (result.isSuccess) applyCatalog(fetchCatalog())
            } catch (e: CancellationException) {
                withContext(NonCancellable) { discardDownload(transport, assistant.id) }
                throw e
            }
        }
        assistantJobs[assistant.id] = job
        job.invokeOnCompletion {  // also when it was cancelled before it began
            assistantJobs.remove(assistant.id)
            cancelledDownloads.remove(assistant.id)
            assistantDownloads.remove(assistant.id)
        }
    }

    /** Stops the download of [assistant] and removes what it had. */
    fun cancelAssistantDownload(assistant: AssistantInfo) {
        val job = assistantJobs[assistant.id] ?: return
        cancelledDownloads[assistant.id] = Unit
        job.cancel()
    }

    /** Removes the files of the stopped download [id], which would only take up space. */
    private suspend fun discardDownload(transport: ChatTransport, id: String) {
        // The failure to expect is that nothing was stored yet
        if (transport is InAppChatTransport) transport.delete(id) else {
            delay(1_000)  // the server notices the closed connection within half a second
            modelsApi.delete(id)
        }
        applyCatalog(fetchCatalog())
    }

    fun requestAssistantRemoval(assistant: AssistantInfo) {
        pendingAssistantRemoval = assistant
    }

    fun cancelAssistantRemoval() {
        pendingAssistantRemoval = null
    }

    /** Removes the assistant model of [pendingAssistantRemoval] and refreshes the list. */
    fun confirmAssistantRemoval() {
        val assistant = pendingAssistantRemoval ?: return
        pendingAssistantRemoval = null
        val transport = ChatTransports.active
        ChatViewModel.runBlocking {
            val result = if (transport is InAppChatTransport) transport.delete(assistant.id) else modelsApi.delete(assistant.id)
            result.exceptionOrNull()?.let { NotificationViewModel.notifyModelRemovalFailed(assistant.id, it.message) }
            applyCatalog(fetchCatalog())
        }
    }

    /** Pulls [modelName] on the server (`POST /api/pull`) or, on the in-app transport, onto the device (S3.1), notifies on completion or failure, and refreshes the list. */
    fun pullModel(modelName: String) {
        val trimmed = modelName.trim()
        if (trimmed.isEmpty()) return
        val transport = ChatTransports.active
        ChatViewModel.runBlocking {
            val result = if (transport is InAppChatTransport) transport.pull(trimmed) else modelsApi.pull(trimmed)
            if (result.isSuccess) {
                NotificationViewModel.notifyModelDownload(trimmed, success = true)
                applyCatalog(fetchCatalog())
            } else {
                NotificationViewModel.notifyModelDownload(
                    trimmed,
                    success = false,
                    detail = result.exceptionOrNull()?.message
                )
            }
        }
    }

    private fun applyCatalog(result: Result<ModelCatalog>) {
        val catalog = result.getOrNull()
        if (catalog == null) {
            println("ERROR: Failed to load model list: ${result.exceptionOrNull()?.message}")
            modelsUnavailable = true
            return
        }
        modelsUnavailable = false
        availableAIModels = catalog.models
        val default = catalog.models.firstOrNull { it.id == catalog.defaultId }
        defaultAIModel = default?.id ?: FALLBACK_MODEL_ID
        defaultAIModelDescription = default?.name ?: FALLBACK_DESCRIPTION
        val selected = catalog.models.firstOrNull { it.id == selectedAIModel }
        if (selected == null) {
            selectedAIModel = ""
            selectedAIModelDescription = defaultAIModelDescription
        } else {
            selectedAIModelDescription = selected.name
        }
    }

    fun selectAIModel(model: ModelInfo) {
        if (selectedAIModel == model.id) return
        if (model in availableAIModels) {
            selectedAIModel = model.id
            selectedAIModelDescription = model.name
            ChatViewModel.runBlocking {
                initializeModel(ChatTransports.active, model.id)
            }
        }
    }
    fun deselectAIModel() {
        if (selectedAIModel.isEmpty()) return
        selectedAIModel = ""
        selectedAIModelDescription = defaultAIModelDescription
        ChatViewModel.runBlocking {
            initializeModel(ChatTransports.active)
        }
    }
    suspend fun initializeModel(
        client: ChatTransport,
        model: String = defaultAIModel,
        failureCallback: () -> Unit = {}
    ) {
        client.deleteSession()
        val result = client.createSession(model)
        if (!result.isSuccess) {
            println("ERROR: Failed to create WebSocket session: ${result.exceptionOrNull()?.message}")
            failureCallback()
        }
    }
}
