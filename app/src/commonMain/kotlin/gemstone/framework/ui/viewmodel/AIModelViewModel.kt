package gemstone.framework.ui.viewmodel

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import gemstone.framework.network.AssistantInfo
import gemstone.framework.network.AssistantStatus
import gemstone.framework.network.DownloadPlan
import gemstone.framework.network.ModelCatalog
import gemstone.framework.network.ModelCheck
import gemstone.framework.network.ModelDownload
import gemstone.framework.network.ModelInfo
import gemstone.framework.network.ModelOffer
import gemstone.framework.network.http.ModelsApi
import gemstone.framework.network.ChatTransport
import gemstone.framework.network.ChatTransports
import gemstone.framework.network.InAppChatTransport
import gemstone.framework.network.websocket.ChatWebSocketClient
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlin.time.Duration.Companion.seconds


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

    /** Bytes so far of each model being downloaded, by its Hugging Face id. */
    private val downloads = mutableStateMapOf<String, Long>()
    private val cancelledDownloads = mutableStateMapOf<String, Unit>()
    private val downloadJobs = mutableMapOf<String, Job>()
    /** What was known of each chat model when its download started. */
    private val chatDownloads = mutableStateMapOf<String, DownloadPlan>()
    /** The assistant model the user asked to remove, until confirmed or cancelled. */
    var pendingAssistantRemoval by mutableStateOf<AssistantInfo?>(null)
        private set
    /** The chat model the user asked to remove, until confirmed or cancelled. */
    var pendingModelRemoval by mutableStateOf<ModelInfo?>(null)
        private set

    /** Whether the sidebar shows the part to download and remove chat models (SPEC S2.5). */
    var managingModels by mutableStateOf(false)
        private set
    /** The text of the field for the model to download. */
    var wantedModel by mutableStateOf("")
        private set
    /** What is known of [wantedModel], or null when it was not checked. */
    var modelCheck by mutableStateOf<ModelCheck?>(null)
        private set
    private var checkJob: Job? = null
    /** The models to propose for a download (SPEC S2.5); read when the part to manage models is opened. */
    var modelOffers by mutableStateOf(listOf<ModelOffer>())
        private set

    /** What to offer for the assistant model of the selected model, or null (SPEC S2.5). */
    val assistantStatus: AssistantStatus?
        get() = AssistantStatus.of(availableAIModels.firstOrNull { it.id == selectedAIModelOrDefault }, downloads, cancelledDownloads.keys)

    /** The chat models being downloaded. */
    val modelDownloads: List<ModelDownload>
        get() = chatDownloads.values.map {
            val bytes = downloads[it.id] ?: 0L
            ModelDownload(it.id, if (it.size > 0) (bytes.toFloat() / it.size).coerceIn(0f, 1f) else 0f, it.id in cancelledDownloads)
        }

    fun toggleModelManagement() {
        managingModels = !managingModels
        if (managingModels) ChatViewModel.runBlocking { refreshOffers() }
    }

    private suspend fun refreshOffers() {
        val transport = ChatTransports.active
        val result = if (transport is InAppChatTransport) runCatching { transport.offers() } else modelsApi.offers()
        modelOffers = result.getOrDefault(emptyList())
    }

    /** Puts [offer] in the field for the model to download and checks it; the user then downloads it or not. */
    fun chooseOffer(offer: ModelOffer) {
        if (!offer.enoughMemory) return
        changeWantedModel(offer.id)
        checkWantedModel()
    }

    fun changeWantedModel(name: String) {
        checkJob?.cancel()
        wantedModel = name
        modelCheck = null
    }

    /** Asks for the size of [wantedModel] and the free space, where the models are. Nothing is downloaded. */
    fun checkWantedModel() {
        val name = wantedModel.trim()
        if (name.isEmpty()) return
        checkJob?.cancel()
        modelCheck = ModelCheck.Checking
        val transport = ChatTransports.active
        checkJob = ChatViewModel.runBlocking {
            val result = if (transport is InAppChatTransport) transport.pullPlan(name) else modelsApi.pullPlan(name)
            ensureActive()  // the name changed meanwhile
            modelCheck = result.fold({ ModelCheck.Ready(it) }, { ModelCheck.Failed(it.message ?: "The model could not be checked") })
        }
    }

    /** Downloads the chat model of [plan], unless it is there, does not fit or is being downloaded. */
    fun downloadModel(plan: DownloadPlan) {
        if (plan.downloaded || !plan.fits || plan.id in downloads) return
        chatDownloads[plan.id] = plan
        changeWantedModel("")
        download(plan.id)
    }

    /** Downloads [assistant] where the models are (the server or this device) and refreshes the list. */
    fun downloadAssistant(assistant: AssistantInfo) = download(assistant.id)

    private fun download(id: String) {
        if (id in downloads) return
        downloads[id] = 0L
        val transport = ChatTransports.active
        val job = ChatViewModel.runBlocking {
            try {
                val progress = { bytes: Long -> downloads[id] = bytes }
                val result = if (transport is InAppChatTransport) transport.pull(id, progress) else modelsApi.pull(id, progress)
                NotificationViewModel.notifyModelDownload(id, result.isSuccess, result.exceptionOrNull()?.message)
                if (result.isSuccess) applyCatalog(fetchCatalog())
            } catch (e: CancellationException) {
                withContext(NonCancellable) { discardDownload(transport, id) }
                throw e
            }
        }
        downloadJobs[id] = job
        job.invokeOnCompletion {  // also when it was cancelled before it began
            downloadJobs.remove(id)
            cancelledDownloads.remove(id)
            chatDownloads.remove(id)
            downloads.remove(id)
        }
    }

    /** Stops the download of the model [id] and removes what it had. */
    fun cancelDownload(id: String) {
        val job = downloadJobs[id] ?: return
        cancelledDownloads[id] = Unit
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
        remove(assistant.id)
    }

    fun requestModelRemoval(model: ModelInfo) {
        pendingModelRemoval = model
    }

    fun cancelModelRemoval() {
        pendingModelRemoval = null
    }

    /** Removes the chat model of [pendingModelRemoval] and refreshes the list. */
    fun confirmModelRemoval() {
        val model = pendingModelRemoval ?: return
        pendingModelRemoval = null
        remove(model.id)
    }

    private fun remove(id: String) {
        val transport = ChatTransports.active
        ChatViewModel.runBlocking {
            val result = if (transport is InAppChatTransport) transport.delete(id) else modelsApi.delete(id)
            result.exceptionOrNull()?.let { NotificationViewModel.notifyModelRemovalFailed(id, it.message) }
            applyCatalog(fetchCatalog())
        }
    }

    private suspend fun applyCatalog(result: Result<ModelCatalog>) {
        if (managingModels) refreshOffers()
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
        prepareModel()
    }

    /** Before a message sent right after the start: which models the device has, once Python is up (SPEC S3.1). */
    suspend fun awaitDeviceModels() {
        if (ChatTransports.active is InAppChatTransport && availableAIModels.isEmpty()) applyCatalog(fetchCatalog())
    }

    /** How long the app keeps the model after it left the screen. */
    internal var backgroundGrace = 30.seconds
    private var leaving: Job? = null

    /** The app is on the screen again: the model it gave back is loaded again before the next message. */
    fun onForeground() {
        leaving?.cancel()
        leaving = null
        prepareModel()
    }

    /** The app left the screen: after [backgroundGrace] it gives the memory of its model back. */
    fun onBackground() {
        leaving?.cancel()
        leaving = ChatViewModel.runBlocking {
            delay(backgroundGrace)
            prepared = null
            releaseMemory()
        }
    }

    /** The device runs short of memory: the model goes, unless it is answering, and comes back with a message. */
    fun onLowMemory() {
        ChatViewModel.runBlocking { releaseMemory() }
    }

    private suspend fun releaseMemory() {
        (ChatTransports.active as? InAppChatTransport)?.releaseMemory()
    }

    private var prepared: Pair<ChatTransport, String>? = null

    /**
     * Loads the model the next message goes to, once, while the user still types (SPEC S3.1). On a server, which
     * others use too, nothing is loaded before it is asked for. A failure shows with the first message.
     */
    private fun prepareModel() {
        val transport = ChatTransports.active as? InAppChatTransport ?: return
        val id = selectedAIModelOrDefault
        if (availableAIModels.none { it.id == id } || prepared == transport to id) return
        prepared = transport to id
        ChatViewModel.runBlocking {
            transport.prepare(id).onFailure { println("WARNING: $id could not be loaded ahead: ${it.message}") }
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
            prepareModel()
        }
    }
    fun deselectAIModel() {
        if (selectedAIModel.isEmpty()) return
        selectedAIModel = ""
        selectedAIModelDescription = defaultAIModelDescription
        ChatViewModel.runBlocking {
            initializeModel(ChatTransports.active)
        }
        prepareModel()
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
