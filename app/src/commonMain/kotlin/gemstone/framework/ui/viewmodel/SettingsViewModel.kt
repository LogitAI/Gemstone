package gemstone.framework.ui.viewmodel

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import gemstone.framework.network.ChatTransports
import gemstone.framework.network.InAppChatTransport
import gemstone.framework.network.KeptPrompts
import gemstone.framework.network.http.ModelsApi
import gemstone.framework.network.http.serverSettings
import gemstone.framework.ui.compose.theme.AppColorSet.Companion.ColorSet
import gemstone.framework.ui.compose.theme.ThemeMode
import gemstone.framework.ui.compose.theme.themeSettings


object SettingsViewModel {
    var userInitial by mutableStateOf("CU")
    var userFirstName by mutableStateOf("Chaeun")

    // The settings dialog (SPEC S2.7)
    var dialogOpen by mutableStateOf(false)
        private set
    var addressInput by mutableStateOf("")
    var apiKeyInput by mutableStateOf("")
    var themeInput by mutableStateOf(ThemeMode.System)
    var colorSetInput by mutableStateOf(ColorSet.Black)
    var error by mutableStateOf<String?>(null)
        private set

    /** What the server keeps of prompts on its disk (SPEC S1.12), or null: nothing to show. */
    var keptPrompts by mutableStateOf<KeptPrompts?>(null)
        private set
    private val modelsApi = ModelsApi()

    /** Keeps them from now on, or not, which deletes what is there. Applies at once. */
    fun keepPrompts(on: Boolean) = askPrompts { modelsApi.keepPrompts(on) }

    fun deletePrompts() = askPrompts { modelsApi.deletePrompts() }

    private fun askPrompts(request: suspend () -> Result<KeptPrompts?>) {
        ChatViewModel.runBlocking {
            request().onSuccess { keptPrompts = it }.onFailure { error = it.message }
        }
    }

    fun open() {
        addressInput = serverSettings.addressText
        apiKeyInput = if (serverSettings.keySetAtLaunch) "" else serverSettings.apiKey.orEmpty()
        themeInput = themeSettings.mode
        colorSetInput = themeSettings.colorSet
        error = null
        keptPrompts = null
        // Nothing of it with the engine in the app; a server that does not answer shows nothing here either
        if (ChatTransports.active !is InAppChatTransport) ChatViewModel.runBlocking { keptPrompts = modelsApi.keptPrompts().getOrNull() }
        dialogOpen = true
    }

    /** Applies and persists a theme mode choice immediately (SPEC S2.7). */
    fun selectThemeMode(mode: ThemeMode) {
        themeInput = mode
        themeSettings.save(mode, colorSetInput)
    }

    /** Applies and persists a color set choice immediately (SPEC S2.7). */
    fun selectColorSet(colorSet: ColorSet) {
        colorSetInput = colorSet
        themeSettings.save(themeInput, colorSet)
    }

    fun cancel() {
        dialogOpen = false
    }

    /** Saves and closes, or keeps the dialog open with the error. A change applies at once. */
    fun save() {
        val before = Triple(serverSettings.addressText, serverSettings.address, serverSettings.apiKey)
        error = serverSettings.save(addressInput, apiKeyInput)
        if (error != null) return
        themeSettings.save(themeInput, colorSetInput)
        dialogOpen = false
        if (before != Triple(serverSettings.addressText, serverSettings.address, serverSettings.apiKey)) {
            // An empty address means the in-app transport where the platform has one (SPEC S3.1)
            val previous = gemstone.framework.network.ChatTransports.active
            gemstone.framework.network.ChatTransports.selectFor(serverSettings.addressText)
            if (previous !== gemstone.framework.network.ChatTransports.active) previous.forgetSession()
            // The session belongs to the old server; the model list comes from the new one
            gemstone.framework.network.ChatTransports.active.forgetSession()
            AIModelViewModel.refreshAIModels()
        }
    }
}
