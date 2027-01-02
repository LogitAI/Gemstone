package gemstone.framework.ui.compose.screen.settings

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import gemstone.app.generated.resources.*
import gemstone.framework.network.KeptPrompts
import gemstone.framework.network.ServerAddress
import gemstone.framework.network.formatSize
import gemstone.framework.network.http.serverSettings
import gemstone.framework.ui.compose.theme.AppColorSet.Companion.ColorSet
import gemstone.framework.ui.compose.theme.ThemeMode
import gemstone.framework.ui.viewmodel.AIModelViewModel
import gemstone.framework.ui.viewmodel.ChatViewModel
import gemstone.framework.ui.viewmodel.NotificationViewModel
import gemstone.framework.ui.viewmodel.SettingsViewModel
import org.jetbrains.compose.resources.stringResource


/** The settings dialog (SPEC S2.7): the server address and the API key. */
@Composable
fun SettingsDialog() {
    if (!SettingsViewModel.dialogOpen) return
    val settings = serverSettings
    val setAtLaunch = stringResource(Res.string.settings_set_at_launch)

    AlertDialog(
        onDismissRequest = { SettingsViewModel.cancel() },
        title = { Text(stringResource(Res.string.settings_title)) },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                OutlinedTextField(
                    value = SettingsViewModel.addressInput,
                    onValueChange = { SettingsViewModel.addressInput = it },
                    label = { Text(stringResource(Res.string.settings_server_address)) },
                    placeholder = { Text("${ServerAddress.DEFAULT_HOST}:${ServerAddress.DEFAULT_PORT}") },
                    supportingText = if (settings.addressSetAtLaunch) ({ Text(setAtLaunch) }) else null,
                    enabled = !settings.addressSetAtLaunch,
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri)
                )
                // The web client sends no key (S2.2), so it has no key field
                if (settings.editable) {
                    OutlinedTextField(
                        value = SettingsViewModel.apiKeyInput,
                        onValueChange = { SettingsViewModel.apiKeyInput = it },
                        label = { Text(stringResource(Res.string.settings_api_key)) },
                        supportingText = when {
                            settings.keySetAtLaunch -> ({ Text(setAtLaunch) })
                            !settings.keyPersistent -> ({ Text(stringResource(Res.string.settings_key_this_run)) })
                            else -> null
                        },
                        enabled = !settings.keySetAtLaunch,
                        singleLine = true,
                        visualTransformation = PasswordVisualTransformation(),
                        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password)
                    )
                }
                // Theme mode (System, Light, Dark) and color set (Black, Blue, Orange), applied at once
                Text(stringResource(Res.string.settings_theme))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    for ((mode, label) in listOf(
                        ThemeMode.System to Res.string.settings_theme_system,
                        ThemeMode.Light to Res.string.settings_theme_light,
                        ThemeMode.Dark to Res.string.settings_theme_dark
                    )) {
                        RadioButton(
                            selected = SettingsViewModel.themeInput == mode,
                            onClick = { SettingsViewModel.selectThemeMode(mode) }
                        )
                        Text(stringResource(label))
                    }
                }
                Text(stringResource(Res.string.settings_color_set))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    for ((colorSet, label) in listOf(
                        ColorSet.Black to Res.string.settings_color_black,
                        ColorSet.Blue to Res.string.settings_color_blue,
                        ColorSet.Orange to Res.string.settings_color_orange
                    )) {
                        RadioButton(
                            selected = SettingsViewModel.colorSetInput == colorSet,
                            onClick = { SettingsViewModel.selectColorSet(colorSet) }
                        )
                        Text(stringResource(label))
                    }
                }
                SettingsViewModel.keptPrompts?.takeIf { it.available || it.bytes > 0 }?.let { KeptPromptsSetting(it) }
                SettingsViewModel.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                TextButton(onClick = { ChatViewModel.requestDeletion(ChatViewModel.DELETE_ALL) }) {
                    Text(stringResource(Res.string.settings_delete_all_chats), color = MaterialTheme.colorScheme.error)
                }
            }
        },
        confirmButton = {
            TextButton(onClick = { SettingsViewModel.save() }) { Text(stringResource(Res.string.settings_save)) }
        },
        dismissButton = {
            TextButton(onClick = { SettingsViewModel.cancel() }) { Text(stringResource(Res.string.settings_cancel)) }
        }
    )
}


/** The switch for what the server keeps of prompts on its disk, its size, and a button that deletes it (SPEC S1.12). */
@Composable
internal fun KeptPromptsSetting(kept: KeptPrompts) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Column(Modifier.weight(1f)) {
            Text(stringResource(Res.string.settings_keep_prompts))
            Text(stringResource(Res.string.settings_keep_prompts_text), style = MaterialTheme.typography.bodySmall)
        }
        Switch(checked = kept.on, enabled = kept.available, onCheckedChange = { SettingsViewModel.keepPrompts(it) })
    }
    if (kept.bytes > 0) {
        TextButton(onClick = { SettingsViewModel.deletePrompts() }) {
            Text(stringResource(Res.string.settings_delete_prompts, formatSize(kept.bytes)), color = MaterialTheme.colorScheme.error)
        }
    }
}


/** Confirms deleting one saved chat or all of them (SPEC S2.6). */
@Composable
fun DeleteChatsDialog() {
    val pending = ChatViewModel.pendingDeletion ?: return
    val all = pending == ChatViewModel.DELETE_ALL
    AlertDialog(
        onDismissRequest = { ChatViewModel.cancelDeletion() },
        title = { Text(stringResource(if (all) Res.string.chat_delete_all_title else Res.string.chat_delete_title)) },
        text = { Text(stringResource(if (all) Res.string.chat_delete_all_text else Res.string.chat_delete_text)) },
        confirmButton = {
            TextButton(onClick = { ChatViewModel.confirmDeletion() }) {
                Text(stringResource(Res.string.chat_delete_confirm), color = MaterialTheme.colorScheme.error)
            }
        },
        dismissButton = {
            TextButton(onClick = { ChatViewModel.cancelDeletion() }) { Text(stringResource(Res.string.settings_cancel)) }
        }
    )
}


/** Confirms removing a downloaded assistant model (SPEC S2.5). It names the model, which can also be one to chat with. */
@Composable
fun RemoveAssistantDialog() {
    val assistant = AIModelViewModel.pendingAssistantRemoval ?: return
    RemovalDialog(
        stringResource(Res.string.assistant_remove_title), stringResource(Res.string.assistant_remove_text, assistant.id),
        onConfirm = { AIModelViewModel.confirmAssistantRemoval() }, onCancel = { AIModelViewModel.cancelAssistantRemoval() }
    )
}


/** Confirms removing a downloaded chat model (SPEC S2.5). */
@Composable
fun RemoveModelDialog() {
    val model = AIModelViewModel.pendingModelRemoval ?: return
    RemovalDialog(
        stringResource(Res.string.model_remove_title), stringResource(Res.string.model_remove_text, model.name),
        onConfirm = { AIModelViewModel.confirmModelRemoval() }, onCancel = { AIModelViewModel.cancelModelRemoval() }
    )
}


@Composable
private fun RemovalDialog(title: String, text: String, onConfirm: () -> Unit, onCancel: () -> Unit) {
    AlertDialog(
        onDismissRequest = onCancel,
        title = { Text(title) },
        text = { Text(text) },
        confirmButton = {
            TextButton(onClick = onConfirm) {
                Text(stringResource(Res.string.chat_delete_confirm), color = MaterialTheme.colorScheme.error)
            }
        },
        dismissButton = {
            TextButton(onClick = onCancel) { Text(stringResource(Res.string.settings_cancel)) }
        }
    )
}


/** Shows recent in-app notifications (SPEC S2.10, #206). */
@Composable
fun NotificationsDialog() {
    if (!NotificationViewModel.dialogOpen) return
    val items = NotificationViewModel.items
    AlertDialog(
        onDismissRequest = { NotificationViewModel.close() },
        title = { Text(stringResource(Res.string.notifications_title)) },
        text = {
            if (items.isEmpty()) {
                Text(stringResource(Res.string.notifications_empty))
            } else {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    for (item in items) {
                        Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                            Text(item.title, style = MaterialTheme.typography.titleSmall)
                            Text(item.message, style = MaterialTheme.typography.bodySmall)
                        }
                    }
                }
            }
        },
        confirmButton = {
            TextButton(onClick = { NotificationViewModel.close() }) {
                Text(stringResource(Res.string.notifications_close))
            }
        },
        dismissButton = if (items.isNotEmpty()) ({
            TextButton(onClick = { NotificationViewModel.clear() }) {
                Text(stringResource(Res.string.notifications_clear))
            }
        }) else null
    )
}
