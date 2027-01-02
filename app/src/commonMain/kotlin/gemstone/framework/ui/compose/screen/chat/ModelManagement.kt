package gemstone.framework.ui.compose.screen.chat

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.dp
import gemstone.app.generated.resources.*
import gemstone.app.generated.resources.Res
import gemstone.framework.network.DownloadPlan
import gemstone.framework.network.ModelCheck
import gemstone.framework.network.ModelOffer
import gemstone.framework.network.formatSize
import gemstone.framework.ui.compose.theme.*
import gemstone.framework.ui.viewmodel.AIModelViewModel
import org.jetbrains.compose.resources.stringResource


/** Downloads a chat model by its name, and removes the ones that are there (SPEC S2.5). */
@Composable
internal fun ModelManagement() {
    Column(
        Modifier.fillMaxWidth().padding(horizontal = Dimen.LAYOUT_PADDING, vertical = Dimen.LIST_ELEMENT_SPACING),
        verticalArrangement = Arrangement.spacedBy(Dimen.LIST_ELEMENT_SPACING)
    ) {
        OutlinedTextField(
            value = AIModelViewModel.wantedModel,
            onValueChange = { AIModelViewModel.changeWantedModel(it) },
            modifier = Modifier.fillMaxWidth(),
            placeholder = { Text(stringResource(Res.string.model_name_placeholder)) },
            singleLine = true,
            keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
            keyboardActions = KeyboardActions(onSearch = { AIModelViewModel.checkWantedModel() })
        )
        when (val check = AIModelViewModel.modelCheck) {
            null -> if (AIModelViewModel.wantedModel.isNotBlank()) {
                ActionButton(stringResource(Res.string.model_check)) { AIModelViewModel.checkWantedModel() }
            }
            ModelCheck.Checking -> BodyText(stringResource(Res.string.model_checking))
            is ModelCheck.Failed -> BodyText(check.message)
            is ModelCheck.Ready -> PlanRow(check.plan)
        }
        for (offer in AIModelViewModel.modelOffers.filter { offer -> AIModelViewModel.modelDownloads.none { it.id == offer.id } }) {
            OfferRow(offer)
        }
        for (download in AIModelViewModel.modelDownloads) {
            val percent = (download.fraction * 100).toInt()
            DownloadProgress(
                stringResource(Res.string.model_downloading, download.id, percent), download.fraction, download.cancelling
            ) { AIModelViewModel.cancelDownload(download.id) }
        }
        for (model in AIModelViewModel.availableAIModels.filter { it.downloaded }) {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                BodyText(model.name, modifier = Modifier.weight(1f))
                SecondaryFluxIconButton(
                    onClick = { AIModelViewModel.requestModelRemoval(model) },
                    iconResource = IconResource.Vector(Icons.Default.Delete),
                    iconDescription = stringResource(Res.string.model_remove_desc, model.name),
                    modifier = Modifier,
                    shape = MaterialTheme.shapes.extraLarge,
                    elevation = ButtonDefaults.elevatedButtonElevation(0.dp)
                )
            }
        }
    }
}


/** A model the app proposes: what it is good for, and a button that checks it, or why this device should not have it. */
@Composable
private fun OfferRow(offer: ModelOffer) {
    val text = stringResource(Res.string.model_offer, offer.name, formatSize(offer.downloadSize), formatSize(offer.memory))
    if (offer.enoughMemory) {
        ActionButton(text) { AIModelViewModel.chooseOffer(offer) }
        if (offer.description.isNotBlank()) BodyText(offer.description)
    }
    else BodyText(stringResource(Res.string.model_offer_no_memory, offer.name, formatSize(offer.memory)))
}


/** The button to download the checked model with its size, or why there is none. */
@Composable
private fun PlanRow(plan: DownloadPlan) {
    val size = formatSize(plan.downloadSize)
    val free = formatSize(plan.freeSpace)
    when {
        plan.downloaded -> BodyText(stringResource(Res.string.model_already_downloaded))
        !plan.fits -> BodyText(stringResource(Res.string.model_no_space, size, free))
        else -> {
            BodyText(stringResource(Res.string.model_size, plan.id, size, free))
            ActionButton(stringResource(Res.string.model_download, size)) { AIModelViewModel.downloadModel(plan) }
        }
    }
}


@Composable
private fun ActionButton(text: String, onClick: () -> Unit) {
    BlurredFluxButton(
        onClick = onClick,
        modifier = Modifier.fillMaxWidth(),
        shape = MaterialTheme.shapes.large.copy(Dimen.BIG_BUTTON_CORNER_RADIUS),
        contentPadding = PaddingValues(Dimen.BIG_BUTTON_PADDING)
    ) {
        BodyText(text)
    }
}


/** A download under way: [text], a button to cancel it, and a bar, which moves without end while [fraction] is null. */
@Composable
internal fun DownloadProgress(
    text: String, fraction: Float?, cancelling: Boolean, modifier: Modifier = Modifier, onCancel: () -> Unit
) {
    Column(modifier, verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            BodyText(
                if (cancelling) stringResource(Res.string.assistant_cancelling) else text,
                modifier = Modifier.weight(1f)
            )
            if (!cancelling) SecondaryFluxIconButton(
                onClick = onCancel,
                iconResource = IconResource.Vector(Icons.Default.Close),
                iconDescription = stringResource(Res.string.assistant_cancel_desc),
                modifier = Modifier,
                shape = MaterialTheme.shapes.extraLarge,
                elevation = ButtonDefaults.elevatedButtonElevation(0.dp)
            )
        }
        if (fraction == null) LinearProgressIndicator(Modifier.fillMaxWidth())
        else LinearProgressIndicator(progress = { fraction }, modifier = Modifier.fillMaxWidth())
    }
}
