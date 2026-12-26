package gemstone.framework.network

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.longOrNull


/**
 * One model offered by the server. [id] is the server id (lowercase, e.g. `qwen3`). [assistants] are the
 * models that can draft for it, the preferred one first, and [speculation] whether the engine uses one that
 * is downloaded: `off`, `on` or `auto` (SPEC S1.18).
 */
data class ModelInfo(
    val id: String,
    val name: String,
    val description: String,
    val assistants: List<AssistantInfo> = emptyList(),
    val speculation: String = "off",
) {
    companion object {
        /** The model [id] from its JSON entry, as `GET /api/models` and `inapp.models()` give it. */
        fun of(id: String, entry: JsonObject): ModelInfo {
            fun JsonObject.text(key: String) = (this[key] as? JsonPrimitive)?.contentOrNull
            return ModelInfo(
                id,
                entry.text("model_name") ?: entry.text("hf_id") ?: id,
                entry.text("model_description") ?: "",
                (entry["assistants"] as? JsonArray).orEmpty().mapNotNull { element ->
                    val assistant = element as? JsonObject ?: return@mapNotNull null
                    AssistantInfo(
                        assistant.text("hf_id") ?: return@mapNotNull null,
                        assistant.text("download_size")?.toLongOrNull() ?: 0,
                        assistant.text("downloaded") == "true",
                    )
                },
                entry.text("speculation") ?: "off",
            )
        }
    }
}


/** A small model that drafts for a larger one, which makes its replies faster. [downloadSize] is in bytes. */
data class AssistantInfo(val id: String, val downloadSize: Long, val downloaded: Boolean)


/** What the app offers for the assistant model of a chat model (SPEC S2.5). */
sealed interface AssistantStatus {
    data class Available(val assistant: AssistantInfo) : AssistantStatus
    /** [fraction] is from 0 to 1, or null while the size is not known. [cancelling]: the user stopped it. */
    data class Downloading(val assistant: AssistantInfo, val fraction: Float?, val cancelling: Boolean = false) : AssistantStatus
    data class Downloaded(val assistant: AssistantInfo) : AssistantStatus

    companion object {
        /**
         * The status for [model], where [downloads] has the bytes so far of each download under way, and
         * [cancelling] the ones among them that the user stopped. Null
         * when there is nothing to offer: no assistant is known, or the engine would not use it.
         */
        fun of(model: ModelInfo?, downloads: Map<String, Long>, cancelling: Collection<String> = emptyList()): AssistantStatus? {
            if (model == null || model.speculation == "off") return null
            model.assistants.firstOrNull { it.id in downloads }?.let {
                val size = it.downloadSize
                val fraction = if (size > 0) (downloads.getValue(it.id).toFloat() / size).coerceIn(0f, 1f) else null
                return Downloading(it, fraction, it.id in cancelling)
            }
            model.assistants.firstOrNull { it.downloaded }?.let { return Downloaded(it) }
            return model.assistants.firstOrNull()?.let { Available(it) }
        }
    }
}


/** Adds up the progress events of a pull (`POST /api/pull`, `inapp.pull_steps`): one JSON object each. */
class PullProgress {
    private val completed = mutableMapOf<String, Long>()

    /** The bytes so far, over all files, after [event]. Throws when the event is an error. */
    fun accept(event: String): Long {
        val fields = Json.parseToJsonElement(event).jsonObject
        fields["error"]?.let { throw IllegalStateException(it.jsonPrimitive.content) }
        val file = fields["digest"]?.jsonPrimitive?.contentOrNull
        val bytes = fields["completed"]?.jsonPrimitive?.longOrNull
        if (file != null && bytes != null) completed[file] = bytes
        return completed.values.sum()
    }
}


/** [bytes] for a button: "191 MB", "1.5 GB". */
fun formatSize(bytes: Long): String {
    val megabytes = (bytes + 500_000) / 1_000_000
    if (megabytes < 1000) return "$megabytes MB"
    val tenths = (bytes + 50_000_000) / 100_000_000
    return "${tenths / 10}.${tenths % 10} GB"
}


/**
 * The server's `GET /api/models` answer. The `default` alias is not listed in [models]; it only
 * decides [defaultId] (the id of the model it points at, matched by `model_name`).
 */
data class ModelCatalog(val models: List<ModelInfo>, val defaultId: String?) {
    companion object {
        const val DEFAULT_ALIAS = "default"

        /** Parses `{ "<id>": {"model_name": ..., "model_description": ...}, ... }`. Throws on invalid JSON. */
        fun parse(body: String): ModelCatalog {
            val root = Json.parseToJsonElement(body).jsonObject
            val all = root.entries.map { (id, value) ->
                ModelInfo.of(id, value as? JsonObject ?: JsonObject(emptyMap()))
            }
            val models = all.filter { it.id != DEFAULT_ALIAS }
            val alias = all.firstOrNull { it.id == DEFAULT_ALIAS }
            val defaultId = (alias?.let { a -> models.firstOrNull { it.name == a.name } } ?: models.firstOrNull())?.id
            return ModelCatalog(models, defaultId)
        }
    }
}
