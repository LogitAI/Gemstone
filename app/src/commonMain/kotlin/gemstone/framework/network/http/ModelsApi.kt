package gemstone.framework.network.http

import gemstone.framework.network.DownloadPlan
import gemstone.framework.network.KeptPrompts
import gemstone.framework.network.ModelCatalog
import gemstone.framework.network.ModelOffer
import gemstone.framework.network.PullProgress
import gemstone.framework.network.ServerAddress
import gemstone.framework.network.appHttpClient
import gemstone.framework.network.authorize
import io.ktor.client.request.*
import io.ktor.client.statement.*
import io.ktor.http.*
import io.ktor.utils.io.readLine
import kotlinx.coroutines.CancellationException
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive


class ModelsApi(
    private val address: () -> ServerAddress = { serverSettings.address },
    private val apiKey: () -> String? = { serverSettings.apiKey }
) {
    private val httpClient = appHttpClient()

    /** Fetches `GET /api/models`; failure (server down, bad status, bad JSON) is returned, not thrown. */
    suspend fun fetch(): Result<ModelCatalog> = try {
        val response = httpClient.get(address().httpUrl("/api/models")) { authorize(apiKey()) }
        if (response.status == HttpStatusCode.OK) {
            Result.success(ModelCatalog.parse(response.bodyAsText()))
        } else {
            Result.failure(Exception("Failed to load models: ${response.status}"))
        }
    } catch (e: Exception) {
        Result.failure(e)
    }

    /** The models the server proposes for a download, via `GET /api/offers`; an older server has none. */
    suspend fun offers(): Result<List<ModelOffer>> = request {
        val response = httpClient.get(address().httpUrl("/api/offers")) { authorize(apiKey()) }
        if (response.status == HttpStatusCode.NotFound) emptyList()
        else {
            check(response)
            ModelOffer.parse(response.bodyAsText())
        }
    }

    /** What [pull] would download, and the server's free space, via `GET /api/pull`; returns failure instead of throwing. */
    suspend fun pullPlan(name: String): Result<DownloadPlan> = request {
        val response = httpClient.get(address().httpUrl("/api/pull")) {
            authorize(apiKey())
            parameter("model", name)
        }
        check(response)
        DownloadPlan.parse(response.bodyAsText())
    }

    /**
     * Downloads a model via `POST /api/pull`, giving [onProgress] the bytes so far; returns failure instead of
     * throwing.
     */
    suspend fun pull(name: String, onProgress: (Long) -> Unit = {}): Result<Unit> = request {
        httpClient.preparePost(address().httpUrl("/api/pull")) { json("name" to JsonPrimitive(name)) }.execute { response ->
            check(response)
            val progress = PullProgress()
            val lines = response.bodyAsChannel()
            var finished = false
            while (true) {
                val line = lines.readLine() ?: break
                if (line.isBlank()) continue
                onProgress(progress.accept(line))
                finished = Json.parseToJsonElement(line).jsonObject["status"]?.jsonPrimitive?.content == "success"
            }
            if (!finished) throw IllegalStateException("The download ended early")
        }
    }

    /** Removes a model from the server's store via `DELETE /api/delete`; returns failure instead of throwing. */
    suspend fun delete(name: String): Result<Unit> = request {
        check(httpClient.delete(address().httpUrl("/api/delete")) { json("name" to JsonPrimitive(name)) })
    }

    /** What the server keeps of prompts on its disk, via `GET /api/prompts`; null: an older server, which keeps nothing. */
    suspend fun keptPrompts(): Result<KeptPrompts?> = request {
        val response = httpClient.get(address().httpUrl("/api/prompts")) { authorize(apiKey()) }
        if (response.status == HttpStatusCode.NotFound) null else parsed(response)
    }

    /** Turns that on or off via `PUT /api/prompts`. Off deletes what is there. */
    suspend fun keepPrompts(on: Boolean): Result<KeptPrompts?> = request {
        parsed(httpClient.put(address().httpUrl("/api/prompts")) { json("on" to JsonPrimitive(on)) })
    }

    /** Deletes it via `DELETE /api/prompts`. */
    suspend fun deletePrompts(): Result<KeptPrompts?> = request {
        parsed(httpClient.delete(address().httpUrl("/api/prompts")) { authorize(apiKey()) })
    }

    private suspend fun parsed(response: HttpResponse): KeptPrompts {
        check(response)
        return KeptPrompts.parse(response.bodyAsText())
    }

    private suspend fun <T> request(block: suspend () -> T): Result<T> = try {
        Result.success(block())
    } catch (e: CancellationException) {
        throw e
    } catch (e: Exception) {
        Result.failure(e)
    }

    private fun HttpRequestBuilder.json(vararg fields: Pair<String, JsonPrimitive>) {
        authorize(apiKey())
        contentType(ContentType.Application.Json)
        setBody(JsonObject(mapOf(*fields)).toString())
    }

    /** Throws the server's `error` text when [response] is not a success. */
    private suspend fun check(response: HttpResponse) {
        if (response.status == HttpStatusCode.OK) return
        throw IllegalStateException(runCatching {
            Json.parseToJsonElement(response.bodyAsText()).jsonObject["error"]?.jsonPrimitive?.content
        }.getOrNull() ?: response.status.toString())
    }
}
