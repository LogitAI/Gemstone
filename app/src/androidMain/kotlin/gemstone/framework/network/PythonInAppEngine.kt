package gemstone.framework.network

import gemstone.framework.ui.viewmodel.ChatMessage
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.util.concurrent.atomic.AtomicInteger


/**
 * The two calls the engine needs from the interpreter: run statements in `__main__`, and evaluate one
 * expression there and return its `str()`. [PmpPythonBridge] is Python Multiplatform's; tests use a fake.
 */
interface PythonBridge {
    fun exec(code: String)
    fun eval(expression: String): String
}


/** [PythonBridge] on Python Multiplatform: `Python3.exec` and `Python3.eval(...).toString()` (`str()` of the result). */
object PmpPythonBridge : PythonBridge {
    override fun exec(code: String) = python.multiplatform.ffi.Python3.exec(code)

    override fun eval(expression: String): String =
        python.multiplatform.ffi.Python3.eval(expression).use { it.toString() }
}


/**
 * The in-app engine of SPEC S3.1 on the app's Python (#42): `gemstone_ondevice.configure`, `models` and
 * `chat`, which wrap `gemstone_engine.inapp`. Values cross as JSON text: Kotlin strings go into Python as
 * JSON string literals (valid Python literals), and results come back through `json.dumps`. The chat
 * generator is kept in a `__main__` global per reply and advanced one frame per `eval`, so frames stream as
 * they are produced; the generator is closed (releasing the model lease) however the flow ends.
 * [modelsDir] is the app's HF_HOME, and [quantization] the weight format of each model that needs one, by its
 * Hugging Face id. An assistant model that is downloaded is used where it is faster (`auto`). [start] starts Python, and `configure` follows: once, before the
 * first call, on that call's thread. Other calls wait for it.
 */
class PythonInAppEngine(
    private val python: PythonBridge,
    private val modelsDir: String,
    private val quantization: Map<String, String> = emptyMap(),
    private val start: () -> Unit = {},
) : InAppEngine {
    @Volatile private var configured = false
    private val lock = Any()

    private fun ensureConfigured() {
        if (configured) return
        synchronized(lock) {
            if (configured) return
            start()
            val formats = JsonObject(quantization.mapValues { JsonPrimitive(it.value) })
            python.exec(
                "import json\nimport gemstone_ondevice\n" +
                    "gemstone_ondevice.configure(${literal(modelsDir)}, speculation=\"auto\", quantization=$formats)"
            )
            configured = true
        }
    }

    override suspend fun models(): List<ModelInfo> = withContext(Dispatchers.IO) {
        ensureConfigured()
        parseModels(python.eval("json.dumps(gemstone_ondevice.models())"))
    }

    override suspend fun prepare(modelId: String): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            ensureConfigured()
            python.exec("gemstone_ondevice.prepare(${literal(modelId)})")
        }
    }

    override suspend fun releaseMemory(): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching { if (configured) python.exec("gemstone_ondevice.release_memory()") }  // else nothing is loaded
    }

    override suspend fun offers(): List<ModelOffer> = withContext(Dispatchers.IO) {
        ensureConfigured()
        ModelOffer.parse(python.eval("json.dumps(gemstone_ondevice.offers())"))
    }

    /** `gemstone_ondevice.pull_plan`; a Python exception becomes the failure. */
    override suspend fun pullPlan(modelId: String): Result<DownloadPlan> = withContext(Dispatchers.IO) {
        runCatching {
            ensureConfigured()
            DownloadPlan.parse(python.eval("json.dumps(gemstone_ondevice.pull_plan(${literal(modelId)}))"))
        }
    }

    /** `gemstone_ondevice.pull_steps`: downloads into [modelsDir]; a Python exception becomes the failure. */
    override suspend fun pull(modelId: String, onProgress: (Long) -> Unit): Result<Unit> = withContext(Dispatchers.IO) {
        try {
            ensureConfigured()
            val progress = PullProgress()
            iterate("gemstone_ondevice.pull_steps(${literal(modelId)})") {
                ensureActive()  // cancelled: the iterator is closed, which stops the download
                onProgress(progress.accept(it.toString()))
            }
            Result.success(Unit)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            Result.failure(e)
        }
    }

    /** `gemstone_ondevice.delete`; a Python exception becomes the failure. */
    override suspend fun delete(modelId: String): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            ensureConfigured()
            python.exec("gemstone_ondevice.delete(${literal(modelId)})")
        }
    }

    /** Gives [onItem] each item of the Python [iterator] as JSON, and closes it however this ends. */
    private inline fun iterate(iterator: String, onItem: (JsonElement) -> Unit) {
        val name = "_gemstone_iterator_${counter.incrementAndGet()}"
        python.exec("$name = iter($iterator)")
        try {
            while (true) {
                val item = Json.parseToJsonElement(python.eval("json.dumps(next($name, None))"))
                if (item is JsonNull) break
                onItem(item)
            }
        } finally {
            python.exec("$name.close()\ndel $name")
        }
    }

    override fun chat(modelId: String, history: List<ChatMessage>, message: String): Flow<String> = flow {
        ensureConfigured()
        iterate(
            "gemstone_ondevice.chat(${literal(modelId)}, json.loads(${literal(historyJson(history))}), ${literal(message)})"
        ) { emit(it.jsonPrimitive.content) }
    }.flowOn(Dispatchers.IO)

    companion object {
        private val counter = AtomicInteger()

        /** A Kotlin string as a Python string literal: JSON's escapes are all valid in Python. */
        fun literal(text: String): String = JsonPrimitive(text).toString()

        /** `[{"role", "content"}]`, what `inapp.chat` takes as history. */
        fun historyJson(history: List<ChatMessage>): String =
            JsonArray(history.map { JsonObject(mapOf("role" to JsonPrimitive(it.role), "content" to JsonPrimitive(it.content))) })
                .toString()

        /** `inapp.models()` as JSON: the entries of `GET /api/models` as a list, each with its `id` and `hf_id`. */
        fun parseModels(json: String): List<ModelInfo> = Json.parseToJsonElement(json).jsonArray.map { element ->
            val obj = element.jsonObject
            fun text(key: String) = obj[key]?.jsonPrimitive?.contentOrNull
            ModelInfo.of(text("id") ?: text("hf_id") ?: "", obj)
        }
    }
}
