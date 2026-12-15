package gemstone.framework.network

import gemstone.framework.ui.viewmodel.ChatMessage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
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
 * [modelsDir] is the app's HF_HOME; `configure` runs once, before the first call.
 */
class PythonInAppEngine(
    private val python: PythonBridge,
    private val modelsDir: String,
) : InAppEngine {
    @Volatile private var configured = false
    private val lock = Any()

    private fun ensureConfigured() {
        if (configured) return
        synchronized(lock) {
            if (configured) return
            python.exec("import json\nimport gemstone_ondevice\ngemstone_ondevice.configure(${literal(modelsDir)})")
            configured = true
        }
    }

    override suspend fun models(): List<ModelInfo> = withContext(Dispatchers.IO) {
        ensureConfigured()
        parseModels(python.eval("json.dumps(gemstone_ondevice.models())"))
    }

    /** `gemstone_ondevice.pull`: downloads into [modelsDir]; a Python exception becomes the failure. */
    override suspend fun pull(modelId: String): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            ensureConfigured()
            python.exec("gemstone_ondevice.pull(${literal(modelId)})")
        }
    }

    override fun chat(modelId: String, history: List<ChatMessage>, message: String): Flow<String> = flow {
        ensureConfigured()
        val name = "_gemstone_chat_${counter.incrementAndGet()}"
        python.exec(
            "$name = iter(gemstone_ondevice.chat(${literal(modelId)}, " +
                "json.loads(${literal(historyJson(history))}), ${literal(message)}))"
        )
        try {
            while (true) {
                val frame = Json.parseToJsonElement(python.eval("json.dumps(next($name, None))"))
                if (frame is JsonNull) break
                emit(frame.jsonPrimitive.content)
            }
        } finally {
            python.exec("$name.close()\ndel $name")
        }
    }.flowOn(Dispatchers.IO)

    companion object {
        private val counter = AtomicInteger()

        /** A Kotlin string as a Python string literal: JSON's escapes are all valid in Python. */
        fun literal(text: String): String = JsonPrimitive(text).toString()

        /** `[{"role", "content"}]`, what `inapp.chat` takes as history. */
        fun historyJson(history: List<ChatMessage>): String =
            JsonArray(history.map { JsonObject(mapOf("role" to JsonPrimitive(it.role), "content" to JsonPrimitive(it.content))) })
                .toString()

        /** `inapp.models()` as JSON: dicts with `id`, `hf_id`, `model_name`, `model_description`. */
        fun parseModels(json: String): List<ModelInfo> = Json.parseToJsonElement(json).jsonArray.map { element ->
            val obj = element.jsonObject
            fun text(key: String) = obj[key]?.jsonPrimitive?.contentOrNull
            val id = text("id") ?: text("hf_id") ?: ""
            ModelInfo(id, text("model_name") ?: text("hf_id") ?: id, text("model_description") ?: "")
        }
    }
}
