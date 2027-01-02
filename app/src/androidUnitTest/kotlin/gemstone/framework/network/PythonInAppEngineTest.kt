package gemstone.framework.network

import gemstone.framework.ui.viewmodel.ChatMessage
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue


/**
 * SPEC S3.1 (#42): the Kotlin half of the Python in-app engine, without an interpreter. A fake
 * [PythonBridge] stands in for Python Multiplatform and answers the expressions the engine evaluates
 * with what `gemstone_ondevice` would return, encoded as JSON.
 */
class PythonInAppEngineTest {
    private class FakePython(private val frames: List<String>, private val json: Boolean = false) : PythonBridge {
        val executed = mutableListOf<String>()
        val evaluated = mutableListOf<String>()
        private var next = 0

        override fun exec(code: String) {
            executed += code
        }

        override fun eval(expression: String): String {
            evaluated += expression
            return when {
                "models()" in expression -> """[{"id": "smollm2-135m-instruct", "hf_id": "HuggingFaceTB/SmolLM2-135M-Instruct",
                    "model_name": "SmolLM2 135M Instruct", "model_description": "small"},
                    {"id": "bare", "hf_id": "x/bare"}]"""
                "next(" in expression -> if (next < frames.size) frames[next++].let { if (json) it else Json.encodeToString(it) } else "null"
                else -> error("unexpected expression $expression")
            }
        }
    }

    @Test
    fun modelsAreParsedFromTheDictsOfInappModels() = runBlocking {
        val python = FakePython(emptyList())
        val models = PythonInAppEngine(python, "/data/hf").models()
        assertEquals(
            listOf(
                ModelInfo("smollm2-135m-instruct", "SmolLM2 135M Instruct", "small"),
                ModelInfo("bare", "x/bare", ""),
            ),
            models,
        )
    }

    @Test
    fun configureRunsOnceWithTheModelDirectory() = runBlocking {
        val python = FakePython(emptyList())
        val engine = PythonInAppEngine(python, "/data/it's/hf")
        engine.models()
        engine.models()
        val configures = python.executed.filter { "configure(" in it }
        assertEquals(1, configures.size, python.executed.toString())
        assertTrue("(\"/data/it's/hf\", speculation=\"auto\", quantization={})" in configures.single(), configures.single())
    }

    @Test
    fun pythonStartsOnceBeforeTheFirstCallAndAModelIsPrepared() = runBlocking {
        val python = FakePython(emptyList())
        var starts = 0
        val engine = PythonInAppEngine(python, "/data/hf", start = {
            assertEquals(emptyList(), python.executed)
            starts++
        })
        assertEquals(0, starts)
        assertTrue(engine.prepare("x/big").isSuccess)
        engine.models()
        assertEquals(1, starts)
        assertEquals("gemstone_ondevice.prepare(\"x/big\")", python.executed.last())
    }

    @Test
    fun theFormatOfAModelIsPassedByItsName() = runBlocking {
        val python = FakePython(emptyList())
        PythonInAppEngine(python, "/data/hf", mapOf("x/big" to "q4_0")).models()
        assertTrue(python.executed.any { "quantization={\"x/big\":\"q4_0\"}" in it }, python.executed.toString())
    }

    @Test
    fun aCancelledPullClosesItsIteratorAndIsNoResult() = runBlocking {
        val python = FakePython(List(100_000) { """{"digest": "a", "total": 9, "completed": 1}""" }, json = true)
        val started = CompletableDeferred<Unit>()
        var result: Result<Unit>? = null
        val pull = launch(Dispatchers.Default) { result = PythonInAppEngine(python, "/data/hf").pull("x/helper") { started.complete(Unit) } }
        started.await()
        pull.cancelAndJoin()
        assertEquals(null, result)
        assertTrue(".close()" in python.executed.last(), python.executed.last())
    }

    @Test
    fun aPullReportsItsBytesAndClosesItsIteratorAlsoWhenItFails() = runBlocking {
        val steps = listOf("""{"digest": "a", "total": 9, "completed": 9}""", """{"digest": "b", "total": 5, "completed": 3}""")
        val python = FakePython(steps, json = true)
        val bytes = mutableListOf<Long>()
        assertTrue(PythonInAppEngine(python, "/data/hf").pull("x/helper") { bytes += it }.isSuccess)
        assertEquals(listOf(9L, 12L), bytes)
        assertTrue(python.executed.any { "pull_steps(\"x/helper\")" in it }, python.executed.toString())
        assertTrue(".close()" in python.executed.last(), python.executed.last())

        val failing = FakePython(listOf("""{"error": "offline"}"""), json = true)
        assertTrue(PythonInAppEngine(failing, "/data/hf").pull("x/helper") {}.isFailure)
        assertTrue(".close()" in failing.executed.last(), failing.executed.last())
    }

    @Test
    fun chatStreamsEveryFrameUntilTheGeneratorEnds() = runBlocking {
        val frames = listOf("<think>", "a \"quoted\"\nline", "</think>", "Paris", "<EOS>")
        val python = FakePython(frames)
        val history = listOf(ChatMessage("user", "hi"), ChatMessage("assistant", "hello"))
        val out = PythonInAppEngine(python, "/data/hf").chat("smollm2-135m-instruct", history, "Capital?").toList()
        assertEquals(frames, out)
        val start = python.executed.single { "chat(" in it }
        assertTrue("\"smollm2-135m-instruct\"" in start && "\"Capital?\"" in start, start)
        assertTrue(python.executed.any { "del " in it }, "the generator is released: ${python.executed}")
    }

    @Test
    fun historyIsEncodedAsRoleAndContentDicts() {
        val encoded = PythonInAppEngine.historyJson(listOf(ChatMessage("user", "hi"), ChatMessage("assistant", "yo")))
        val list = Json.parseToJsonElement(encoded).jsonArray
        assertEquals(listOf("user", "assistant"), list.map { it.jsonObject["role"]!!.jsonPrimitive.content })
        assertEquals(listOf("hi", "yo"), list.map { it.jsonObject["content"]!!.jsonPrimitive.content })
    }
}
