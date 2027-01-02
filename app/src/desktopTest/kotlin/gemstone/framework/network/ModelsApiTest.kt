package gemstone.framework.network

import com.sun.net.httpserver.HttpServer
import gemstone.framework.network.http.ModelsApi
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import java.io.IOException
import java.net.InetSocketAddress
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue


/** `POST /api/pull` and `DELETE /api/delete` against a local server that answers as Gemstone's does (S1.15). */
class ModelsApiTest {
    private val requests = mutableListOf<String>()
    private var status = 200
    private var answer = ""
    private val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).apply {
        createContext("/") { exchange ->
            requests += "${exchange.requestMethod} ${exchange.requestURI} ${exchange.requestBody.readBytes().decodeToString()}"
            exchange.sendResponseHeaders(status, 0)
            exchange.responseBody.use { it.write(answer.encodeToByteArray()) }
        }
        start()
    }
    private val api = ModelsApi({ ServerAddress.parse("http://127.0.0.1:${server.address.port}") }, { null })

    @AfterTest
    fun stop() = server.stop(0)

    @Test
    fun aPullReportsTheBytesOfAllFilesSoFar() = runBlocking {
        answer = """
            {"status": "pulling manifest"}
            {"status": "pulling a", "digest": "a", "total": 10, "completed": 10}
            {"status": "pulling b", "digest": "b", "total": 90, "completed": 40}
            {"status": "pulling b", "digest": "b", "total": 90, "completed": 90}
            {"status": "success"}
        """.trimIndent()
        val bytes = mutableListOf<Long>()
        assertTrue(api.pull("someone/helper") { bytes += it }.isSuccess)
        assertEquals(listOf(0L, 10L, 50L, 100L, 100L), bytes)
        assertEquals(listOf("""POST /api/pull {"name":"someone/helper"}"""), requests)
    }

    @Test
    fun whatTheServerKeepsOfPromptsIsReadSwitchedAndDeleted() = runBlocking {
        answer = """{"on": true, "available": true, "bytes": 330000000}"""
        assertEquals(KeptPrompts(on = true, available = true, bytes = 330_000_000), api.keptPrompts().getOrThrow())
        answer = """{"on": false, "available": true, "bytes": 0}"""
        assertEquals(KeptPrompts(on = false, available = true, bytes = 0), api.keepPrompts(false).getOrThrow())
        assertEquals(0L, api.deletePrompts().getOrThrow()?.bytes)
        assertEquals(listOf("GET /api/prompts ", """PUT /api/prompts {"on":false}""", "DELETE /api/prompts "), requests)
        status = 404
        assertEquals(null, api.keptPrompts().getOrThrow())  // an older server
        assertTrue(api.keepPrompts(true).isFailure)
    }

    @Test
    fun anErrorInTheStreamAnEarlyEndAndABadStatusAreFailures() = runBlocking {
        answer = """{"error": "no such model"}"""
        assertEquals("no such model", api.pull("x/y").exceptionOrNull()?.message)
        status = 404
        assertEquals("no such model", api.pull("x/y").exceptionOrNull()?.message)
        assertEquals("no such model", api.delete("x/y").exceptionOrNull()?.message)
        status = 200
        answer = """{"status": "pulling a", "digest": "a", "total": 10, "completed": 5}"""
        assertTrue(api.pull("x/y").isFailure)
    }

    @Test
    fun cancellingAPullClosesTheConnectionSoThatTheServerStops() = runBlocking {
        val closed = CountDownLatch(1)
        server.removeContext("/")
        server.createContext("/") { exchange ->
            exchange.sendResponseHeaders(200, 0)
            try {
                repeat(1000) {
                    exchange.responseBody.write("""{"digest": "a", "total": 9000, "completed": $it}
""".encodeToByteArray())
                    exchange.responseBody.flush()
                    Thread.sleep(10)
                }
            } catch (_: IOException) {
                closed.countDown()
            }
        }
        val started = CompletableDeferred<Unit>()
        val pull = launch(Dispatchers.Default) { api.pull("someone/helper") { started.complete(Unit) } }
        started.await()
        pull.cancelAndJoin()
        assertTrue(closed.await(5, TimeUnit.SECONDS))
    }

    @Test
    fun aPullPlanHasTheSizeAndTheFreeSpace() = runBlocking {
        answer = """{"model": "Org/Model", "size": 30, "download_size": 20, "free_space": 19, "downloaded": false}"""
        val plan = api.pullPlan("Org/Model:latest").getOrThrow()
        assertEquals(DownloadPlan("Org/Model", 30, 20, 19, false), plan)
        assertFalse(plan.fits)
        assertTrue(plan.copy(freeSpace = 20).fits)
        assertTrue(requests.single().startsWith("GET /api/pull?model=Org"), requests.single())
        status = 404
        answer = """{"error": "no such model"}"""
        assertEquals("no such model", api.pullPlan("x/y").exceptionOrNull()?.message)
    }

    @Test
    fun deleteNamesTheModel() = runBlocking {
        assertTrue(api.delete("someone/helper").isSuccess)
        assertEquals(listOf("""DELETE /api/delete {"name":"someone/helper"}"""), requests)
    }
}
