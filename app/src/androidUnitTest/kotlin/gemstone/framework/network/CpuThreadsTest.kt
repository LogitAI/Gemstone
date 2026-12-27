package gemstone.framework.network

import java.io.File
import java.nio.file.Files
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals


/** The engine's thread count on phones with several kinds of cores (SPEC S3.1). */
class CpuThreadsTest {
    private val cpus: File = Files.createTempDirectory("cpus").toFile()

    @AfterTest
    fun remove() {
        cpus.deleteRecursively()
    }

    private fun threadsWith(vararg speeds: Int?): Int {
        speeds.forEachIndexed { i, speed ->
            val folder = File(cpus, "cpu$i/cpufreq").apply { mkdirs() }
            if (speed != null) File(folder, "cpuinfo_max_freq").writeText("$speed\n")
        }
        File(cpus, "cpufreq").mkdirs()  // not a core
        return engineThreads(cpus)
    }

    @Test
    fun theSmallCoresAreLeftOut() = assertEquals(4, threadsWith(2016000, 2016000, 2016000, 2016000, 2745600, 2745600, 2745600, 3187200))

    @Test
    fun twoFastCoresAreTwoThreads() = assertEquals(2, threadsWith(2000000, 2000000, 2000000, 2000000, 2000000, 2000000, 2400000, 2400000))

    @Test
    fun neverMoreThanFour() = assertEquals(4, threadsWith(2200000, 2200000, 3100000, 3100000, 3100000, 2900000, 2900000, 3300000))

    @Test
    fun coresThatDoNotSayTheirSpeedAreAllCounted() =
        assertEquals(Runtime.getRuntime().availableProcessors().coerceAtMost(4), threadsWith(null, null, 3000000))
}
