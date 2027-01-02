package gemstone.framework.network

import java.io.File


/**
 * How many threads the engine computes with (SPEC S3.1): the cores faster than the slowest kind, four at most.
 * Every step ends when its last thread does, so the small cores of a phone would hold the others up. All cores where they are
 * of one kind or do not say how fast they are.
 */
internal fun engineThreads(cpus: File = File("/sys/devices/system/cpu")): Int {
    val speeds = cpus.listFiles { file -> file.name.matches(Regex("cpu\\d+")) }.orEmpty().map { cpu ->
        runCatching { File(cpu, "cpufreq/cpuinfo_max_freq").readText().trim().toLong() }.getOrDefault(0L)
    }
    val slowest = speeds.minOrNull() ?: 0L
    val fast = if (slowest > 0) speeds.count { it > slowest } else 0
    return (if (fast > 0) fast else Runtime.getRuntime().availableProcessors()).coerceIn(1, 4)
}
