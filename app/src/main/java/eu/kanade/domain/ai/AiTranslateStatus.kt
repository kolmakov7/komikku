package eu.kanade.domain.ai

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlin.math.ceil
import kotlin.math.max

// KMK -->
/**
 * Tracks the pending AI translation workload in "parrots" (complexity units
 * estimated from the image size). New requests add weight, active requests
 * drain smoothly, and completed requests remove their remaining weight.
 */
object AiTranslateStatus {
    data class State(
        val remainingParrots: Int = 0,
        val peakParrots: Int = 0,
        val activeJobs: Int = 0,
    )

    private class Job(var weight: Int, var remaining: Float) {
        var running = false
        var lastTickNanos = 0L
    }

    private val lock = Any()
    private val jobs = LinkedHashMap<Long, Job>()
    private var nextId = 1L
    private var peak = 0

    private val _state = MutableStateFlow(State())
    val state: StateFlow<State> = _state.asStateFlow()

    init {
        CoroutineScope(SupervisorJob() + Dispatchers.Default).launch {
            while (true) {
                delay(100)
                tick()
            }
        }
    }

    fun weightFor(imageBytes: ByteArray): Int = max(5, imageBytes.size / 20_000)

    fun enqueue(imageBytes: ByteArray): Long {
        val weight = weightFor(imageBytes)
        synchronized(lock) {
            val id = nextId++
            jobs[id] = Job(weight, weight.toFloat())
            publishStateLocked()
            return id
        }
    }

    fun start(id: Long) {
        synchronized(lock) {
            val job = jobs[id] ?: return
            job.running = true
            job.lastTickNanos = System.nanoTime()
            publishStateLocked()
        }
    }

    fun finish(id: Long) {
        synchronized(lock) {
            jobs.remove(id)
            if (jobs.isEmpty()) peak = 0
            publishStateLocked()
        }
    }

    private fun tick() {
        synchronized(lock) {
            val now = System.nanoTime()
            var changed = false
            for (job in jobs.values) {
                if (!job.running) continue
                val dtSeconds = ((now - job.lastTickNanos).coerceAtLeast(0L)) / 1_000_000_000f
                job.lastTickNanos = now
                if (dtSeconds <= 0f) continue
                val estimatedSeconds = max(4f, job.weight * 0.55f)
                val rate = job.weight / estimatedSeconds
                val before = job.remaining
                job.remaining = (job.remaining - rate * dtSeconds).coerceAtLeast(1f)
                if (job.remaining != before) changed = true
            }
            if (changed) publishStateLocked()
        }
    }

    private fun publishStateLocked() {
        val remaining = jobs.values.sumOf { it.remaining.toDouble() }
        val total = ceil(remaining).toInt().coerceAtLeast(if (jobs.isEmpty()) 0 else 1)
        if (jobs.isNotEmpty()) peak = max(peak, total)
        _state.value = State(
            remainingParrots = if (jobs.isEmpty()) 0 else total,
            peakParrots = peak,
            activeJobs = jobs.size,
        )
    }
}
// KMK <--
