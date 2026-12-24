package eu.kanade.domain.ai

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlin.math.ceil
import kotlin.math.max

// KMK -->
/**
 * Tracks pending AI translation work in "parrots" (estimated from image size)
 * and the number of finished/total pages in the current batch.
 */
object AiTranslateStatus {
    data class State(
        val remainingParrots: Int = 0,
        val peakParrots: Int = 0,
        val activeJobs: Int = 0,
        val completedJobs: Int = 0,
        val totalJobs: Int = 0,
    )

    private class Job(val weight: Int)

    private val lock = Any()
    private val jobs = LinkedHashMap<Long, Job>()
    private var nextId = 1L
    private var peak = 0
    private var completed = 0
    private var total = 0

    private val _state = MutableStateFlow(State())
    val state: StateFlow<State> = _state.asStateFlow()

    fun weightFor(imageBytes: ByteArray): Int = max(5, imageBytes.size / 20_000)

    fun enqueue(imageBytes: ByteArray): Long {
        val weight = weightFor(imageBytes)
        synchronized(lock) {
            if (jobs.isEmpty()) {
                peak = 0
                completed = 0
                total = 0
            }
            val id = nextId++
            jobs[id] = Job(weight)
            total++
            publishLocked()
            return id
        }
    }

    fun start(id: Long) = Unit

    fun finish(id: Long) {
        synchronized(lock) {
            if (jobs.remove(id) != null) {
                completed++
            }
            if (jobs.isEmpty()) {
                peak = 0
                completed = 0
                total = 0
            }
            publishLocked()
        }
    }

    private fun publishLocked() {
        val remaining = jobs.values.sumOf { it.weight.toDouble() }
        val parrots = ceil(remaining).toInt().coerceAtLeast(if (jobs.isEmpty()) 0 else 1)
        if (jobs.isNotEmpty()) {
            peak = max(peak, parrots)
        }
        _state.value = State(
            remainingParrots = if (jobs.isEmpty()) 0 else parrots,
            peakParrots = peak,
            activeJobs = jobs.size,
            completedJobs = if (jobs.isEmpty()) 0 else completed,
            totalJobs = if (jobs.isEmpty()) 0 else total,
        )
    }
}
// KMK <--
