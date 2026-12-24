package eu.kanade.domain.ai

import eu.kanade.tachiyomi.source.model.Page
import eu.kanade.tachiyomi.ui.reader.model.ReaderPage
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import logcat.LogPriority
import tachiyomi.core.common.util.system.logcat
import uy.kohesive.injekt.Injekt
import uy.kohesive.injekt.api.get

// KMK -->
/**
 * Translates the next pages in the background after the active page changes,
 * so their overlays are already cached when the reader reaches them.
 */
object AiTranslatePrefetcher {
    private const val START_DELAY_MS = 1_500L
    private const val PAGE_READY_TIMEOUT_MS = 15_000L

    private data class Request(
        val page: ReaderPage,
        val mangaId: Long?,
        val mangaTitle: String?,
    )

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val wakeups = Channel<Unit>(Channel.CONFLATED)
    private var generation = 0L
    private var latest: Request? = null

    init {
        scope.launch { workerLoop() }
    }

    fun onPageSelected(page: ReaderPage, mangaId: Long? = null, mangaTitle: String? = null) {
        latest = Request(page, mangaId, mangaTitle)
        generation++
        wakeups.trySend(Unit)
    }

    private suspend fun workerLoop() {
        while (true) {
            wakeups.receive()
            while (true) {
                val gen = generation
                val request = latest ?: break
                val preferences = Injekt.get<AiTranslatePreferences>()
                if (!preferences.enabled.get()) break
                val ahead = preferences.prefetchPages.get()
                    .coerceIn(AiTranslatePreferences.PREFETCH_MIN, AiTranslatePreferences.PREFETCH_MAX)
                if (ahead <= 0) break
                val pages = request.page.chapter.pages ?: break
                val start = request.page.index + 1
                if (start >= pages.size) break
                val end = minOf(pages.size, start + ahead)
                val targets = pages.subList(start, end).toList()
                delay(START_DELAY_MS)
                if (generation != gen) continue
                val client = Injekt.get<AiTranslateClient>()
                for (target in targets) {
                    if (generation != gen) break
                    if (target.status !is Page.State.Ready) {
                        val state = withTimeoutOrNull(PAGE_READY_TIMEOUT_MS) {
                            target.statusFlow.first { it is Page.State.Ready }
                        }
                        if (state == null) continue
                    }
                    if (generation != gen) break
                    val bytes = try {
                        target.stream?.invoke()?.use { it.readBytes() }
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        logcat(LogPriority.WARN, e) { "AI prefetch page read failed for page ${target.number}" }
                        null
                    }
                    if (bytes == null || bytes.isEmpty()) continue
                    val context = aiTranslateContext(target, request.mangaId, request.mangaTitle)
                    try {
                        client.translatePage(bytes, context)
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        logcat(LogPriority.WARN, e) { "AI prefetch failed for page ${target.number}" }
                    }
                }
                if (generation == gen) break
            }
        }
    }
}
// KMK <--
