package eu.kanade.domain.ai

import eu.kanade.tachiyomi.source.model.Page
import eu.kanade.tachiyomi.ui.reader.model.ReaderPage
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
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

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private var job: Job? = null

    fun onPageSelected(page: ReaderPage, mangaId: Long? = null, mangaTitle: String? = null) {
        job?.cancel()
        val preferences = Injekt.get<AiTranslatePreferences>()
        if (!preferences.enabled.get()) return
        val ahead = preferences.prefetchPages.get()
            .coerceIn(AiTranslatePreferences.PREFETCH_MIN, AiTranslatePreferences.PREFETCH_MAX)
        if (ahead <= 0) return
        val pages = page.chapter.pages ?: return
        val start = page.index + 1
        if (start >= pages.size) return
        val end = minOf(pages.size, start + ahead)
        val targets = pages.subList(start, end).toList()
        job = scope.launch {
            // Let the current page's translation request reach the server first.
            delay(START_DELAY_MS)
            val client = Injekt.get<AiTranslateClient>()
            for (target in targets) {
                if (target.status !is Page.State.Ready) {
                    val state = withTimeoutOrNull(PAGE_READY_TIMEOUT_MS) {
                        target.statusFlow.first { it is Page.State.Ready }
                    }
                    if (state == null) continue
                }
                val bytes = runCatching {
                    target.stream?.invoke()?.use { it.readBytes() }
                }.getOrNull() ?: continue
                if (bytes.isEmpty()) continue
                val context = aiTranslateContext(target, mangaId, mangaTitle)
                runCatching { client.translatePage(bytes, context) }
                    .onFailure { logcat(LogPriority.WARN, it) { "AI prefetch failed for page ${target.number}" } }
            }
        }
    }
}
// KMK <--
