package eu.kanade.domain.ai

import android.app.Application
import eu.kanade.tachiyomi.data.download.DownloadManager
import eu.kanade.tachiyomi.data.download.DownloadProvider
import eu.kanade.tachiyomi.util.lang.compareToCaseInsensitiveNaturalOrder
import eu.kanade.tachiyomi.util.system.activeNetworkState
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import logcat.LogPriority
import mihon.core.archive.archiveReader
import tachiyomi.core.common.util.system.ImageUtil
import tachiyomi.core.common.util.system.logcat
import tachiyomi.domain.chapter.model.Chapter
import tachiyomi.domain.manga.model.Manga
import tachiyomi.domain.source.service.SourceManager
import uy.kohesive.injekt.Injekt
import uy.kohesive.injekt.api.get

// KMK -->
enum class AiTranslateMode {
    MISSING,
    ALL,
}

object AiTranslateBackground {
    data class State(
        val isRunning: Boolean = false,
        val currentChapterName: String? = null,
        val currentPage: Int = 0,
        val totalPages: Int = 0,
        val queuedChapters: Int = 0,
        val completedChapters: Int = 0,
        val totalChapters: Int = 0,
    )

    private data class Task(
        val manga: Manga,
        val chapter: Chapter,
        val mode: AiTranslateMode,
    )

    private class OfflineException : Exception()

    private val lock = Any()
    private val queue = mutableListOf<Task>()
    private val _state = MutableStateFlow(State())
    val state: StateFlow<State> = _state.asStateFlow()

    fun hasWork(): Boolean = synchronized(lock) { queue.isNotEmpty() }

    fun enqueue(manga: Manga, chapters: List<Chapter>, mode: AiTranslateMode) {
        if (chapters.isEmpty()) return
        val context = Injekt.get<Application>()
        synchronized(lock) {
            var added = 0
            for (chapter in chapters) {
                val index = queue.indexOfFirst { it.chapter.id == chapter.id && it.manga.id == manga.id }
                if (index >= 0) {
                    val old = queue[index]
                    if (mode == AiTranslateMode.ALL) {
                        queue[index] = old.copy(mode = AiTranslateMode.ALL)
                    }
                } else {
                    queue.add(Task(manga, chapter, mode))
                    added++
                }
            }
            _state.update {
                it.copy(
                    isRunning = true,
                    queuedChapters = queue.size,
                    totalChapters = if (it.isRunning) it.totalChapters + added else added,
                    completedChapters = if (it.isRunning) it.completedChapters else 0,
                )
            }
        }
        AiTranslateJob.start(context)
    }

    suspend fun processQueue(onProgress: (State) -> Unit): Boolean {
        val context = Injekt.get<Application>()
        val client = Injekt.get<AiTranslateClient>()
        val sourceManager = Injekt.get<SourceManager>()
        val downloadProvider = Injekt.get<DownloadProvider>()
        val downloadManager = Injekt.get<DownloadManager>()
        while (true) {
            currentCoroutineContext().ensureActive()
            val task = synchronized(lock) { queue.firstOrNull() } ?: break
            if (!context.activeNetworkState().isOnline) {
                _state.update { it.copy(isRunning = false, currentChapterName = null) }
                onProgress(_state.value)
                return false
            }
            _state.update {
                it.copy(
                    isRunning = true,
                    currentChapterName = task.chapter.name,
                    currentPage = 0,
                    totalPages = 0,
                    queuedChapters = synchronized(lock) { queue.size },
                )
            }
            onProgress(_state.value)
            try {
                translateChapter(
                    task,
                    context,
                    client,
                    sourceManager,
                    downloadProvider,
                    downloadManager,
                ) { page, total ->
                    _state.update { it.copy(currentPage = page, totalPages = total) }
                    onProgress(_state.value)
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: OfflineException) {
                _state.update { it.copy(isRunning = false, currentChapterName = null) }
                onProgress(_state.value)
                return false
            } catch (e: Exception) {
                logcat(LogPriority.WARN, e) { "Background translation failed: ${task.chapter.name}" }
            }
            synchronized(lock) {
                queue.removeAll { it.chapter.id == task.chapter.id && it.manga.id == task.manga.id }
            }
            _state.update {
                it.copy(
                    completedChapters = it.completedChapters + 1,
                    queuedChapters = synchronized(lock) { queue.size },
                    currentChapterName = null,
                    currentPage = 0,
                    totalPages = 0,
                )
            }
            onProgress(_state.value)
        }
        val empty = synchronized(lock) {
            if (queue.isEmpty()) {
                _state.update {
                    it.copy(
                        isRunning = false,
                        currentChapterName = null,
                        currentPage = 0,
                        totalPages = 0,
                        queuedChapters = 0,
                        totalChapters = 0,
                        completedChapters = 0,
                    )
                }
                true
            } else {
                false
            }
        }
        if (empty) onProgress(_state.value)
        return empty
    }

    private suspend fun translateChapter(
        task: Task,
        context: Application,
        client: AiTranslateClient,
        sourceManager: SourceManager,
        downloadProvider: DownloadProvider,
        downloadManager: DownloadManager,
        onPage: (Int, Int) -> Unit,
    ) {
        val source = sourceManager.get(task.manga.source) ?: return
        val chapterDir = downloadProvider.findChapterDir(
            task.chapter.name,
            task.chapter.scanlator,
            task.chapter.url,
            task.manga.ogTitle,
            source,
        ) ?: return
        if (chapterDir.isFile) {
            val archive = chapterDir.archiveReader(context)
            try {
                archive.useEntries { entries ->
                    val pages = entries
                        .filter { it.isFile && ImageUtil.isImage(it.name) { archive.getInputStream(it.name)!! } }
                        .sortedWith { a, b -> a.name.compareToCaseInsensitiveNaturalOrder(b.name) }
                        .toList()
                    pages.forEachIndexed { index, entry ->
                        ensureOnlineAndActive(context)
                        onPage(index + 1, pages.size)
                        val bytes = archive.getInputStream(entry.name)!!.use { it.readBytes() }
                        translatePageBytes(client, bytes, task, index)
                    }
                }
            } finally {
                archive.close()
            }
        } else {
            val pages = downloadManager.buildPageList(source, task.manga, task.chapter)
            pages.forEachIndexed { index, page ->
                ensureOnlineAndActive(context)
                onPage(index + 1, pages.size)
                val uri = page.uri ?: return@forEachIndexed
                val bytes = context.contentResolver.openInputStream(uri)?.use { it.readBytes() }
                    ?: return@forEachIndexed
                translatePageBytes(client, bytes, task, index)
            }
        }
    }

    private suspend fun ensureOnlineAndActive(context: Application) {
        currentCoroutineContext().ensureActive()
        if (!context.activeNetworkState().isOnline) throw OfflineException()
    }

    private suspend fun translatePageBytes(
        client: AiTranslateClient,
        bytes: ByteArray,
        task: Task,
        pageIndex: Int,
    ) {
        val translateContext = AiTranslateContext(
            seriesId = task.manga.id.toString(),
            chapterId = task.chapter.id,
            pageIndex = pageIndex,
            seriesTitle = task.manga.title,
            chapterName = task.chapter.name,
        )
        client.warmPage(bytes, translateContext, force = task.mode == AiTranslateMode.ALL)
    }
}
// KMK <--
