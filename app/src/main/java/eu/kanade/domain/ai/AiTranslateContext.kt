package eu.kanade.domain.ai

import eu.kanade.tachiyomi.ui.reader.model.ReaderPage

// KMK -->
fun aiTranslateContext(page: ReaderPage, mangaId: Long?, mangaTitle: String?): AiTranslateContext? {
    val seriesId = mangaId?.toString()
        ?: mangaTitle?.trim()?.takeIf { it.isNotEmpty() }?.let { "title:$it" }
        ?: return null
    val chapter = page.chapter.chapter
    return AiTranslateContext(
        seriesId = seriesId,
        chapterId = chapter.id,
        pageIndex = page.index,
        seriesTitle = mangaTitle,
        chapterName = chapter.name,
    )
}
// KMK <--
