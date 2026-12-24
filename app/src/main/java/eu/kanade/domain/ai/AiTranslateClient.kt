package eu.kanade.domain.ai

import android.util.Base64
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import logcat.LogPriority
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import tachiyomi.core.common.util.system.logcat
import uy.kohesive.injekt.Injekt
import uy.kohesive.injekt.api.get
import java.security.MessageDigest
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit

// KMK -->
@Serializable
data class TranslatedRegion(
    val text: String,
    val translatedText: String,
    /** [x_min, y_min, x_max, y_max] in 0..1000 relative coordinates. */
    val bbox: List<Int>,
)

// KMK -->
data class AiTranslateContext(
    val seriesId: String,
    val chapterId: Long?,
    val pageIndex: Int?,
    val seriesTitle: String?,
    val chapterName: String?,
)

@Serializable
private data class PageRequest(
    val image_base64: String,
    val source_lang: String,
    val target_lang: String,
    val regions: Boolean = true,
    val series_id: String? = null,
    val chapter_id: Long? = null,
    val page_index: Int? = null,
    val series_title: String? = null,
    val chapter_name: String? = null,
)
// KMK <--

@Serializable
private data class RegionJson(val text: String, val translated_text: String, val bbox: List<Int>)

@Serializable
private data class PageResponse(val regions: List<RegionJson> = emptyList())

/**
 * Client for the server-side AI translation service (tools/ai-translate).
 * Page image -> OCR + translation on the local llama-swap server.
 */
class AiTranslateClient(
    private val preferences: AiTranslatePreferences,
    private val client: OkHttpClient = Injekt.get<eu.kanade.tachiyomi.network.NetworkHelper>().client
        .newBuilder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(180, TimeUnit.SECONDS)
        .build(),
    private val mlkit: AiTranslateMlkit = AiTranslateMlkit(),
    private val store: AiTranslateStore = AiTranslateStore(),
) {
    private val json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
    }
    private val cache = ConcurrentHashMap<String, List<TranslatedRegion>>()
    private val inFlight = ConcurrentHashMap<String, CompletableDeferred<List<TranslatedRegion>>>()
    private val loadedChapters = ConcurrentHashMap.newKeySet<String>()
    private val chapterLocks = ConcurrentHashMap<String, Any>()

    fun isCachedOrInFlight(imageBytes: ByteArray, context: AiTranslateContext? = null): Boolean {
        val key = cacheKey(imageBytes, context)
        loadChapterIfNeeded(context)
        return cache.containsKey(key) || inFlight.containsKey(key)
    }

    suspend fun translatePage(
        imageBytes: ByteArray,
        context: AiTranslateContext? = null,
    ): List<TranslatedRegion> {
        val key = cacheKey(imageBytes, context)
        loadChapterIfNeeded(context)
        cache[key]?.let { return it }
        val deferred = CompletableDeferred<List<TranslatedRegion>>()
        inFlight.putIfAbsent(key, deferred)?.let { return it.await() }
        val statusId = AiTranslateStatus.enqueue(imageBytes)
        var regions: List<TranslatedRegion> = emptyList()
        try {
            AiTranslateStatus.start(statusId)
            regions = translateImage(imageBytes, context)
            cache[key] = regions
            persist(context, key, regions)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            logcat(LogPriority.ERROR, e)
        } finally {
            AiTranslateStatus.finish(statusId)
            inFlight.remove(key)
            deferred.complete(regions)
        }
        return regions
    }

    private suspend fun translateImage(
        imageBytes: ByteArray,
        context: AiTranslateContext?,
    ): List<TranslatedRegion> {
        if (preferences.engine.get() == AiTranslatePreferences.ENGINE_MLKIT) {
            try {
                return mlkit.translate(
                    imageBytes,
                    preferences.sourceLang.get(),
                    preferences.targetLang.get(),
                )
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                logcat(LogPriority.WARN, e) { "ML Kit translation failed, falling back to server" }
            }
        }
        return fetchPage(imageBytes, context)
    }

    private fun chapterLock(key: String): Any = chapterLocks.computeIfAbsent(key) { Any() }

    private fun loadChapterIfNeeded(context: AiTranslateContext?) {
        val seriesId = context?.seriesId ?: return
        val chapterId = context.chapterId ?: return
        val key = "$seriesId|$chapterId"
        if (loadedChapters.contains(key)) return
        synchronized(chapterLock(key)) {
            if (!loadedChapters.contains(key)) {
                store.load(seriesId, chapterId).forEach { (pageKey, regions) ->
                    cache.putIfAbsent(pageKey, regions)
                }
                loadedChapters.add(key)
            }
        }
    }

    private fun persist(context: AiTranslateContext?, pageKey: String, regions: List<TranslatedRegion>) {
        val seriesId = context?.seriesId ?: return
        val chapterId = context.chapterId ?: return
        val key = "$seriesId|$chapterId"
        synchronized(chapterLock(key)) {
            val pages = store.load(seriesId, chapterId).toMutableMap()
            pages[pageKey] = regions
            store.save(seriesId, chapterId, pages)
        }
    }

    private fun fetchPage(imageBytes: ByteArray, context: AiTranslateContext?): List<TranslatedRegion> {
        val endpoint = preferences.endpoint.get().trimEnd('/')
        val request = Request.Builder()
            .url("$endpoint/v1/translate/page")
            .apply {
                val token = preferences.token.get()
                if (token.isNotBlank()) header("Authorization", "Bearer $token")
            }
            .post(
                json.encodeToString(
                    PageRequest(
                        image_base64 = Base64.encodeToString(imageBytes, Base64.NO_WRAP),
                        source_lang = preferences.sourceLang.get(),
                        target_lang = preferences.targetLang.get(),
                        series_id = context?.seriesId,
                        chapter_id = context?.chapterId,
                        page_index = context?.pageIndex,
                        series_title = context?.seriesTitle,
                        chapter_name = context?.chapterName,
                    ),
                ).toRequestBody("application/json".toMediaType()),
            )
            .build()
        val response = client.newCall(request).execute()
        val body = response.use {
            if (!it.isSuccessful) error("AI translate HTTP ${it.code}")
            it.body?.string().orEmpty()
        }
        return json.decodeFromString<PageResponse>(body).regions
            .filter { it.bbox.size == 4 && it.translated_text.isNotBlank() }
            .map { TranslatedRegion(it.text, it.translated_text, it.bbox) }
    }

    private fun cacheKey(imageBytes: ByteArray, context: AiTranslateContext?): String {
        val contextKey = context?.let { "${it.seriesId}|${it.chapterId}|${it.pageIndex}" } ?: ""
        val prefix = "${preferences.engine.get()}|${preferences.endpoint.get()}|${preferences.sourceLang.get()}|" +
            "${preferences.targetLang.get()}|$contextKey"
        val digest = MessageDigest.getInstance("SHA-256")
            .digest(prefix.toByteArray() + imageBytes)
        return digest.joinToString("") { "%02x".format(it) }
    }
}
// KMK <--
