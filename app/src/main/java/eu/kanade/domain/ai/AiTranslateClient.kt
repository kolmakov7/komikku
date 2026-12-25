package eu.kanade.domain.ai

import android.util.Base64
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import logcat.LogPriority
import okhttp3.Call
import okhttp3.Callback
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import tachiyomi.core.common.util.system.logcat
import uy.kohesive.injekt.Injekt
import uy.kohesive.injekt.api.get
import java.io.IOException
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
    val model: String? = null,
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
        .readTimeout(600, TimeUnit.SECONDS)
        .callTimeout(620, TimeUnit.SECONDS)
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
        val existing = inFlight.putIfAbsent(key, deferred)
        if (existing != null) {
            return try {
                existing.await()
            } catch (e: CancellationException) {
                if (!currentCoroutineContext().isActive) throw e
                translatePage(imageBytes, context)
            }
        }
        val statusId = AiTranslateStatus.enqueue(imageBytes)
        var regions: List<TranslatedRegion> = emptyList()
        var completed = false
        try {
            AiTranslateStatus.start(statusId)
            regions = translateWithRetry(imageBytes, context)
            cache[key] = regions
            persist(context, key, regions)
            deferred.complete(regions)
            completed = true
        } catch (e: CancellationException) {
            inFlight.remove(key)
            deferred.completeExceptionally(e)
            throw e
        } catch (e: Exception) {
            logcat(LogPriority.ERROR, e)
            deferred.complete(emptyList())
            completed = true
        } finally {
            AiTranslateStatus.finish(statusId)
            inFlight.remove(key)
            if (!completed && !deferred.isCompleted) {
                deferred.complete(emptyList())
            }
        }
        return regions
    }

    suspend fun warmPage(
        imageBytes: ByteArray,
        context: AiTranslateContext? = null,
        force: Boolean = false,
    ) {
        val key = cacheKey(imageBytes, context)
        loadChapterIfNeeded(context)
        if (!force && cache.containsKey(key)) return
        val regions = translateWithRetry(imageBytes, context)
        cache[key] = regions
        persist(context, key, regions)
    }

    private suspend fun translateWithRetry(
        imageBytes: ByteArray,
        context: AiTranslateContext?,
    ): List<TranslatedRegion> {
        var attempt = 0
        while (true) {
            try {
                return translateImage(imageBytes, context)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                attempt++
                val retryable = e !is AiTranslateHttpException ||
                    e.code >= 500 ||
                    e.code == 408 ||
                    e.code == 429
                if (!retryable || attempt >= MAX_TRANSLATE_ATTEMPTS) throw e
                val delayMs = (1000L shl (attempt - 1)).coerceAtMost(8000L)
                logcat(LogPriority.WARN, e) { "AI translation attempt $attempt failed, retrying in ${delayMs}ms" }
                delay(delayMs)
            }
        }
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

    private suspend fun fetchPage(imageBytes: ByteArray, context: AiTranslateContext?): List<TranslatedRegion> {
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
                        model = preferences.model.get().trim().takeIf { it.isNotEmpty() },
                    ),
                ).toRequestBody("application/json".toMediaType()),
            )
            .build()
        val response = client.newCall(request).await()
        val body = response.use {
            if (!it.isSuccessful) throw AiTranslateHttpException(it.code)
            it.body?.string().orEmpty()
        }
        return json.decodeFromString<PageResponse>(body).regions
            .filter { it.bbox.size == 4 && it.translated_text.isNotBlank() }
            .map { TranslatedRegion(it.text, it.translated_text, it.bbox) }
    }

    private suspend fun Call.await(): Response = suspendCancellableCoroutine { continuation ->
        continuation.invokeOnCancellation { cancel() }
        enqueue(
            object : Callback {
                override fun onFailure(call: Call, e: IOException) {
                    if (!continuation.isCancelled) {
                        continuation.resumeWith(Result.failure(e))
                    }
                }

                override fun onResponse(call: Call, response: Response) {
                    if (continuation.isCancelled) {
                        response.close()
                    } else {
                        continuation.resumeWith(Result.success(response))
                    }
                }
            },
        )
    }

    private class AiTranslateHttpException(val code: Int) : IOException("AI translate HTTP $code")

    private companion object {
        const val CACHE_VERSION = "v2"
        const val MAX_TRANSLATE_ATTEMPTS = 6
    }

    private fun cacheKey(imageBytes: ByteArray, context: AiTranslateContext?): String {
        val contextKey = context?.let { "${it.seriesId}|${it.chapterId}|${it.pageIndex}" } ?: ""
        val prefix = "$CACHE_VERSION|${preferences.engine.get()}|${preferences.model.get()}|" +
            "${preferences.endpoint.get()}|${preferences.sourceLang.get()}|" +
            "${preferences.targetLang.get()}|$contextKey"
        val digest = MessageDigest.getInstance("SHA-256")
            .digest(prefix.toByteArray() + imageBytes)
        return digest.joinToString("") { "%02x".format(it) }
    }
}
// KMK <--
