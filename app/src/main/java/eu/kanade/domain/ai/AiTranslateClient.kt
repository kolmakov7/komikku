package eu.kanade.domain.ai

import android.util.Base64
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
import java.util.concurrent.TimeUnit

// KMK -->
data class TranslatedRegion(
    val text: String,
    val translatedText: String,
    /** [x_min, y_min, x_max, y_max] in 0..1000 relative coordinates. */
    val bbox: List<Int>,
)

@Serializable
private data class PageRequest(
    val image_base64: String,
    val source_lang: String,
    val target_lang: String,
    val regions: Boolean = true,
)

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
) {
    private val json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
    }
    private val cache = mutableMapOf<String, List<TranslatedRegion>>()

    suspend fun translatePage(imageBytes: ByteArray): List<TranslatedRegion> = runCatching {
        val key = cacheKey(imageBytes)
        cache[key]?.let { return@runCatching it }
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
                    ),
                ).toRequestBody("application/json".toMediaType()),
            )
            .build()
        val response = client.newCall(request).execute()
        val body = response.use {
            if (!it.isSuccessful) error("AI translate HTTP ${it.code}")
            it.body?.string().orEmpty()
        }
        json.decodeFromString<PageResponse>(body).regions
            .filter { it.bbox.size == 4 }
            .map { TranslatedRegion(it.text, it.translated_text, it.bbox) }
            .also { cache[key] = it }
    }.getOrElse {
        logcat(LogPriority.ERROR, it)
        emptyList()
    }

    private fun cacheKey(imageBytes: ByteArray): String {
        val digest = MessageDigest.getInstance("SHA-256")
            .digest("${preferences.sourceLang.get()}|${preferences.targetLang.get()}".toByteArray() + imageBytes)
        return digest.joinToString("") { "%02x".format(it) }
    }
}
// KMK <--
