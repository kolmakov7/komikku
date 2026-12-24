package eu.kanade.domain.ai

import android.graphics.BitmapFactory
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.common.model.DownloadConditions
import com.google.mlkit.nl.translate.TranslateLanguage
import com.google.mlkit.nl.translate.Translation
import com.google.mlkit.nl.translate.Translator
import com.google.mlkit.nl.translate.TranslatorOptions
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.TextRecognizer
import com.google.mlkit.vision.text.chinese.ChineseTextRecognizerOptions
import com.google.mlkit.vision.text.japanese.JapaneseTextRecognizerOptions
import com.google.mlkit.vision.text.korean.KoreanTextRecognizerOptions
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlin.math.roundToInt

// KMK -->
class AiTranslateMlkit {
    private val mutex = Mutex()
    private var recognizer: TextRecognizer? = null
    private var recognizerLang: String? = null
    private var translator: Translator? = null
    private var translatorFrom: String? = null
    private var translatorTo: String? = null

    suspend fun translate(imageBytes: ByteArray, sourceLang: String, targetLang: String): List<TranslatedRegion> =
        mutex.withLock {
            withContext(Dispatchers.IO) {
                val bitmap = BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size) ?: return@withContext emptyList()
                try {
                    val textRecognizer = ensureRecognizer(sourceLang)
                    val result = Tasks.await(textRecognizer.process(InputImage.fromBitmap(bitmap, 0)))
                    val width = bitmap.width.toFloat()
                    val height = bitmap.height.toFloat()
                    if (width <= 0f || height <= 0f) return@withContext emptyList()
                    val blocks = result.textBlocks.mapNotNull { block ->
                        val bounds = block.boundingBox ?: return@mapNotNull null
                        val text = block.text.trim()
                        if (!isDialogue(text)) return@mapNotNull null
                        val bbox = listOf(
                            (bounds.left * 1000f / width).roundToInt().coerceIn(0, 1000),
                            (bounds.top * 1000f / height).roundToInt().coerceIn(0, 1000),
                            (bounds.right * 1000f / width).roundToInt().coerceIn(0, 1000),
                            (bounds.bottom * 1000f / height).roundToInt().coerceIn(0, 1000),
                        )
                        if (bbox[2] <= bbox[0] || bbox[3] <= bbox[1]) null else text to bbox
                    }
                    if (blocks.isEmpty()) return@withContext emptyList()
                    val languagePairTranslator =
                        if (sourceLang == targetLang) null else ensureTranslator(sourceLang, targetLang)
                    blocks.map { (text, bbox) ->
                        val translated = languagePairTranslator?.let { translateText(it, text) } ?: text
                        TranslatedRegion(text, translated, bbox)
                    }
                } finally {
                    bitmap.recycle()
                }
            }
        }

    private fun ensureRecognizer(lang: String): TextRecognizer {
        if (recognizer != null && recognizerLang == lang) return recognizer!!
        recognizer?.close()
        recognizer = createRecognizer(lang)
        recognizerLang = lang
        return recognizer!!
    }

    private fun createRecognizer(lang: String): TextRecognizer = when {
        lang.startsWith("zh") -> TextRecognition.getClient(ChineseTextRecognizerOptions.Builder().build())
        lang == "ja" -> TextRecognition.getClient(JapaneseTextRecognizerOptions.Builder().build())
        lang == "ko" -> TextRecognition.getClient(KoreanTextRecognizerOptions.Builder().build())
        else -> TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
    }

    private fun ensureTranslator(sourceLang: String, targetLang: String): Translator {
        if (translator != null && translatorFrom == sourceLang && translatorTo == targetLang) return translator!!
        translator?.close()
        translator = null
        translatorFrom = null
        translatorTo = null
        val source = translateLanguage(sourceLang)
        val target = translateLanguage(targetLang)
        val client = Translation.getClient(
            TranslatorOptions.Builder()
                .setSourceLanguage(source)
                .setTargetLanguage(target)
                .build(),
        )
        try {
            Tasks.await(client.downloadModelIfNeeded(DownloadConditions.Builder().build()))
        } catch (e: Exception) {
            client.close()
            throw e
        }
        translator = client
        translatorFrom = sourceLang
        translatorTo = targetLang
        return client
    }

    private fun translateLanguage(lang: String): String {
        if (lang.startsWith("zh")) return TranslateLanguage.CHINESE
        return TranslateLanguage.fromLanguageTag(lang) ?: error("ML Kit does not support language $lang")
    }

    private fun translateText(client: Translator, text: String): String {
        val translated = Tasks.await(client.translate(text))
        return translated.takeIf { it.isNotBlank() } ?: text
    }

    private fun isDialogue(text: String): Boolean {
        if (text.length <= 1 || text.none { it.isLetter() }) return false
        return !WATERMARK_RE.containsMatchIn(text)
    }

    companion object {
        private val WATERMARK_RE = Regex(
            "hivetoon|1stkissmanga|kaynscan|smanqa|toonily|discord|invite you to join|" +
                "translations?\\s*credits?\\s*goes?|ko-fi|kofi|patreon|shadoman|support me on|" +
                "https?://|www\\.|asurascans|asura\\.gg|reaper\\s*scans|flame\\s*scans|" +
                "manhuatop|manhuaplus|\\b[\\w-]+\\.(?:com|org|net|gg|me|io|xyz|site|to)\\b",
            RegexOption.IGNORE_CASE,
        )
    }
}
// KMK <--
