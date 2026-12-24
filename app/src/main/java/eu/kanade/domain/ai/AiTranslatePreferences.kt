package eu.kanade.domain.ai

import tachiyomi.core.common.preference.Preference
import tachiyomi.core.common.preference.PreferenceStore

// KMK -->
class AiTranslatePreferences(
    preferenceStore: PreferenceStore,
) {
    val enabled: Preference<Boolean> = preferenceStore.getBoolean("kmk_ai_translate_enabled", false)
    val endpoint: Preference<String> = preferenceStore.getString("kmk_ai_translate_endpoint", "https://ext.ooosh.ru/ai-translate")
    val token: Preference<String> = preferenceStore.getString("kmk_ai_translate_token", "")
    val sourceLang: Preference<String> = preferenceStore.getString("kmk_ai_translate_source_lang", "en")
    val targetLang: Preference<String> = preferenceStore.getString("kmk_ai_translate_target_lang", "ru")
    val prefetchPages: Preference<Int> = preferenceStore.getInt("kmk_ai_translate_prefetch_pages", 3)
    val engine: Preference<String> = preferenceStore.getString("kmk_ai_translate_engine", ENGINE_SERVER)
    val model: Preference<String> = preferenceStore.getString("kmk_ai_translate_model", "")

    companion object {
        const val ENGINE_SERVER = "server"
        const val ENGINE_MLKIT = "mlkit"
        const val PREFETCH_MIN = 0
        const val PREFETCH_MAX = 10
        // ISO 639-1 codes accepted by the translate server (tools/ai-translate).
        val sourceLanguages = listOf("ja" to "Japanese", "en" to "English", "ko" to "Korean", "zh-Hans" to "Chinese (Simplified)", "fr" to "French", "de" to "German", "es" to "Spanish")
        val targetLanguages = listOf("ru" to "Russian", "en" to "English", "ja" to "Japanese", "ko" to "Korean", "de" to "German", "fr" to "French", "es" to "Spanish", "zh-Hans" to "Chinese (Simplified)")
    }
}
// KMK <--
