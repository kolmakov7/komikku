package eu.kanade.domain.ai

import android.app.Application
import kotlinx.serialization.json.Json
import logcat.LogPriority
import tachiyomi.core.common.util.system.logcat
import uy.kohesive.injekt.Injekt
import uy.kohesive.injekt.api.get
import java.io.File
import java.security.MessageDigest

// KMK -->
class AiTranslateStore(
    private val filesDir: File = Injekt.get<Application>().filesDir,
) {
    private val json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
    }
    private val lock = Any()

    private fun chapterFile(seriesId: String, chapterId: Long): File {
        val hash = MessageDigest.getInstance("SHA-256")
            .digest(seriesId.toByteArray())
            .joinToString("") { "%02x".format(it) }
            .take(16)
        return File(File(File(filesDir, "ai-translate"), hash), "$chapterId.json")
    }

    fun load(seriesId: String, chapterId: Long): Map<String, List<TranslatedRegion>> = synchronized(lock) {
        val file = chapterFile(seriesId, chapterId)
        if (!file.isFile) return emptyMap()
        runCatching {
            json.decodeFromString<Map<String, List<TranslatedRegion>>>(file.readText())
        }.getOrElse {
            logcat(LogPriority.WARN, it) { "AI translation store read failed" }
            file.delete()
            emptyMap()
        }
    }

    fun save(seriesId: String, chapterId: Long, pages: Map<String, List<TranslatedRegion>>) {
        synchronized(lock) {
            runCatching {
                val file = chapterFile(seriesId, chapterId)
                file.parentFile?.mkdirs()
                val tmp = File(file.parentFile, "${file.name}.tmp")
                tmp.writeText(json.encodeToString(pages))
                if (!tmp.renameTo(file)) {
                    file.delete()
                    tmp.renameTo(file)
                }
            }.onFailure {
                logcat(LogPriority.WARN, it) { "AI translation store write failed" }
            }
        }
    }
}
// KMK <--
