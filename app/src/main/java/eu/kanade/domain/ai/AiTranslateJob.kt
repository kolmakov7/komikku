package eu.kanade.domain.ai

import android.app.Notification
import android.content.Context
import android.content.pm.ServiceInfo
import android.os.Build
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.ForegroundInfo
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import eu.kanade.tachiyomi.data.notification.Notifications
import eu.kanade.tachiyomi.util.system.cancelNotification
import eu.kanade.tachiyomi.util.system.notificationBuilder
import eu.kanade.tachiyomi.util.system.notify
import eu.kanade.tachiyomi.util.system.setForegroundSafely
import tachiyomi.core.common.i18n.stringResource
import tachiyomi.i18n.kmk.KMR
import uy.kohesive.injekt.Injekt
import uy.kohesive.injekt.api.get

// KMK -->
class AiTranslateJob(
    private val context: Context,
    workerParams: WorkerParameters,
) : CoroutineWorker(context, workerParams) {
    override suspend fun getForegroundInfo(): ForegroundInfo {
        val state = Injekt.get<AiTranslateBackground>().state.value
        val notification = buildNotification(applicationContext, state)
        return ForegroundInfo(
            Notifications.ID_AI_TRANSLATE_PROGRESS,
            notification,
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
            } else {
                0
            },
        )
    }

    override suspend fun doWork(): Result {
        val background = Injekt.get<AiTranslateBackground>()
        if (!background.hasWork()) return Result.success()
        setForegroundSafely()
        return try {
            val finished = background.processQueue { state ->
                applicationContext.notify(
                    Notifications.ID_AI_TRANSLATE_PROGRESS,
                    buildNotification(applicationContext, state),
                )
            }
            if (finished) Result.success() else Result.retry()
        } finally {
            applicationContext.cancelNotification(Notifications.ID_AI_TRANSLATE_PROGRESS)
        }
    }

    private fun buildNotification(context: Context, state: AiTranslateBackground.State?): Notification {
        return context.notificationBuilder(Notifications.CHANNEL_DOWNLOADER_PROGRESS) {
            setContentTitle(context.stringResource(KMR.strings.translate_notifier_title))
            setSmallIcon(android.R.drawable.stat_sys_download)
            setOngoing(true)
            setOnlyAlertOnce(true)
            val chapter = state?.currentChapterName
            if (chapter != null && state.totalPages > 0) {
                setContentText(
                    context.stringResource(
                        KMR.strings.translate_notifier_text,
                        chapter,
                        state.currentPage,
                        state.totalPages,
                    ),
                )
                setProgress(state.totalPages, state.currentPage, false)
            } else {
                setContentText(context.stringResource(KMR.strings.translate_notifier_preparing))
                setProgress(0, 0, true)
            }
        }.build()
    }

    companion object {
        private const val TAG = "AiTranslate"

        fun start(context: Context) {
            val request = OneTimeWorkRequestBuilder<AiTranslateJob>()
                .addTag(TAG)
                .build()
            WorkManager.getInstance(context)
                .enqueueUniqueWork(TAG, ExistingWorkPolicy.APPEND_OR_REPLACE, request)
        }
    }
}
// KMK <--
