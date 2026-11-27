package com.coverquotes.widget

import android.content.Context
import androidx.glance.appwidget.updateAll
import androidx.work.CoroutineWorker
import androidx.work.ExistingPeriodicWorkPolicy
import androidx.work.PeriodicWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import com.coverquotes.data.QuoteRepo
import java.util.concurrent.TimeUnit

class RotateWorker(ctx: Context, params: WorkerParameters) : CoroutineWorker(ctx, params) {
    override suspend fun doWork(): Result {
        QuoteRepo.next(applicationContext)
        QuoteWidget().updateAll(applicationContext)
        return Result.success()
    }
}

object Scheduler {
    private const val NAME = "rotate_quote"

    /** minutes = 0 thì tắt tự đổi. replace=false giữ lịch cũ nếu đã có. */
    fun apply(ctx: Context, minutes: Int, replace: Boolean = true) {
        val wm = WorkManager.getInstance(ctx)
        if (minutes <= 0) {
            wm.cancelUniqueWork(NAME)
            return
        }
        val m = minutes.coerceAtLeast(15).toLong()
        val req = PeriodicWorkRequestBuilder<RotateWorker>(m, TimeUnit.MINUTES)
            .setInitialDelay(m, TimeUnit.MINUTES)
            .build()
        wm.enqueueUniquePeriodicWork(
            NAME,
            if (replace) ExistingPeriodicWorkPolicy.CANCEL_AND_REENQUEUE else ExistingPeriodicWorkPolicy.KEEP,
            req,
        )
    }
}
