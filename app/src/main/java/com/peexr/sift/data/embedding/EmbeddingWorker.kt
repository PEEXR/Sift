package com.peexr.sift.data.embedding

import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.content.pm.ServiceInfo
import android.net.Uri
import android.os.Build
import android.os.SystemClock
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingPeriodicWorkPolicy
import androidx.work.ExistingWorkPolicy
import androidx.work.ForegroundInfo
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.Operation
import androidx.work.PeriodicWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import com.peexr.sift.SiftApplication
import java.util.concurrent.TimeUnit
import com.peexr.sift.data.local.IndexingRow
import com.peexr.sift.data.search.toByteArray
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.withContext

/**
 * Background worker that performs unified on-device indexing (OCR text recognition and multimodal embeddings)
 * for screenshots.
 *
 * Runs ML Kit OCR on unprocessed screenshots regardless of model status, and generates 128-d multimodal
 * embeddings via [EmbeddingEngine] when the model is in [ModelState.Ready] or installed.
 *
 * Checks cancellation/[isStopped] between items, and handles per-item exceptions gracefully so
 * that a single corrupted or unreadable screenshot does not fail the entire indexing run.
 */
class EmbeddingWorker(
    appContext: Context,
    params: WorkerParameters
) : CoroutineWorker(appContext, params) {

    companion object {
        private const val TAG = "EmbeddingWorker"
        const val KEY_CURRENT = "current"
        const val KEY_TOTAL = "total"
        const val KEY_PROGRESS = "progress"
        const val KEY_BUDGET = "budget"
        const val BATCH_SIZE = 25
        const val NOTIFICATION_ID = 4201
        private const val CHANNEL_ID = "sift_indexing"
        const val REFRESH_EVERY = 50
    }

    override suspend fun getForegroundInfo(): ForegroundInfo {
        return createForegroundInfo(0, 0)
    }

    fun createForegroundInfo(done: Int, total: Int): ForegroundInfo {
        val channelId = CHANNEL_ID
        val notificationManager =
            applicationContext.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                channelId,
                "Screenshot indexing",
                NotificationManager.IMPORTANCE_LOW
            )
            notificationManager.createNotificationChannel(channel)
        }

        val builder = NotificationCompat.Builder(applicationContext, channelId)
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setContentTitle("Indexing screenshots")
            .setContentText("$done / $total")
            .setOngoing(true)
            .setOnlyAlertOnce(true)

        if (total > 0) {
            builder.setProgress(total, done, false)
        }

        val notification = builder.build()

        return when {
            Build.VERSION.SDK_INT >= 35 -> {
                ForegroundInfo(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING
                )
            }
            Build.VERSION.SDK_INT >= 29 -> {
                ForegroundInfo(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
                )
            }
            else -> {
                ForegroundInfo(NOTIFICATION_ID, notification)
            }
        }
    }

    override suspend fun doWork(): Result = withContext(Dispatchers.IO) {
        val app = applicationContext as? SiftApplication
        if (app == null) {
            Log.e(TAG, "ApplicationContext is not an instance of SiftApplication")
            return@withContext Result.failure()
        }

        val modelStore = app.modelStore
        val canEmbed = modelStore.state.value is ModelState.Ready || modelStore.isInstalled()

        val database = app.database
        val dao = database.screenshotDao()

        val pending = dao.getScreenshotsNeedingIndexing()
        val itemsToProcess = if (canEmbed) {
            pending
        } else {
            pending.filter { !it.isProcessed }
        }

        if (itemsToProcess.isEmpty()) {
            Log.d(TAG, "No screenshots requiring indexing work (canEmbed=$canEmbed).")
            return@withContext Result.success()
        }

        val embeddingEngine: ScreenshotEmbedder? = if (canEmbed) app.embeddingEngine else null
        val usesBudgets = embeddingEngine?.usesTokenBudgets == true
        var total = itemsToProcess.size
        var processed = 0
        var embeddedCount = 0
        var totalEmbedSec = 0.0
        var lastRefreshEmbeddedCount = 0

        val knownIds = itemsToProcess.map { it.id }.toMutableSet()
        val attemptedIds = HashSet<Long>()
        var engineUsed = false

        val settings = app.settingsManager
        var quality = if (usesBudgets) settings.indexingQuality else IndexingQuality.AUTO
        var measuredSec = if (usesBudgets) settings.measuredSecPerImageAt280 else null
        var totalPendingEmbedding = itemsToProcess.count { it.needsEmbedding }
        val itemsNeedingEmbedding = totalPendingEmbedding
        var chosenBudget = if (usesBudgets) resolveBudget(quality, measuredSec, totalPendingEmbedding) else 0

        var isCalibrating = usesBudgets && canEmbed && quality == IndexingQuality.AUTO && measuredSec == null && totalPendingEmbedding > 0
        val calibrationSamples = mutableListOf<Double>()

        if (usesBudgets) {
            Log.i(TAG, "Beginning background indexing for $total screenshots ($itemsNeedingEmbedding need embedding, chosen budget=$chosenBudget, sec/image at 280=${measuredSec ?: "unmeasured"}).")
        } else {
            Log.i(TAG, "Beginning background indexing for $total screenshots ($itemsNeedingEmbedding need embedding, model=${embeddingEngine?.modelId ?: "none"}).")
        }

        try {
            setForeground(createForegroundInfo(0, total))
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "Could not start foreground service; continuing indexing best-effort in background", e)
        }

        fun finalizeMeasurement() {
            if (!usesBudgets) return
            if (isCalibrating && calibrationSamples.isNotEmpty()) {
                val median = computeMedian(calibrationSamples)
                measuredSec = updateMeasurement(previous = null, observedSeconds = median, budgetUsed = 140)
                settings.measuredSecPerImageAt280 = measuredSec
                isCalibrating = false
            } else if (measuredSec != null) {
                settings.measuredSecPerImageAt280 = measuredSec
            }
        }

        suspend fun releaseVisionIfUsed() {
            if (engineUsed && embeddingEngine != null) {
                try {
                    embeddingEngine.releaseVisionSession()
                } catch (e: CancellationException) {
                    throw e
                } catch (t: Throwable) {
                    Log.w(TAG, "Failed to release vision session", t)
                }
            }
        }

        suspend fun triggerRefreshCollections(reason: String) {
            try {
                Log.d(TAG, "Refreshing auto collections: $reason")
                app.repository.refreshAutoCollections()
                lastRefreshEmbeddedCount = embeddedCount
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Error refreshing auto collections: $reason", e)
            }
        }

        val omniEngine = if (canEmbed && embeddingEngine is OmniDebertaEngine) embeddingEngine else null

        suspend fun runPerceptionAndOcr(item: IndexingRow, uri: Uri): String? {
            if (item.isProcessed) return item.ocrText
            return try {
                val perceptionResult = app.perceptionEngine.analyzeImage(uri)
                if (perceptionResult.isSuccess) {
                    val perception = perceptionResult.getOrNull()!!
                    val labelsJson = perception.visualLabels.joinToString(",")
                    dao.updatePerception(item.id, perception.ocrText, labelsJson)
                    perception.ocrText
                } else {
                    Log.w(TAG, "Perception analysis failed for screenshot id=${item.id}", perceptionResult.exceptionOrNull())
                    null
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Error running perception for screenshot id=${item.id}", e)
                null
            }
        }

        suspend fun prepareOmniItem(item: IndexingRow): OmniDebertaEngine.PreparedImageInput? {
            val engine = omniEngine ?: return null
            val uri = Uri.parse(item.uri)
            val ocrText = runPerceptionAndOcr(item, uri)
            return if (item.needsEmbedding) {
                try {
                    engine.prepareImageInput(uri, ocrText)
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    Log.e(TAG, "Error preparing image input for screenshot id=${item.id}", e)
                    null
                }
            } else {
                null
            }
        }

        suspend fun processItem(
            item: IndexingRow,
            alreadyPrepared: Boolean = false,
            preparedOmni: OmniDebertaEngine.PreparedImageInput? = null
        ): Boolean {
            attemptedIds.add(item.id)
            val uri = Uri.parse(item.uri)
            val ocrTextForEmbedding: String? = if (alreadyPrepared) {
                null
            } else {
                runPerceptionAndOcr(item, uri)
            }

            var gotEmbedding = false
            // 2. Multimodal embedding if needed and model is ready
            if (item.needsEmbedding && canEmbed && embeddingEngine != null) {
                var budgetToUse = 0
                if (usesBudgets) {
                    // The user may change the quality in Settings mid-run: apply it from the next screenshot.
                    val currentQuality = settings.indexingQuality
                    if (currentQuality != quality) {
                        quality = currentQuality
                        isCalibrating = false
                        chosenBudget = resolveBudget(quality, measuredSec, (totalPendingEmbedding - embeddedCount).coerceAtLeast(0))
                        Log.i(TAG, "Indexing quality changed to $quality mid-run -> budget=$chosenBudget")
                    }
                    budgetToUse = if (isCalibrating) 140 else chosenBudget
                }
                try {
                    engineUsed = true
                    val t0 = SystemClock.elapsedRealtime()
                    val embedding = if (alreadyPrepared && omniEngine != null) {
                        preparedOmni?.let { omniEngine.embedPreparedImage(it) }
                    } else if (usesBudgets && embeddingEngine is EmbeddingEngine) {
                        embeddingEngine.embedImage(uri, maxSoftTokens = budgetToUse)
                    } else {
                        embeddingEngine.embedImage(uri, ocrTextForEmbedding)
                    }
                    val elapsedSec = (SystemClock.elapsedRealtime() - t0) / 1000.0

                    if (embedding != null) {
                        dao.updateEmbedding(item.id, embedding.toByteArray())
                        embeddedCount++
                        totalEmbedSec += elapsedSec
                        gotEmbedding = true

                        if (usesBudgets) {
                            if (isCalibrating) {
                                calibrationSamples.add(elapsedSec)
                                if (calibrationSamples.size >= 3) {
                                    val remainingSamples = calibrationSamples.drop(1)
                                    val median = computeMedian(remainingSamples)
                                    measuredSec = updateMeasurement(previous = null, observedSeconds = median, budgetUsed = 140)
                                    settings.measuredSecPerImageAt280 = measuredSec
                                    isCalibrating = false
                                    val remainingPending = (totalPendingEmbedding - embeddedCount).coerceAtLeast(0)
                                    chosenBudget = resolveBudget(quality, measuredSec, remainingPending)
                                    Log.i(TAG, "Calibration completed: median ${median}s at budget 140 -> secPerImageAt280=${measuredSec}s. New budget: $chosenBudget")
                                }
                            } else {
                                measuredSec = updateMeasurement(previous = measuredSec, observedSeconds = elapsedSec, budgetUsed = budgetToUse)
                                if (embeddedCount % 10 == 0) {
                                    settings.measuredSecPerImageAt280 = measuredSec
                                }
                            }
                        } else {
                            val ocrLen = if (alreadyPrepared) preparedOmni?.ocrChars ?: 0 else ocrTextForEmbedding?.length ?: 0
                            Log.d(TAG, "Embedded screenshot id=${item.id} in ${"%.2f".format(elapsedSec)}s (ocrChars=$ocrLen)")
                        }
                    } else {
                        Log.w(TAG, "Could not compute embedding for screenshot id=${item.id}")
                    }
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    Log.e(TAG, "Error generating embedding for screenshot id=${item.id}", e)
                }
            }

            processed++
            if (processed > total) {
                total = processed
            }
            val progressPercent = if (total > 0) ((processed * 100) / total).coerceIn(0, 100) else 0
            val progressPairs = mutableListOf(
                KEY_CURRENT to processed,
                KEY_TOTAL to total,
                KEY_PROGRESS to progressPercent
            )
            if (usesBudgets) {
                progressPairs.add(KEY_BUDGET to (if (isCalibrating) 140 else chosenBudget))
            }
            setProgress(workDataOf(*progressPairs.toTypedArray()))

            if (processed % 5 == 0 || processed == total) {
                try {
                    setForeground(createForegroundInfo(processed, total))
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    Log.w(TAG, "Failed to update foreground notification at $processed/$total", e)
                }
            }

            return gotEmbedding
        }

        suspend fun drainPendingExamples(): Boolean {
            if (!canEmbed || embeddingEngine == null) return true

            while (!isStopped) {
                val pendingExamples = dao.getManualScreenshotsNeedingEmbedding().filter { it.id !in attemptedIds }
                if (pendingExamples.isEmpty()) break

                for ((index, example) in pendingExamples.withIndex()) {
                    if (isStopped) return false
                    if (example.id in attemptedIds) continue

                    if (example.id !in knownIds) {
                        knownIds.add(example.id)
                        total++
                        totalPendingEmbedding++
                    }

                    val gotEmbedding = processItem(example)

                    if (gotEmbedding) {
                        val remainingInList = pendingExamples.subList(index + 1, pendingExamples.size).any { it.id !in attemptedIds }
                        if (!remainingInList) {
                            val remainingInDb = dao.getManualScreenshotsNeedingEmbedding().any { it.id !in attemptedIds }
                            if (!remainingInDb) {
                                triggerRefreshCollections("after example embedding with queue empty")
                            }
                        }
                    }

                    if (gotEmbedding && embeddedCount > 0 && embeddedCount % REFRESH_EVERY == 0 && lastRefreshEmbeddedCount != embeddedCount) {
                        triggerRefreshCollections("every $REFRESH_EVERY embedded ($embeddedCount embedded)")
                    }
                }
            }
            return !isStopped
        }

        for (batch in itemsToProcess.chunked(BATCH_SIZE)) {
            if (isStopped) {
                finalizeMeasurement()
                releaseVisionIfUsed()
                Log.i(TAG, "Worker stopped before batch, requesting retry.")
                return@withContext Result.retry()
            }

            var prefetched: Pair<Long, Deferred<OmniDebertaEngine.PreparedImageInput?>>? = null
            try {
                for ((idx, item) in batch.withIndex()) {
                    if (isStopped) {
                        finalizeMeasurement()
                        releaseVisionIfUsed()
                        Log.i(TAG, "Worker stopped during batch, requesting retry.")
                        return@withContext Result.retry()
                    }

                    if (!drainPendingExamples()) {
                        finalizeMeasurement()
                        releaseVisionIfUsed()
                        Log.i(TAG, "Worker stopped during manual example indexing, requesting retry.")
                        return@withContext Result.retry()
                    }

                    if (item.id in attemptedIds) {
                        if (prefetched?.first == item.id) {
                            prefetched.second.cancel()
                            prefetched = null
                        }
                        continue
                    }

                    val gotEmbedding = if (omniEngine != null) {
                        val curPrepared = if (prefetched?.first == item.id) {
                            val d = prefetched.second
                            prefetched = null
                            d.await()
                        } else {
                            prefetched?.second?.cancel()
                            prefetched = null
                            prepareOmniItem(item)
                        }
                        // Overlap OCR + decode + tokenize for the next item with ONNX inference on the current one
                        val nextItem = batch.subList(idx + 1, batch.size).firstOrNull { it.id !in attemptedIds }
                        if (nextItem != null && !isStopped) {
                            prefetched = nextItem.id to async(Dispatchers.IO) { prepareOmniItem(nextItem) }
                        }
                        processItem(item, alreadyPrepared = true, preparedOmni = curPrepared)
                    } else {
                        processItem(item)
                    }

                    if (gotEmbedding && embeddedCount > 0 && embeddedCount % REFRESH_EVERY == 0 && lastRefreshEmbeddedCount != embeddedCount) {
                        triggerRefreshCollections("every $REFRESH_EVERY embedded ($embeddedCount embedded)")
                    }
                }
            } finally {
                prefetched?.second?.cancel()
            }
        }

        if (!drainPendingExamples()) {
            finalizeMeasurement()
            releaseVisionIfUsed()
            Log.i(TAG, "Worker stopped during final manual example indexing, requesting retry.")
            return@withContext Result.retry()
        }

        finalizeMeasurement()
        if (usesBudgets) {
            Log.i(TAG, "Finished background indexing ($processed/$total processed, $embeddedCount embedded, budget: $chosenBudget, sec/image at 280: $measuredSec).")
        } else {
            val avgSec = if (embeddedCount > 0) totalEmbedSec / embeddedCount else 0.0
            Log.i(TAG, "Finished background indexing ($processed/$total processed, $embeddedCount embedded, avgSecPerImg=${"%.2f".format(avgSec)}s).")
        }

        if (embeddedCount > 0) {
            try {
                app.repository.refreshAutoCollections()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Error refreshing auto collections after indexing", e)
            }
        }

        releaseVisionIfUsed()

        Result.success()
    }

    private fun computeMedian(samples: List<Double>): Double {
        if (samples.isEmpty()) return 0.0
        val sorted = samples.sorted()
        val mid = sorted.size / 2
        return if (sorted.size % 2 == 1) {
            sorted[mid]
        } else {
            (sorted[mid - 1] + sorted[mid]) / 2.0
        }
    }
}

/**
 * Scheduling helpers for [EmbeddingWorker].
 */
object EmbeddingScheduler {
    const val UNIQUE_WORK_NAME = "com.peexr.sift.embedding_indexing"

    const val PERIODIC_AUTO_INDEX_WORK_NAME = "com.peexr.sift.auto_index_periodic"

    /**
     * Builds standard background indexing constraints: device charging and idle.
     */
    fun buildConstraints(): Constraints {
        return Constraints.Builder()
            .setRequiresCharging(true)
            .setRequiresDeviceIdle(true)
            .build()
    }

    /**
     * Enqueues background screenshot embedding indexing work with battery-charging
     * and device-idle constraints, using [ExistingWorkPolicy.KEEP] per RFC.
     */
    fun enqueueIndexing(context: Context): Operation {
        val request = OneTimeWorkRequestBuilder<EmbeddingWorker>()
            .setConstraints(buildConstraints())
            .build()

        return WorkManager.getInstance(context).enqueueUniqueWork(
            UNIQUE_WORK_NAME,
            ExistingWorkPolicy.KEEP,
            request
        )
    }

    /**
     * Enqueues immediate screenshot embedding indexing work without charging or idle
     * constraints.
     *
     * @param replace If true, uses [ExistingWorkPolicy.REPLACE] for manual runs to replace any pending
     *                idle-constrained work. If false, uses [ExistingWorkPolicy.KEEP] for automated runs
     *                so in-flight indexing is never interrupted or restarted.
     */
    fun enqueueIndexingNow(context: Context, replace: Boolean = true): Operation {
        val policy = if (replace) ExistingWorkPolicy.REPLACE else ExistingWorkPolicy.KEEP
        val request = OneTimeWorkRequestBuilder<EmbeddingWorker>()
            .build()

        return WorkManager.getInstance(context).enqueueUniqueWork(
            UNIQUE_WORK_NAME,
            policy,
            request
        )
    }

    /**
     * Enqueues or cancels the periodic background catch-up indexing work.
     *
     * When enabled, enqueues a periodic work request (every 12h, flex 4h) with charging
     * and battery-not-low constraints using [ExistingPeriodicWorkPolicy.KEEP].
     * When disabled, cancels the unique periodic work.
     */
    fun syncAutoIndexSchedule(context: Context, enabled: Boolean): Operation {
        val workManager = WorkManager.getInstance(context)
        return if (enabled) {
            val constraints = Constraints.Builder()
                .setRequiresCharging(true)
                .setRequiresBatteryNotLow(true)
                .build()

            val request = PeriodicWorkRequestBuilder<AutoIndexWorker>(
                12L, TimeUnit.HOURS,
                4L, TimeUnit.HOURS
            )
                .setConstraints(constraints)
                .build()

            workManager.enqueueUniquePeriodicWork(
                PERIODIC_AUTO_INDEX_WORK_NAME,
                ExistingPeriodicWorkPolicy.KEEP,
                request
            )
        } else {
            workManager.cancelUniqueWork(PERIODIC_AUTO_INDEX_WORK_NAME)
        }
    }
}
