package com.peexr.sift.debug

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.util.Log
import com.peexr.sift.SiftApplication
import com.peexr.sift.data.embedding.OmniDebertaEngine
import com.peexr.sift.data.local.MembershipSource
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.io.File

class DebugCommandReceiver : BroadcastReceiver() {

    override fun onReceive(context: Context, intent: Intent) {
        if (intent.action != ACTION_DEBUG) {
            return
        }

        val app = context.applicationContext as? SiftApplication ?: run {
            Log.e(TAG, "Application context is not SiftApplication")
            return
        }

        val cmd = intent.getStringExtra("cmd")
        Log.i(TAG, "Received debug command: cmd=$cmd")

        val pendingResult = goAsync()
        var finished = false
        app.appScope.launch {
            try {
                val repository = app.repository
                val dao = app.database.screenshotDao()

                when (cmd) {
                    "create" -> {
                        val name = intent.getStringExtra("name").orEmpty()
                        val desc = intent.getStringExtra("desc").orEmpty()
                        val filesRaw = intent.getStringExtra("files").orEmpty()
                        val fileNames = filesRaw.split(",")
                            .map { it.trim() }
                            .filter { it.isNotEmpty() }

                        val collectionId = repository.createCollection(name, desc, DEFAULT_PALETTE_COLOR)

                        val matchingScreenshots = if (fileNames.isNotEmpty()) {
                            dao.getScreenshotsByDisplayNames(fileNames)
                        } else {
                            emptyList()
                        }

                        for (screenshot in matchingScreenshots) {
                            repository.addToCollection(screenshot.id, collectionId)
                        }

                        repository.refreshAutoCollections()
                        Log.i(
                            TAG,
                            "Command 'create' finished for '$name' ($collectionId): ${matchingScreenshots.size} / ${fileNames.size} files matched"
                        )
                    }
                    "refresh" -> {
                        repository.refreshAutoCollections()
                        Log.i(TAG, "Command 'refresh' finished")
                    }
                    "status" -> {
                        val totalScreenshots = dao.countAll()
                        val withEmbeddings = dao.countWithEmbedding()
                        val collections = dao.getAllCollections()
                        val allMemberships = dao.getAllMemberships()
                        val membershipsByCollection = allMemberships.groupBy { it.collectionId }

                        Log.i(
                            TAG,
                            "Status: screenshots=$totalScreenshots, withEmbeddings=$withEmbeddings, collections=${collections.size}"
                        )
                        for (col in collections) {
                            val list = membershipsByCollection[col.id] ?: emptyList()
                            val manual = list.count { it.source == MembershipSource.MANUAL }
                            val auto = list.count { it.source == MembershipSource.AUTO }
                            val excluded = list.count { it.source == MembershipSource.EXCLUDED }
                            Log.i(
                                TAG,
                                "Collection '${col.name}' (${col.id}): MANUAL=$manual, AUTO=$auto, EXCLUDED=$excluded"
                            )
                        }
                    }
                    "bench" -> {
                        // Benchmarks outlast the broadcast time limit (ANR); release the broadcast first.
                        if (!finished) { finished = true; pendingResult.finish() }
                        OmniBench.run(app, intent)
                    }
                    "omni_dump" -> {
                        // Full-library dump outlasts the broadcast time limit (ANR); release the broadcast first.
                        if (!finished) { finished = true; pendingResult.finish() }
                        runOmniDump(app, intent)
                    }
                    else -> {
                        Log.w(TAG, "Unknown debug command: '$cmd'")
                    }
                }
            } catch (t: Throwable) {
                Log.e(TAG, "Error executing debug command '$cmd'", t)
            } finally {
                if (!finished) { finished = true; pendingResult.finish() }
            }
        }
    }

    private suspend fun runOmniDump(app: SiftApplication, intent: Intent) = withContext(Dispatchers.IO) {
        var written = 0
        try {
            val engine = app.embeddingEngine as? OmniDebertaEngine
            if (engine == null || !app.modelStore.refreshState()) {
                Log.w(TAG, "OMNI_DUMP skipped: OmniDebertaEngine or model not ready")
                return@withContext
            }

            val benchDir = app.getExternalFilesDir("bench")
            if (benchDir == null) {
                Log.w(TAG, "OMNI_DUMP skipped: getExternalFilesDir(\"bench\") returned null")
                return@withContext
            }
            if (!benchDir.exists()) {
                benchDir.mkdirs()
            }
            val outFile = File(benchDir, "omni_dump.jsonl")

            val maxCount = if (intent.hasExtra("n")) {
                intent.getIntExtra("n", Int.MAX_VALUE).coerceAtLeast(0)
            } else {
                Int.MAX_VALUE
            }

            val dao = app.database.screenshotDao()
            val orderedIds = dao.getAllScreenshotIds().take(maxCount)
            val entityById = orderedIds.chunked(500).flatMap { chunk ->
                dao.getScreenshotsByIds(chunk)
            }.associateBy { it.id }

            outFile.bufferedWriter(Charsets.UTF_8).use { writer ->
                for (id in orderedIds) {
                    val entity = entityById[id] ?: continue
                    val uri = Uri.parse(entity.uri)

                    // Match EmbeddingWorker OCR source: stored OCR if processed, else ML Kit OCR (null on failure).
                    val ocrText: String? = if (entity.isProcessed) {
                        entity.ocrText
                    } else {
                        try {
                            val res = app.perceptionEngine.analyzeImage(uri)
                            if (res.isSuccess) res.getOrNull()?.ocrText else null
                        } catch (e: CancellationException) {
                            throw e
                        } catch (t: Throwable) {
                            Log.w(TAG, "OMNI_DUMP OCR failed for ${entity.displayName}: ${t.message}")
                            null
                        }
                    }

                    val t0 = System.nanoTime()
                    val vec = engine.embedImageFull(uri, ocrText)
                    val elapsedSec = (System.nanoTime() - t0) / 1_000_000_000.0
                    if (vec == null) {
                        Log.w(TAG, "OMNI_DUMP failed to decode ${entity.displayName}")
                        continue
                    }

                    val jsonLine = buildJsonObject {
                        put("displayName", entity.displayName)
                        put("ocrChars", ocrText?.length ?: 0)
                        put("seconds", elapsedSec)
                        put("embedding", JsonArray(vec.map { JsonPrimitive(it) }))
                    }.toString()
                    writer.write(jsonLine)
                    writer.newLine()
                    written++
                }
            }
        } catch (e: CancellationException) {
            throw e
        } catch (t: Throwable) {
            Log.e(TAG, "OMNI_DUMP failed", t)
        } finally {
            Log.i(TAG, "OMNI_DUMP done n=$written")
        }
    }

    companion object {
        const val ACTION_DEBUG = "com.peexr.sift.DEBUG"
        private const val TAG = "Sift.Debug"
        private const val DEFAULT_PALETTE_COLOR = "#6750A4"
    }
}
