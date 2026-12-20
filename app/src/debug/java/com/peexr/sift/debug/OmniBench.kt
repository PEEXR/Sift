package com.peexr.sift.debug

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Debug
import android.util.Log
import com.peexr.sift.SiftApplication
import com.peexr.sift.data.embedding.EmbeddingEngine
import com.peexr.sift.data.embedding.ModelStore
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.Locale

object OmniBench {

    private const val TAG = "Sift.Bench"
    private const val BENCH_DIR = "bench"
    private const val DEFAULT_N = 12
    private const val DEFAULT_THREADS = 4
    private const val WARMUP_COUNT = 2
    private const val IMAGE_SIZE = 256
    private const val SEQ_LEN = 261
    private const val OUTPUT_NAME = "sentence_embedding"
    private val DEFAULT_EG2_BUDGETS = listOf(70, 140)

    private data class DecodedImage(
        val uri: Uri,
        val bitmap: Bitmap
    )

    suspend fun run(app: SiftApplication, intent: Intent) = withContext(Dispatchers.Default) {
        val requestedN = intent.getIntExtra("n", DEFAULT_N)
        if (requestedN <= 0) {
            Log.w(TAG, "BENCH invalid n=$requestedN")
            Log.i(TAG, "BENCH done")
            return@withContext
        }
        val threads = intent.getIntExtra("threads", DEFAULT_THREADS).coerceAtLeast(1)
        val modelFiles = resolveModelFiles(app, intent)
        val eg2Budgets = resolveEg2Budgets(intent)

        if (modelFiles.isEmpty() && eg2Budgets.isEmpty()) {
            Log.w(TAG, "BENCH nothing to run (no models and no eg2 budgets)")
            Log.i(TAG, "BENCH done")
            return@withContext
        }

        val decodedImages = loadDecodedImages(app, requestedN + WARMUP_COUNT)
        try {
            if (decodedImages.size <= WARMUP_COUNT) {
                Log.w(
                    TAG,
                    "BENCH insufficient decoded images (${decodedImages.size}, need > $WARMUP_COUNT)"
                )
            } else {
                val timedCount = decodedImages.size - WARMUP_COUNT
                val uris = decodedImages.map { it.uri }

                for (modelFile in modelFiles) {
                    benchmarkOmniDeberta(modelFile, decodedImages, timedCount, threads)
                }

                // Release OmniDeBERTa input bitmaps before running EmbeddingGemma 2's full URI path.
                decodedImages.forEach { it.bitmap.recycle() }

                if (intent.getBooleanExtra("mlkit", true)) {
                    benchmarkMlKit(app, uris, timedCount)
                }

                for (budget in eg2Budgets) {
                    benchmarkEg2(app, uris, budget, timedCount)
                }
            }
            Log.i(TAG, "BENCH done")
        } finally {
            decodedImages.forEach {
                if (!it.bitmap.isRecycled) {
                    it.bitmap.recycle()
                }
            }
        }
    }

    private fun resolveModelFiles(app: SiftApplication, intent: Intent): List<File> {
        val benchDir = app.getExternalFilesDir(BENCH_DIR)
        if (benchDir == null) {
            Log.w(TAG, "getExternalFilesDir(\"$BENCH_DIR\") returned null")
            return emptyList()
        }
        val modelsExtra = intent.getStringExtra("models")
        return when {
            modelsExtra == null -> {
                benchDir.listFiles { file ->
                    file.isFile && file.name.endsWith(".onnx", ignoreCase = true)
                }?.sortedBy { it.name } ?: emptyList()
            }
            modelsExtra.isBlank() -> emptyList()
            else -> {
                modelsExtra.split(",")
                    .map { it.trim() }
                    .filter { it.isNotEmpty() }
                    .map { File(benchDir, it) }
            }
        }
    }

    private fun resolveEg2Budgets(intent: Intent): List<Int> {
        val eg2Extra = intent.getStringExtra("eg2")
        return when {
            eg2Extra == null -> DEFAULT_EG2_BUDGETS
            eg2Extra.isBlank() -> emptyList()
            else -> {
                eg2Extra.split(",")
                    .map { it.trim() }
                    .filter { it.isNotEmpty() }
                    .mapNotNull { token ->
                        token.toIntOrNull().also { parsed ->
                            if (parsed == null) {
                                Log.w(TAG, "Ignoring invalid eg2 budget: '$token'")
                            }
                        }
                    }
            }
        }
    }

    private suspend fun loadDecodedImages(
        app: SiftApplication,
        maxCount: Int
    ): List<DecodedImage> = withContext(Dispatchers.IO) {
        val dao = app.database.screenshotDao()
        val targetIds = dao.getAllScreenshotIds().take(maxCount)
        if (targetIds.isEmpty()) return@withContext emptyList()

        val screenshotsById = dao.getScreenshotsByIds(targetIds).associateBy { it.id }
        val orderedScreenshots = targetIds.mapNotNull { screenshotsById[it] }

        orderedScreenshots.mapNotNull { entity ->
            val uri = Uri.parse(entity.uri)
            val bitmap = decodeArgb8888(app, uri)
            if (bitmap != null) DecodedImage(uri, bitmap) else null
        }
    }

    private fun decodeArgb8888(app: SiftApplication, uri: Uri): Bitmap? {
        return try {
            app.contentResolver.openInputStream(uri)?.use { stream ->
                val options = BitmapFactory.Options().apply {
                    inPreferredConfig = Bitmap.Config.ARGB_8888
                }
                BitmapFactory.decodeStream(stream, null, options)
            }
        } catch (e: CancellationException) {
            throw e
        } catch (t: Throwable) {
            Log.w(TAG, "Failed to decode $uri: ${t.message}")
            null
        }
    }

    private fun benchmarkOmniDeberta(
        modelFile: File,
        images: List<DecodedImage>,
        timedCount: Int,
        threads: Int
    ) {
        var session: OrtSession? = null
        var inputIdsTensor: OnnxTensor? = null
        var attentionMaskTensor: OnnxTensor? = null

        try {
            if (!modelFile.isFile) {
                throw IllegalStateException("Model file not found: ${modelFile.absolutePath}")
            }

            val pssBeforeKb = Debug.getPss()
            val env = OrtEnvironment.getEnvironment()

            val loadStartNs = System.nanoTime()
            val options = OrtSession.SessionOptions()
            session = try {
                options.setIntraOpNumThreads(threads)
                env.createSession(modelFile.absolutePath, options)
            } finally {
                try {
                    options.close()
                } catch (_: Throwable) {}
            }
            val loadMs = (System.nanoTime() - loadStartNs) / 1_000_000L

            val inputIds = buildOmniInputIds()
            val attentionMask = LongArray(SEQ_LEN) { 1L }
            inputIdsTensor = OnnxTensor.createTensor(
                env,
                LongBuffer.wrap(inputIds),
                longArrayOf(1L, SEQ_LEN.toLong())
            )
            attentionMaskTensor = OnnxTensor.createTensor(
                env,
                LongBuffer.wrap(attentionMask),
                longArrayOf(1L, SEQ_LEN.toLong())
            )

            val pixelsScratch = IntArray(IMAGE_SIZE * IMAGE_SIZE)
            val pixelShape = longArrayOf(1L, 3L, IMAGE_SIZE.toLong(), IMAGE_SIZE.toLong())
            val prepTimesMs = ArrayList<Double>(timedCount)
            val inferTimesMs = ArrayList<Double>(timedCount)

            for ((index, item) in images.withIndex()) {
                val prepStartNs = System.nanoTime()
                val pixelValues = preprocessImage(item.bitmap, pixelsScratch)
                val prepMs = (System.nanoTime() - prepStartNs) / 1_000_000.0

                val inferStartNs = System.nanoTime()
                val pixelTensor = OnnxTensor.createTensor(
                    env,
                    FloatBuffer.wrap(pixelValues),
                    pixelShape
                )
                try {
                    val inputs = mapOf(
                        "input_ids" to inputIdsTensor,
                        "attention_mask" to attentionMaskTensor,
                        "pixel_values" to pixelTensor
                    )
                    session.run(inputs).use { result ->
                        val outTensor = result.get(OUTPUT_NAME).orElseThrow {
                            IllegalStateException("Missing output tensor '$OUTPUT_NAME'")
                        } as OnnxTensor
                        val fb = outTensor.floatBuffer.duplicate()
                        fb.rewind()
                        val embedding = FloatArray(fb.remaining())
                        fb.get(embedding)
                        if (embedding.isEmpty()) {
                            throw IllegalStateException("Empty output tensor '$OUTPUT_NAME'")
                        }
                    }
                } finally {
                    try {
                        pixelTensor.close()
                    } catch (_: Throwable) {}
                }
                val inferMs = (System.nanoTime() - inferStartNs) / 1_000_000.0

                if (index >= WARMUP_COUNT) {
                    prepTimesMs.add(prepMs)
                    inferTimesMs.add(inferMs)
                }
            }

            val pssAfterKb = Debug.getPss()
            Log.i(
                TAG,
                String.format(
                    Locale.US,
                    "BENCH model=%s n=%d threads=%d load_ms=%d infer_median_ms=%.1f infer_mean_ms=%.1f prep_median_ms=%.1f pss_kb_before=%d pss_kb_after=%d",
                    modelFile.name,
                    timedCount,
                    threads,
                    loadMs,
                    median(inferTimesMs),
                    mean(inferTimesMs),
                    median(prepTimesMs),
                    pssBeforeKb,
                    pssAfterKb
                )
            )
        } catch (e: CancellationException) {
            throw e
        } catch (t: Throwable) {
            Log.e(TAG, "BENCH error model=${modelFile.name}", t)
        } finally {
            try {
                inputIdsTensor?.close()
            } catch (_: Throwable) {}
            try {
                attentionMaskTensor?.close()
            } catch (_: Throwable) {}
            try {
                session?.close()
            } catch (_: Throwable) {}
        }
    }

    private suspend fun benchmarkEg2(
        app: SiftApplication,
        uris: List<Uri>,
        budget: Int,
        timedCount: Int
    ) {
        var tempEngine: EmbeddingEngine? = null
        try {
            val eg2Engine: EmbeddingEngine = when (val active = app.embeddingEngine) {
                is EmbeddingEngine -> active
                else -> {
                    val eg2Store = ModelStore(app)
                    if (!eg2Store.isInstalled()) {
                        Log.i(TAG, "BENCH skipping eg2 budget=$budget (EG2 model not installed)")
                        return
                    }
                    EmbeddingEngine(app, eg2Store).also { tempEngine = it }
                }
            }
            val timesMs = ArrayList<Double>(timedCount)
            for ((index, uri) in uris.withIndex()) {
                val startNs = System.nanoTime()
                val embedding = eg2Engine.embedImage(uri, budget)
                val elapsedMs = (System.nanoTime() - startNs) / 1_000_000.0
                if (embedding == null) {
                    Log.w(TAG, "EG2 embedImage returned null for $uri (budget=$budget)")
                }
                if (index >= WARMUP_COUNT) {
                    timesMs.add(elapsedMs)
                }
            }
            Log.i(
                TAG,
                String.format(
                    Locale.US,
                    "BENCH eg2 budget=%d n=%d median_ms=%.1f mean_ms=%.1f",
                    budget,
                    timedCount,
                    median(timesMs),
                    mean(timesMs)
                )
            )
        } catch (e: CancellationException) {
            throw e
        } catch (t: Throwable) {
            Log.e(TAG, "BENCH error eg2 budget=$budget", t)
        } finally {
            tempEngine?.close()
        }
    }

    /** The app's ML Kit step (text recognition + image labels) as run during indexing. */
    private suspend fun benchmarkMlKit(app: SiftApplication, uris: List<Uri>, timedCount: Int) {
        try {
            val timesMs = ArrayList<Double>(timedCount)
            for ((index, uri) in uris.withIndex()) {
                val startNs = System.nanoTime()
                val result = app.perceptionEngine.analyzeImage(uri)
                val elapsedMs = (System.nanoTime() - startNs) / 1_000_000.0
                if (result.isFailure) Log.w(TAG, "ML Kit failed for $uri", result.exceptionOrNull())
                if (index >= WARMUP_COUNT) timesMs.add(elapsedMs)
            }
            Log.i(TAG, String.format(Locale.US, "BENCH mlkit n=%d median_ms=%.1f mean_ms=%.1f",
                timesMs.size, median(timesMs), mean(timesMs)))
        } catch (e: CancellationException) {
            throw e
        } catch (t: Throwable) {
            Log.e(TAG, "BENCH error mlkit", t)
        }
    }

    private fun buildOmniInputIds(): LongArray {
        val ids = LongArray(SEQ_LEN)
        ids[0] = 1L
        ids[1] = 128009L
        ids[2] = 128001L
        for (i in 0 until 256) {
            ids[3 + i] = 128011L
        }
        ids[259] = 128002L
        ids[260] = 2L
        return ids
    }

    private fun preprocessImage(bitmap: Bitmap, pixelsScratch: IntArray): FloatArray {
        val scaled = Bitmap.createScaledBitmap(bitmap, IMAGE_SIZE, IMAGE_SIZE, true)
        try {
            scaled.getPixels(pixelsScratch, 0, IMAGE_SIZE, 0, 0, IMAGE_SIZE, IMAGE_SIZE)
        } finally {
            if (scaled !== bitmap) {
                scaled.recycle()
            }
        }
        val planeSize = IMAGE_SIZE * IMAGE_SIZE
        val pixelValues = FloatArray(3 * planeSize)
        for (i in 0 until planeSize) {
            val px = pixelsScratch[i]
            val r = (px shr 16) and 0xFF
            val g = (px shr 8) and 0xFF
            val b = px and 0xFF
            pixelValues[i] = (r / 255f - 0.5f) / 0.5f
            pixelValues[planeSize + i] = (g / 255f - 0.5f) / 0.5f
            pixelValues[2 * planeSize + i] = (b / 255f - 0.5f) / 0.5f
        }
        return pixelValues
    }

    private fun median(values: List<Double>): Double {
        if (values.isEmpty()) return 0.0
        val sorted = values.sorted()
        val mid = sorted.size / 2
        return if (sorted.size % 2 == 1) {
            sorted[mid]
        } else {
            (sorted[mid - 1] + sorted[mid]) / 2.0
        }
    }

    private fun mean(values: List<Double>): Double {
        if (values.isEmpty()) return 0.0
        return values.sum() / values.size
    }
}
