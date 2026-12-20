package com.peexr.sift.data.embedding

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.util.Log
import com.peexr.sift.data.search.l2Normalize
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer

private const val UNICODE_WS =
    "[\\t\\n\\u000B\\f\\r \\u0085\\u00A0\\u1680\\u2000-\\u200A\\u2028\\u2029\\u202F\\u205F\\u3000]"

private val OCR_WHITESPACE_REGEX: Regex = Regex("$UNICODE_WS+")

/**
 * Normalizes OCR text for OmniDeBERTa image+OCR embedding:
 * collapses whitespace runs to a single space and trims leading/trailing whitespace.
 */
fun normalizeOcrText(ocrText: String?): String {
    if (ocrText.isNullOrBlank()) return ""
    return OCR_WHITESPACE_REGEX.replace(ocrText, " ").trim()
}

/**
 * Builds the `input_ids` tensor payload for OmniDeBERTa image+OCR inference:
 * `[1, 128009, 128001] + [128011] × 256 + [128002] + ocrIds[0..255] + [2]`.
 */
fun buildOmniImageInputIds(ocrIds: IntArray): LongArray {
    val ocrCount = minOf(ocrIds.size, OmniDebertaEngine.MAX_OCR_TOKENS)
    val totalLen = 3 + OmniDebertaEngine.NUM_IMAGE_PATCHES + 1 + ocrCount + 1
    val ids = LongArray(totalLen)
    ids[0] = OmniDebertaEngine.CLS_ID
    ids[1] = OmniDebertaEngine.EMBED_ID
    ids[2] = OmniDebertaEngine.IMG_START_ID
    for (i in 0 until OmniDebertaEngine.NUM_IMAGE_PATCHES) {
        ids[3 + i] = OmniDebertaEngine.IMG_PATCH_ID
    }
    ids[3 + OmniDebertaEngine.NUM_IMAGE_PATCHES] = OmniDebertaEngine.IMG_END_ID
    val ocrOffset = 4 + OmniDebertaEngine.NUM_IMAGE_PATCHES
    for (i in 0 until ocrCount) {
        ids[ocrOffset + i] = ocrIds[i].toLong()
    }
    ids[ocrOffset + ocrCount] = OmniDebertaEngine.SEP_ID
    return ids
}

/**
 * Caps tokenized query IDs at [maxTokens] (512), preserving the trailing `[SEP]` token.
 */
fun buildOmniTextInputIds(
    tokenIds: IntArray,
    maxTokens: Int = OmniDebertaEngine.MAX_TEXT_TOKENS,
    sepId: Int = OmniTokenizer.SEP_ID
): LongArray {
    require(maxTokens >= 2) { "maxTokens must be >= 2, got $maxTokens" }
    if (tokenIds.size <= maxTokens) {
        return LongArray(tokenIds.size) { tokenIds[it].toLong() }
    }
    val capped = LongArray(maxTokens)
    for (i in 0 until maxTokens - 1) {
        capped[i] = tokenIds[i].toLong()
    }
    capped[maxTokens - 1] = sepId.toLong()
    return capped
}

/**
 * Converts ARGB_8888 pixel integers (`width * height`) into a CHW float buffer
 * normalized with `(v / 255f - 0.5f) / 0.5f` for RGB channels.
 */
fun argbPixelsToChwNormalized(
    pixels: IntArray,
    width: Int = OmniDebertaEngine.IMAGE_SIZE,
    height: Int = OmniDebertaEngine.IMAGE_SIZE
): FloatArray {
    require(width > 0 && height > 0) { "Dimensions must be positive: ${width}x${height}" }
    val planeSize = width * height
    require(pixels.size >= planeSize) { "Expected at least $planeSize pixels, got ${pixels.size}" }
    val out = FloatArray(3 * planeSize)
    for (i in 0 until planeSize) {
        val px = pixels[i]
        val r = (px shr 16) and 0xFF
        val g = (px shr 8) and 0xFF
        val b = px and 0xFF
        out[i] = (r / 255f - 0.5f) / 0.5f
        out[planeSize + i] = (g / 255f - 0.5f) / 0.5f
        out[2 * planeSize + i] = (b / 255f - 0.5f) / 0.5f
    }
    return out
}

/**
 * Computes the largest power-of-two `inSampleSize` keeping both image dimensions >= [minSide].
 */
fun computeOmniInSampleSize(
    outWidth: Int,
    outHeight: Int,
    minSide: Int = OmniDebertaEngine.IMAGE_SIZE * 2
): Int {
    if (outWidth <= 0 || outHeight <= 0) return 1
    var sampleSize = 1
    while (outWidth / (sampleSize * 2) >= minSide && outHeight / (sampleSize * 2) >= minSide) {
        sampleSize *= 2
    }
    return sampleSize
}

/**
 * Embedding engine powered by fine-tuned OmniDeBERTa-300M ("c2", int8 ONNX),
 * encoding screenshots jointly with their ML Kit OCR text in a single pass.
 */
class OmniDebertaEngine(
    private val context: Context,
    override val modelStore: ModelStore,
    private val tokenizerProvider: suspend () -> OmniTokenizer = {
        val modelDir = modelStore.ensureFilesAvailable()
        val tokenizerFile = File(modelDir, TOKENIZER_FILE)
        OmniTokenizer.getInstance(tokenizerFile)
    },
    private val idleReleaseMs: Long = IDLE_RELEASE_MS,
    private val engineScope: CoroutineScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
) : ScreenshotEmbedder {

    override val modelId: String = MODEL_ID
    override val usesTokenBudgets: Boolean = false

    companion object {
        private const val TAG = "OmniDebertaEngine"
        const val MODEL_ID = "omnideberta-c2-pilot-int8-768d"
        const val QUERY_PREFIX = OmniTokenizer.QUERY_PREFIX
        const val IDLE_RELEASE_MS = 60_000L
        const val EMBEDDING_DIM = 768
        const val IMAGE_SIZE = 256
        const val NUM_IMAGE_PATCHES = 256
        const val MAX_OCR_TOKENS = 256
        const val MAX_TEXT_TOKENS = 512
        const val MODEL_FILE = ModelStore.OMNI_C2_MODEL_FILE
        const val TOKENIZER_FILE = ModelStore.OMNI_C2_TOKENIZER_FILE
        private const val OUTPUT_NAME = "sentence_embedding"

        const val CLS_ID = 1L
        const val SEP_ID = 2L
        const val EMBED_ID = 128009L
        const val IMG_START_ID = 128001L
        const val IMG_END_ID = 128002L
        const val IMG_PATCH_ID = 128011L
    }

    private val inferenceMutex = Mutex()
    private val tokenizerMutex = Mutex()

    @Volatile
    private var ortEnv: OrtEnvironment? = null

    @Volatile
    private var session: OrtSession? = null

    @Volatile
    private var tokenizer: OmniTokenizer? = null

    @Volatile
    private var isClosed: Boolean = false

    private val idleTimer = IdleReleaseTimer(
        timeoutMs = idleReleaseMs,
        scope = engineScope,
        mutex = inferenceMutex,
        onRelease = {
            if (!isClosed) {
                releaseIdleResources()
            }
        }
    )

    internal fun isSessionLoaded(): Boolean = session != null
    internal fun isTokenizerLoaded(): Boolean = tokenizer != null

    private fun logSessionEvent(message: String) {
        try {
            Log.i(TAG, message)
        } catch (_: Throwable) {
            // Ignored in JVM unit tests
        }
    }

    private fun ensureModelReady() {
        check(!isClosed) { "OmniDebertaEngine is closed." }
        val state = modelStore.state.value
        if (state !is ModelState.Ready && !modelStore.isInstalled()) {
            throw IllegalStateException("Embedding model is not ready. Current state: $state")
        }
    }

    private suspend fun getTokenizer(): OmniTokenizer {
        tokenizer?.let { return it }
        return tokenizerMutex.withLock {
            tokenizer ?: withContext(Dispatchers.IO) { tokenizerProvider() }.also {
                tokenizer = it
                logSessionEvent("Loaded OmniTokenizer")
            }
        }
    }

    private fun getOrCreateEnv(): OrtEnvironment {
        ortEnv?.let { return it }
        return synchronized(this@OmniDebertaEngine) {
            ensureModelReady()
            ortEnv ?: OrtEnvironment.getEnvironment().also { ortEnv = it }
        }
    }

    private suspend fun getSession(): Pair<OrtEnvironment, OrtSession> = withContext(Dispatchers.IO) {
        ensureModelReady()
        val env = getOrCreateEnv()
        session?.let { return@withContext Pair(env, it) }

        synchronized(this@OmniDebertaEngine) {
            ensureModelReady()
            session?.let { return@withContext Pair(env, it) }

            val modelDir = modelStore.ensureFilesAvailable()
            val modelFile = File(modelDir, MODEL_FILE)
            check(modelFile.exists()) {
                "Model file not found at ${modelFile.absolutePath}"
            }

            val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
            val numThreads = minOf(4, cores)
            val options = OrtSession.SessionOptions()
            val created = try {
                options.setIntraOpNumThreads(numThreads)
                env.createSession(modelFile.absolutePath, options)
            } finally {
                try {
                    options.close()
                } catch (_: Throwable) {}
            }
            session = created
            logSessionEvent("Loaded OmniDeBERTa session (threads=$numThreads)")
            Pair(env, created)
        }
    }

    override suspend fun releaseVisionSession() {
        inferenceMutex.withLock {
            val toClose = synchronized(this@OmniDebertaEngine) {
                val s = session
                session = null
                s
            }
            if (toClose != null) {
                try {
                    toClose.close()
                } catch (_: Throwable) {}
                logSessionEvent("Released OmniDeBERTa session")
            }
        }
    }

    private fun releaseIdleResources() {
        var releasedSession = false
        var droppedTokenizer = false
        val toClose = synchronized(this@OmniDebertaEngine) {
            val s = session
            session = null
            if (s != null) releasedSession = true
            if (tokenizer != null) {
                tokenizer = null
                OmniTokenizer.resetInstance()
                droppedTokenizer = true
            }
            s
        }
        try {
            toClose?.close()
        } catch (_: Throwable) {}

        if (releasedSession || droppedTokenizer) {
            val details = buildList {
                if (releasedSession) add("session")
                if (droppedTokenizer) add("tokenizer")
            }.joinToString(", ")
            logSessionEvent("Idle release after ${idleReleaseMs}ms: released $details")
        }
    }

    override suspend fun embedText(query: String): FloatArray {
        ensureModelReady()
        val tok = getTokenizer()
        val rawIds = tok.encode(QUERY_PREFIX + query, addSpecial = true)
        val inputIds = buildOmniTextInputIds(rawIds, MAX_TEXT_TOKENS, tok.sepId)

        val full = runInference(
            inputIds = inputIds,
            pixelValues = null,
            imageCount = 0L
        )
        return truncateAndNormalize(full, EMBEDDING_DIM)
    }

    internal class PreparedImageInput(
        val inputIds: LongArray,
        val pixelValues: FloatArray,
        val ocrChars: Int
    )

    /**
     * Decodes/resizes the image and tokenizes OCR text off the inference mutex so
     * [EmbeddingWorker] can overlap preparation of screenshot N+1 with ONNX inference on N.
     */
    internal suspend fun prepareImageInput(uri: Uri, ocrText: String?): PreparedImageInput? {
        ensureModelReady()
        val pixelValues = withContext(Dispatchers.IO) {
            decodeAndPreprocessImage(uri)
        } ?: return null

        val cleanOcr = normalizeOcrText(ocrText)
        val ocrIds = if (cleanOcr.isNotEmpty()) {
            val tok = getTokenizer()
            val encoded = tok.encode(cleanOcr, addSpecial = false)
            if (encoded.size > MAX_OCR_TOKENS) encoded.copyOf(MAX_OCR_TOKENS) else encoded
        } else {
            IntArray(0)
        }
        val inputIds = buildOmniImageInputIds(ocrIds)
        return PreparedImageInput(inputIds, pixelValues, ocrText?.length ?: 0)
    }

    internal suspend fun embedPreparedImage(prepared: PreparedImageInput): FloatArray {
        val full = runInference(
            inputIds = prepared.inputIds,
            pixelValues = prepared.pixelValues,
            imageCount = 1L
        )
        return truncateAndNormalize(full, EMBEDDING_DIM)
    }

    override suspend fun embedImage(uri: Uri, ocrText: String?): FloatArray? {
        val prepared = prepareImageInput(uri, ocrText) ?: return null
        return embedPreparedImage(prepared)
    }

    /**
     * Computes the full 768-d L2-normalized embedding vector (before truncation)
     * for parity verification via the `omni_dump` debug command.
     */
    internal suspend fun embedImageFull(uri: Uri, ocrText: String?): FloatArray? {
        val prepared = prepareImageInput(uri, ocrText) ?: return null
        val full = runInference(
            inputIds = prepared.inputIds,
            pixelValues = prepared.pixelValues,
            imageCount = 1L
        )
        return full.l2Normalize()
    }

    private suspend fun runInference(
        inputIds: LongArray,
        pixelValues: FloatArray?,
        imageCount: Long
    ): FloatArray {
        return inferenceMutex.withLock {
            ensureModelReady()
            idleTimer.reset()
            try {
                val (env, ortSession) = getSession()
                withContext(Dispatchers.Default) {
                    val tensorsToClose = ArrayList<OnnxTensor>(3)
                    try {
                        val attentionMask = LongArray(inputIds.size) { 1L }
                        val seqLen = inputIds.size.toLong()

                        val inputIdsTensor = OnnxTensor.createTensor(
                            env,
                            LongBuffer.wrap(inputIds),
                            longArrayOf(1L, seqLen)
                        ).also { tensorsToClose.add(it) }

                        val attentionMaskTensor = OnnxTensor.createTensor(
                            env,
                            LongBuffer.wrap(attentionMask),
                            longArrayOf(1L, seqLen)
                        ).also { tensorsToClose.add(it) }

                        val pixelBuffer = if (pixelValues != null && imageCount > 0L) {
                            FloatBuffer.wrap(pixelValues)
                        } else {
                            FloatBuffer.allocate(0)
                        }
                        val pixelTensor = OnnxTensor.createTensor(
                            env,
                            pixelBuffer,
                            longArrayOf(imageCount, 3L, IMAGE_SIZE.toLong(), IMAGE_SIZE.toLong())
                        ).also { tensorsToClose.add(it) }

                        val inputs = mapOf(
                            "input_ids" to inputIdsTensor,
                            "attention_mask" to attentionMaskTensor,
                            "pixel_values" to pixelTensor
                        )

                        ortSession.run(inputs).use { result ->
                            val opt = result.get(OUTPUT_NAME)
                            val outTensor = if (opt.isPresent) opt.get() as OnnxTensor else result.get(0) as OnnxTensor
                            val fb = outTensor.floatBuffer.duplicate()
                            fb.rewind()
                            val out = FloatArray(fb.remaining())
                            fb.get(out)
                            out
                        }
                    } finally {
                        for (tensor in tensorsToClose) {
                            try {
                                tensor.close()
                            } catch (_: Throwable) {}
                        }
                    }
                }
            } finally {
                idleTimer.reset()
            }
        }
    }

    private fun decodeAndPreprocessImage(uri: Uri): FloatArray? {
        val bounds = BitmapFactory.Options().apply {
            inJustDecodeBounds = true
        }
        val opened = try {
            val stream = context.contentResolver.openInputStream(uri) ?: return null
            stream.use {
                BitmapFactory.decodeStream(it, null, bounds)
            }
            true
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            false
        }
        if (!opened) return null

        val outW = bounds.outWidth
        val outH = bounds.outHeight
        if (outW <= 0 || outH <= 0) return null

        val sampleSize = computeOmniInSampleSize(outW, outH, IMAGE_SIZE * 2)
        val decodeOpts = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inSampleSize = sampleSize
        }

        val decoded = try {
            context.contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, decodeOpts)
            }
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            null
        } ?: return null

        var current = decoded
        try {
            while (current.width >= IMAGE_SIZE * 2 && current.height >= IMAGE_SIZE * 2) {
                val nextW = (current.width / 2).coerceAtLeast(IMAGE_SIZE)
                val nextH = (current.height / 2).coerceAtLeast(IMAGE_SIZE)
                val next = Bitmap.createScaledBitmap(current, nextW, nextH, true)
                if (next !== current) {
                    current.recycle()
                    current = next
                } else {
                    break
                }
            }

            if (current.width != IMAGE_SIZE || current.height != IMAGE_SIZE) {
                val scaled = Bitmap.createScaledBitmap(current, IMAGE_SIZE, IMAGE_SIZE, true)
                if (scaled !== current) {
                    current.recycle()
                    current = scaled
                }
            }

            val pixels = IntArray(IMAGE_SIZE * IMAGE_SIZE)
            current.getPixels(pixels, 0, IMAGE_SIZE, 0, 0, IMAGE_SIZE, IMAGE_SIZE)
            return argbPixelsToChwNormalized(pixels, IMAGE_SIZE, IMAGE_SIZE)
        } finally {
            if (!current.isRecycled) {
                current.recycle()
            }
            if (!decoded.isRecycled) {
                decoded.recycle()
            }
        }
    }

    override fun close() {
        isClosed = true
        idleTimer.cancel()
        engineScope.cancel()

        val (sess, env) = synchronized(this@OmniDebertaEngine) {
            val s = session
            session = null
            val e = ortEnv
            ortEnv = null
            tokenizer = null
            Pair(s, e)
        }

        try {
            sess?.close()
        } catch (_: Throwable) {}
        try {
            env?.close()
        } catch (_: Throwable) {}

        if (sess != null) {
            logSessionEvent("Closed OmniDebertaEngine")
        }
    }
}
