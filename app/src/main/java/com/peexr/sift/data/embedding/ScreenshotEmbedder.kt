package com.peexr.sift.data.embedding

import android.net.Uri

/**
 * Common interface for local screenshot embedding engines.
 */
interface ScreenshotEmbedder : AutoCloseable {
    val modelId: String
    val modelStore: ModelStore

    /**
     * Whether this engine uses variable soft-token budgets / IndexingQuality presets.
     * EmbeddingGemma 2 returns true; fixed-input models like OmniDeBERTa return false.
     */
    val usesTokenBudgets: Boolean
        get() = false

    /**
     * Generates a 128-d L2-normalized embedding vector for a text query or collection description.
     */
    suspend fun embedText(query: String): FloatArray

    /**
     * Generates a 128-d L2-normalized embedding vector for the screenshot at [uri],
     * optionally incorporating [ocrText]. Returns null if the image cannot be decoded.
     */
    suspend fun embedImage(uri: Uri, ocrText: String? = null): FloatArray?

    /**
     * Releases any loaded ONNX vision / inference session to free memory when indexing finishes.
     */
    suspend fun releaseVisionSession()
}

/**
 * Pure decision function determining whether persisted embeddings and derived caches
 * must be invalidated because the active embedding model changed (or was not yet recorded).
 */
fun shouldInvalidateEmbeddings(storedModelId: String?, activeModelId: String): Boolean {
    return storedModelId != activeModelId
}

/**
 * Checks whether the active embedding model differs from [storedModelId]; if so, runs
 * [onInvalidate] and persists [activeModelId] via [onStoreModelId].
 *
 * @return true if invalidation ran, false if the stored model ID already matched.
 */
suspend fun syncEmbeddingModelId(
    storedModelId: String?,
    activeModelId: String,
    onInvalidate: suspend () -> Unit,
    onStoreModelId: (String) -> Unit
): Boolean {
    if (!shouldInvalidateEmbeddings(storedModelId, activeModelId)) {
        return false
    }
    onInvalidate()
    onStoreModelId(activeModelId)
    return true
}
