package com.peexr.sift.data.embedding

import android.content.Context
import android.content.res.AssetManager
import kotlinx.coroutines.runBlocking
import okhttp3.Interceptor
import okhttp3.OkHttpClient
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.mockito.Mockito.`when`
import org.mockito.Mockito.mock
import org.mockito.Mockito.times
import org.mockito.Mockito.verify
import java.io.ByteArrayInputStream
import java.io.File
import java.util.concurrent.atomic.AtomicInteger

class OmniDebertaEngineTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun buildOmniImageInputIds_emptyOcr_hasExactWrapperLayout() {
        val ids = buildOmniImageInputIds(IntArray(0))
        assertEquals(261, ids.size)
        assertEquals(1L, ids[0])
        assertEquals(128009L, ids[1])
        assertEquals(128001L, ids[2])
        for (i in 0 until 256) {
            assertEquals(128011L, ids[3 + i])
        }
        assertEquals(128002L, ids[259])
        assertEquals(2L, ids[260])
    }

    @Test
    fun buildOmniImageInputIds_withOcr_placesTokensBeforeSep() {
        val ocrIds = intArrayOf(42, 99, 1234)
        val ids = buildOmniImageInputIds(ocrIds)
        assertEquals(264, ids.size)
        assertEquals(128002L, ids[259])
        assertEquals(42L, ids[260])
        assertEquals(99L, ids[261])
        assertEquals(1234L, ids[262])
        assertEquals(2L, ids[263])
    }

    @Test
    fun buildOmniImageInputIds_exceeding256OcrTokens_capsAt256() {
        val ocrIds = IntArray(300) { 1000 + it }
        val ids = buildOmniImageInputIds(ocrIds)
        assertEquals(261 + 256, ids.size)
        assertEquals(128002L, ids[259])
        for (i in 0 until 256) {
            assertEquals((1000 + i).toLong(), ids[260 + i])
        }
        assertEquals(2L, ids[516])
    }

    @Test
    fun buildOmniTextInputIds_capsAt512KeepingSepLast() {
        val shortIds = intArrayOf(1, 50, 60, 2)
        assertArrayEquals(longArrayOf(1L, 50L, 60L, 2L), buildOmniTextInputIds(shortIds))

        val longIds = IntArray(600) { i -> if (i == 0) 1 else if (i == 599) 2 else 100 + i }
        val capped = buildOmniTextInputIds(longIds)
        assertEquals(512, capped.size)
        assertEquals(1L, capped[0])
        assertEquals(100L + 510L, capped[510])
        assertEquals(2L, capped[511])
    }

    @Test
    fun normalizeOcrText_collapsesWhitespaceTrimsAndHandlesEmpty() {
        assertEquals("", normalizeOcrText(null))
        assertEquals("", normalizeOcrText(""))
        assertEquals("", normalizeOcrText("   \n\t \r  "))
        assertEquals("hello world foo", normalizeOcrText("  hello   world\n\tfoo  "))
        assertEquals("a b", normalizeOcrText("a\u00A0\u00A0b"))
    }

    @Test
    fun argbPixelsToChwNormalized_convertsKnownValuesInChwOrder() {
        // 2x2 image:
        // (0,0): pure Red   0xFFFF0000 -> R=1, G=-1, B=-1
        // (1,0): pure Green 0xFF00FF00 -> R=-1, G=1, B=-1
        // (0,1): pure Blue  0xFF0000FF -> R=-1, G=-1, B=1
        // (1,1): White      0xFFFFFFFF -> R=1, G=1, B=1
        val pixels = intArrayOf(
            0xFFFF0000.toInt(),
            0xFF00FF00.toInt(),
            0xFF0000FF.toInt(),
            0xFFFFFFFF.toInt()
        )
        val chw = argbPixelsToChwNormalized(pixels, width = 2, height = 2)
        assertEquals(12, chw.size)

        // R plane (indices 0..3)
        assertArrayEquals(floatArrayOf(1f, -1f, -1f, 1f), chw.copyOfRange(0, 4), 1e-6f)
        // G plane (indices 4..7)
        assertArrayEquals(floatArrayOf(-1f, 1f, -1f, 1f), chw.copyOfRange(4, 8), 1e-6f)
        // B plane (indices 8..11)
        assertArrayEquals(floatArrayOf(-1f, -1f, 1f, 1f), chw.copyOfRange(8, 12), 1e-6f)
    }

    @Test
    fun computeOmniInSampleSize_keepsBothSidesAtLeast512() {
        assertEquals(1, computeOmniInSampleSize(400, 800, 512))
        assertEquals(1, computeOmniInSampleSize(512, 512, 512))
        assertEquals(2, computeOmniInSampleSize(1080, 2400, 512))
        assertEquals(4, computeOmniInSampleSize(2160, 4800, 512))
    }

    @Test
    fun modelInvalidation_decisionsAndSync() = runBlocking {
        assertTrue(shouldInvalidateEmbeddings(null, OmniDebertaEngine.MODEL_ID))
        assertTrue(shouldInvalidateEmbeddings(EmbeddingEngine.MODEL_ID, OmniDebertaEngine.MODEL_ID))
        assertFalse(shouldInvalidateEmbeddings(OmniDebertaEngine.MODEL_ID, OmniDebertaEngine.MODEL_ID))

        var invalidated = false
        var storedId: String? = null
        val ranMigration = syncEmbeddingModelId(
            storedModelId = EmbeddingEngine.MODEL_ID,
            activeModelId = OmniDebertaEngine.MODEL_ID,
            onInvalidate = { invalidated = true },
            onStoreModelId = { storedId = it }
        )
        assertTrue(ranMigration)
        assertTrue(invalidated)
        assertEquals(OmniDebertaEngine.MODEL_ID, storedId)

        var invalidatedSecondTime = false
        val ranAgain = syncEmbeddingModelId(
            storedModelId = storedId,
            activeModelId = OmniDebertaEngine.MODEL_ID,
            onInvalidate = { invalidatedSecondTime = true },
            onStoreModelId = { storedId = it }
        )
        assertFalse(ranAgain)
        assertFalse(invalidatedSecondTime)
    }

    @Test
    fun omniModelStore_andDownloaderSkipNetworkForLocalOnlyManifest() = runBlocking {
        val extDir = tempFolder.newFolder("extModels")
        val mockContext = mock(Context::class.java)
        `when`(mockContext.getExternalFilesDir("models")).thenReturn(extDir)

        val store = ModelStore.forOmniC2(mockContext)
        assertTrue(store.isLocalOnly)
        assertFalse(store.isInstalled())
        assertEquals(File(extDir, "omnideberta-c2"), store.getModelDir())
        assertEquals(2, store.manifest.size)
        assertTrue(store.manifest.all { it.url.isEmpty() })

        val networkCalls = AtomicInteger(0)
        val client = OkHttpClient.Builder()
            .addInterceptor(Interceptor {
                networkCalls.incrementAndGet()
                throw AssertionError("Network must not be called for local-only Omni manifest")
            })
            .build()

        ModelDownloader(store, client).downloadModels()
        assertEquals(0, networkCalls.get())
        assertTrue(store.state.value is ModelState.NotInstalled)
    }

    @Test
    fun omniEngine_whenNotReadyOrClosed_throwsAndReleasesSafely() = runBlocking {
        val extDir = tempFolder.newFolder("extModels2")
        val mockContext = mock(Context::class.java)
        `when`(mockContext.getExternalFilesDir("models")).thenReturn(extDir)

        val store = ModelStore.forOmniC2(mockContext)
        val engine = OmniDebertaEngine(mockContext, store)

        assertFalse(engine.usesTokenBudgets)
        assertEquals(OmniDebertaEngine.MODEL_ID, engine.modelId)

        try {
            engine.embedText("test")
            fail("Expected IllegalStateException when model is NotInstalled")
        } catch (e: IllegalStateException) {
            assertTrue(e.message?.contains("not ready") == true)
        }

        engine.releaseVisionSession()
        assertFalse(engine.isSessionLoaded())

        engine.close()
        engine.close()

        try {
            engine.embedText("test")
            fail("Expected IllegalStateException when engine is closed")
        } catch (e: IllegalStateException) {
            assertTrue(e.message?.contains("closed") == true)
        }
    }

    @Test
    fun bundledModelStore_reportsInstalledAndExtractsAtomicallyAndReuses() {
        val modelBytes = "onnx-bytes".toByteArray()
        val tokBytes = "tok-json".toByteArray()
        val manifest = listOf(
            ModelFileInfo("model.onnx", "", modelBytes.size.toLong(), "AAA111"),
            ModelFileInfo("tokenizer.json", "", tokBytes.size.toLong(), "BBB222")
        )
        val targetDir = tempFolder.newFolder("bundledTarget")
        val mockAssets = mock(AssetManager::class.java)
        `when`(mockAssets.list("models/test")).thenReturn(arrayOf("model.onnx", "tokenizer.json"))
        `when`(mockAssets.open("models/test/model.onnx")).thenAnswer { ByteArrayInputStream(modelBytes) }
        `when`(mockAssets.open("models/test/tokenizer.json")).thenAnswer { ByteArrayInputStream(tokBytes) }
        val mockContext = mock(Context::class.java)
        `when`(mockContext.assets).thenReturn(mockAssets)

        val store = ModelStore(
            context = mockContext,
            manifest = manifest,
            dirProvider = { targetDir },
            isLocalOnly = true,
            assetSubdir = "models/test"
        )

        assertTrue(store.hasBundledAssets())
        assertTrue(store.isInstalled())
        assertFalse(store.isExtracted())
        assertTrue(store.state.value is ModelState.Ready)

        // First call extracts both files and writes sha256 sidecar markers.
        store.ensureFilesAvailable()
        assertTrue(store.isExtracted())
        assertArrayEquals(modelBytes, File(targetDir, "model.onnx").readBytes())
        assertArrayEquals(tokBytes, File(targetDir, "tokenizer.json").readBytes())
        assertEquals("AAA111", File(targetDir, "model.onnx.sha256").readText())
        assertEquals("BBB222", File(targetDir, "tokenizer.json.sha256").readText())

        // Second call reuses existing extracted files without reopening assets.
        store.ensureFilesAvailable()
        verify(mockAssets, times(1)).open("models/test/model.onnx")
        verify(mockAssets, times(1)).open("models/test/tokenizer.json")
    }

    @Test
    fun bundledModelStore_reextractsOnSameSizeHashMismatch_andKeepsAdbPushedFile() {
        val v1Bytes = "1234567890".toByteArray()
        val v2Bytes = "abcdefghij".toByteArray()
        val manifest = listOf(
            ModelFileInfo("model.onnx", "", v2Bytes.size.toLong(), "HASH_V2")
        )
        val targetDir = tempFolder.newFolder("bundledUpdate")
        val mockAssets = mock(AssetManager::class.java)
        `when`(mockAssets.list("models/test")).thenReturn(arrayOf("model.onnx"))
        `when`(mockAssets.open("models/test/model.onnx")).thenAnswer { ByteArrayInputStream(v2Bytes) }
        val mockContext = mock(Context::class.java)
        `when`(mockContext.assets).thenReturn(mockAssets)

        val store = ModelStore(
            context = mockContext,
            manifest = manifest,
            dirProvider = { targetDir },
            isLocalOnly = true,
            assetSubdir = "models/test"
        )

        // Case 1: existing file with same size and NO marker (adb-pushed) is preserved.
        File(targetDir, "model.onnx").writeBytes(v1Bytes)
        assertTrue(store.isExtracted())
        store.ensureFilesAvailable()
        assertArrayEquals(v1Bytes, File(targetDir, "model.onnx").readBytes())
        verify(mockAssets, times(0)).open("models/test/model.onnx")

        // Case 2: existing file with same size and OLD marker triggers re-extraction.
        File(targetDir, "model.onnx.sha256").writeText("HASH_V1")
        assertFalse(store.isExtracted())
        store.ensureFilesAvailable()
        assertArrayEquals(v2Bytes, File(targetDir, "model.onnx").readBytes())
        assertEquals("HASH_V2", File(targetDir, "model.onnx.sha256").readText())
        verify(mockAssets, times(1)).open("models/test/model.onnx")
    }
}
