package com.peexr.sift

import android.app.Application
import android.util.Log
import com.peexr.sift.data.api.JevApiClient
import com.peexr.sift.data.embedding.EmbeddingScheduler
import com.peexr.sift.data.embedding.ModelDownloader
import com.peexr.sift.data.embedding.ModelStore
import com.peexr.sift.data.embedding.OmniDebertaEngine
import com.peexr.sift.data.embedding.ScreenshotEmbedder
import com.peexr.sift.data.embedding.shouldInvalidateEmbeddings
import com.peexr.sift.data.embedding.syncEmbeddingModelId
import com.peexr.sift.data.local.AppDatabase
import com.peexr.sift.data.local.SettingsManager
import com.peexr.sift.data.perception.PerceptionEngine
import com.peexr.sift.data.repository.ScreenshotRepository
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import okhttp3.OkHttpClient

class SiftApplication : Application() {

    val appScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    // The model CDN connection sometimes goes silent mid-transfer: fail fast and let the downloader resume.
    private val downloadClient: OkHttpClient by lazy {
        OkHttpClient.Builder()
            .connectTimeout(30, java.util.concurrent.TimeUnit.SECONDS)
            .readTimeout(20, java.util.concurrent.TimeUnit.SECONDS)
            .build()
    }

    private var downloadJob: Job? = null

    fun startModelDownload() {
        if (modelStore.isLocalOnly || modelStore.manifest.any { it.url.isBlank() }) {
            return
        }
        synchronized(this) {
            if (downloadJob?.isActive == true) return
            downloadJob = appScope.launch {
                try {
                    ModelDownloader(modelStore, downloadClient).downloadModels(wifiOnly = false)
                } catch (e: CancellationException) {
                    throw e
                } catch (t: Throwable) {
                    Log.e("SiftApplication", "Model download failed", t)
                }
            }
        }
    }

    lateinit var database: AppDatabase
        private set

    lateinit var settingsManager: SettingsManager
        private set

    lateinit var perceptionEngine: PerceptionEngine
        private set

    lateinit var jevApiClient: JevApiClient
        private set

    lateinit var repository: ScreenshotRepository
        private set

    val modelStore: ModelStore by lazy {
        ModelStore.forOmniC2(this)
    }

    private val _embeddingEngine = lazy<ScreenshotEmbedder> {
        OmniDebertaEngine(this, modelStore)
    }
    val embeddingEngine: ScreenshotEmbedder
        get() = _embeddingEngine.value

    override fun onCreate() {
        super.onCreate()

        database = AppDatabase.getDatabase(this)
        settingsManager = SettingsManager(this)
        perceptionEngine = PerceptionEngine(this)

        jevApiClient = JevApiClient(
            apiKeyProvider = { settingsManager.typeSafeApiKey }
        )

        repository = ScreenshotRepository(
            context = this,
            database = database,
            perceptionEngine = perceptionEngine,
            jevApiClient = jevApiClient,
            zThresholdProvider = { settingsManager.autoFillSensitivity.zThreshold }
        )

        val activeModelId = embeddingEngine.modelId
        if (shouldInvalidateEmbeddings(settingsManager.embeddingModelId, activeModelId)) {
            runBlocking(Dispatchers.IO) {
                syncEmbeddingModelId(
                    storedModelId = settingsManager.embeddingModelId,
                    activeModelId = activeModelId,
                    onInvalidate = {
                        database.screenshotDao().clearAllEmbeddings()
                        database.screenshotDao().clearAllAutoMemberships()
                        repository.clearTextEmbeddingCache()
                    },
                    onStoreModelId = { id ->
                        settingsManager.embeddingModelId = id
                    }
                )
            }
        }

        EmbeddingScheduler.enqueueIndexing(this)
        EmbeddingScheduler.syncAutoIndexSchedule(this, settingsManager.autoIndexNewScreenshots)
    }

    override fun onTerminate() {
        super.onTerminate()
        perceptionEngine.close()
        if (_embeddingEngine.isInitialized()) {
            _embeddingEngine.value.close()
        }
    }
}
