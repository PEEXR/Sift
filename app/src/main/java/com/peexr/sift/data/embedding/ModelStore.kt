package com.peexr.sift.data.embedding

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.File

sealed class ModelState {
    object NotInstalled : ModelState()
    data class Downloading(val bytesDone: Long, val bytesTotal: Long, val currentFile: String) : ModelState()
    object Ready : ModelState()
    data class Failed(val message: String) : ModelState()
}

data class ModelFileInfo(
    val name: String,
    val url: String,
    val sizeBytes: Long,
    val sha256: String,
    val isExternalData: Boolean = false
)

class ModelStore(
    private val context: Context,
    val manifest: List<ModelFileInfo> = MANIFEST,
    private val dirProvider: (Context) -> File = { ctx -> File(ctx.filesDir, "models/embeddinggemma2-q4") },
    val isLocalOnly: Boolean = manifest.any { it.url.isBlank() }
) {

    companion object {
        const val BASE_URL = "https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/resolve/main/"
        const val OMNI_C2_DIR_NAME = "omnideberta-c2"
        const val OMNI_C2_MODEL_FILE = "c2_vision_quantized.onnx"
        const val OMNI_C2_TOKENIZER_FILE = "tokenizer.json"

        val MANIFEST = listOf(
            ModelFileInfo("onnx/model_q4.onnx", BASE_URL + "onnx/model_q4.onnx", 490742, "F9EEBA97ACDDF139B8EE2DDF04BC30DCEAFA88DE93FADF74D7644E0D61A477A9"),
            ModelFileInfo("onnx/model_q4.onnx_data", BASE_URL + "onnx/model_q4.onnx_data", 174028800, "C3975F2D1AB7A1878AE31A7D7A9B7804A827AFF3800B60DFCEAFCE21CAC3DF49", isExternalData = true),
            ModelFileInfo("onnx/vision_encoder_q4.onnx", BASE_URL + "onnx/vision_encoder_q4.onnx", 159400, "7EA284226D4938F0AD921AB091F1D80A9CA699AA802984EF5CD5EEC4F4761D96"),
            ModelFileInfo("onnx/vision_encoder_q4.onnx_data", BASE_URL + "onnx/vision_encoder_q4.onnx_data", 108957696, "0A9D6C927334F152A33DD90874F65D6EA5228999ABE6A450D3F7813677FA704C", isExternalData = true),
            ModelFileInfo("tokenizer.json", BASE_URL + "tokenizer.json", 32170510, "4D777EF5BDC1AA36227ABDFB77C3E49E7B9C892D16E1B6BDA41C393504828BE4")
        )

        val OMNI_C2_MANIFEST = listOf(
            ModelFileInfo(
                name = OMNI_C2_MODEL_FILE,
                url = "",
                sizeBytes = 266347660L,
                sha256 = "790FF955AE07C85CFC029E81B8577BAB7FD306C2C117C2C13C198536E766E36A"
            ),
            ModelFileInfo(
                name = OMNI_C2_TOKENIZER_FILE,
                url = "",
                sizeBytes = 8334337L,
                sha256 = "40284989E6559AD3AA9949AADEC041FDB5AFED85C75020D646FAC2869E9432E7"
            )
        )

        fun forOmniC2(context: Context): ModelStore = ModelStore(
            context = context,
            manifest = OMNI_C2_MANIFEST,
            dirProvider = { ctx ->
                val externalModels = ctx.getExternalFilesDir("models")
                if (externalModels != null) {
                    File(externalModels, OMNI_C2_DIR_NAME)
                } else {
                    File(ctx.filesDir, "models/$OMNI_C2_DIR_NAME")
                }
            },
            isLocalOnly = true
        )
    }

    private val _state = MutableStateFlow<ModelState>(ModelState.NotInstalled)
    val state: StateFlow<ModelState> = _state.asStateFlow()

    fun updateState(newState: ModelState) {
        _state.value = newState
    }

    fun getModelDir(): File {
        val dir = dirProvider(context)
        if (!dir.exists()) {
            dir.mkdirs()
        }
        if (manifest.any { "/" in it.name }) {
            val onnxDir = File(dir, "onnx")
            if (!onnxDir.exists()) {
                onnxDir.mkdirs()
            }
        }
        return dir
    }

    fun getFile(fileInfo: ModelFileInfo): File {
        return File(getModelDir(), fileInfo.name)
    }

    fun isInstalled(): Boolean {
        if (manifest.isEmpty()) return false
        val baseDir = dirProvider(context)
        for (fileInfo in manifest) {
            val file = File(baseDir, fileInfo.name)
            if (!file.exists() || file.length() != fileInfo.sizeBytes) {
                return false
            }
        }
        return true
    }

    fun refreshState(): Boolean {
        val installed = isInstalled()
        if (installed) {
            if (_state.value !is ModelState.Ready) {
                _state.value = ModelState.Ready
            }
        } else if (_state.value is ModelState.Ready) {
            _state.value = ModelState.NotInstalled
        }
        return installed
    }

    fun totalSizeBytes(): Long = manifest.sumOf { it.sizeBytes }

    fun deleteModel() {
        val dir = dirProvider(context)
        if (dir.exists()) {
            dir.deleteRecursively()
        }
        _state.value = ModelState.NotInstalled
    }

    init {
        if (isInstalled()) {
            _state.value = ModelState.Ready
        }
    }
}
