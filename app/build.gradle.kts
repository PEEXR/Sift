import java.io.FileInputStream
import java.util.Properties
import org.gradle.api.DefaultTask
import org.gradle.api.GradleException
import org.gradle.api.file.DirectoryProperty
import org.gradle.api.file.RegularFileProperty
import org.gradle.api.tasks.InputFile
import org.gradle.api.tasks.OutputDirectory
import org.gradle.api.tasks.PathSensitive
import org.gradle.api.tasks.PathSensitivity
import org.gradle.api.tasks.TaskAction

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
    id("org.jetbrains.kotlin.plugin.serialization")
    id("com.google.devtools.ksp")
}

android {
    namespace = "com.peexr.sift"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.peexr.sift"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "1.0.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        vectorDrawables {
            useSupportLibrary = true
        }
    }

    val keystorePropertiesFile = System.getenv("SIFT_KEYSTORE_PROPERTIES")?.takeIf { it.isNotBlank() }?.let { file(it) }
        ?: file("${System.getProperty("user.home")}/.sift-signing/keystore.properties")
    val hasKeystore = keystorePropertiesFile.exists() && keystorePropertiesFile.isFile

    if (!hasKeystore) {
        logger.warn("Keystore properties file not found ($keystorePropertiesFile). Release build will be unsigned.")
    }

    signingConfigs {
        create("release") {
            if (hasKeystore) {
                val properties = Properties().apply {
                    FileInputStream(keystorePropertiesFile).use { load(it) }
                }
                storeFile = file(properties.getProperty("storeFile"))
                storePassword = properties.getProperty("storePassword")
                keyAlias = properties.getProperty("keyAlias")
                keyPassword = properties.getProperty("keyPassword")
            }
        }
    }

    buildTypes {
        release {
            if (hasKeystore) {
                signingConfig = signingConfigs.getByName("release")
            }
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            isDebuggable = false
            // ONNX Runtime ships ~35-40 MB per ABI; every supported phone is arm64 (emulators use a debug build).
            ndk {
                abiFilters += listOf("arm64-v8a")
            }
        }
        // Release-like build for measuring performance on device: not debuggable, debug-signed so it
        // installs over the debug app and keeps its data (model files, database).
        create("benchmark") {
            initWith(getByName("release"))
            signingConfig = signingConfigs.getByName("debug")
            matchingFallbacks += listOf("release")
            isDebuggable = false
            isMinifyEnabled = false
            isShrinkResources = false
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildFeatures {
        compose = true
    }
    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
        jniLibs {
            pickFirsts += "**/libc++_shared.so"
        }
    }
}

abstract class BundleOmniModelAssetsTask : DefaultTask() {
    @get:InputFile
    @get:PathSensitive(PathSensitivity.NAME_ONLY)
    abstract val modelFile: RegularFileProperty

    @get:InputFile
    @get:PathSensitive(PathSensitivity.NAME_ONLY)
    abstract val tokenizerFile: RegularFileProperty

    @get:OutputDirectory
    abstract val outputDir: DirectoryProperty

    @TaskAction
    fun copyAssets() {
        val model = modelFile.get().asFile
        val tokenizer = tokenizerFile.get().asFile
        val missing = listOf(model, tokenizer).filterNot { it.isFile }
        if (missing.isNotEmpty()) {
            throw GradleException(
                "Missing bundled OmniDeBERTa model files: ${missing.joinToString { it.absolutePath }}"
            )
        }
        val destDir = outputDir.get().asFile.resolve("models/omnideberta-c2")
        destDir.mkdirs()
        listOf(model, tokenizer).forEach { src ->
            val dst = destDir.resolve(src.name)
            if (!dst.exists() || dst.length() != src.length() || dst.lastModified() < src.lastModified()) {
                src.copyTo(dst, overwrite = true)
            }
        }
    }
}

val bundleOmniModelAssets = tasks.register<BundleOmniModelAssetsTask>("bundleOmniModelAssets") {
    modelFile.set(rootProject.layout.projectDirectory.file("tools/finetune/runs/full/c2_vision_quantized.onnx"))
    tokenizerFile.set(rootProject.layout.projectDirectory.file("tools/finetune/score_local/models/tokenizer.json"))
}

androidComponents {
    onVariants { variant ->
        variant.sources.assets?.addGeneratedSourceDirectory(
            bundleOmniModelAssets,
            BundleOmniModelAssetsTask::outputDir
        )
    }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2026.06.01")
    implementation(composeBom)
    androidTestImplementation(composeBom)

    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.6")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.6")
    implementation("androidx.activity:activity-compose:1.9.3")

    // Jetpack Compose & Material 3 Expressive
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3:1.5.0-alpha18")
    implementation("androidx.compose.material:material-icons-extended")
    implementation("androidx.compose.animation:animation")
    implementation("androidx.navigation:navigation-compose:2.8.2")

    // Image loading
    implementation("io.coil-kt:coil-compose:2.7.0")

    // Google ML Kit (On-Device OCR & Image Labeling)
    implementation("com.google.android.gms:play-services-mlkit-text-recognition:19.0.1")
    implementation("com.google.android.gms:play-services-mlkit-image-labeling:16.0.8")

    // HTTP Networking & JSON Serialization
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("com.squareup.okhttp3:logging-interceptor:4.12.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.7.3")

    // ONNX Runtime (On-Device ML Inference)
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.30.0")

    // Coroutines & Task Await for ML Kit
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-play-services:1.8.1")

    // WorkManager (Background Indexing)
    implementation("androidx.work:work-runtime-ktx:2.9.1")

    // Room Database
    val roomVersion = "2.8.5"
    implementation("androidx.room:room-runtime:$roomVersion")
    implementation("androidx.room:room-ktx:$roomVersion")
    ksp("androidx.room:room-compiler:$roomVersion")
    // Bundled SQLite with FTS5 support (system SQLite may lack the fts5 module)
    implementation("com.github.requery:sqlite-android:3.49.0")

    // Testing
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.mockito:mockito-core:5.13.0")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.6.1")
    androidTestImplementation("androidx.compose.ui:ui-test-junit4")
    debugImplementation("androidx.compose.ui:ui-tooling")
    debugImplementation("androidx.compose.ui:ui-test-manifest")
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}
