// Gradle build config for Godot Engine's Android port.
plugins {
	alias(libs.plugins.android.application)
	alias(libs.plugins.google.devtools.ksp)
    id("base")
}

// Retrieve the build number from the environment variable; default to 0 if none is specified.
// The build number is added as a suffix to the version code for upload to the Google Play store.
fun getEditorBuildNumber(): Int {
    var buildNumber = 0
    val versionStatus = System.getenv("GODOT_VERSION_STATUS")
    if (!versionStatus.isNullOrEmpty()) {
		buildNumber = try {
			versionStatus.replace(Regex("[^0-9]"), "").toInt()
		} catch (_: NumberFormatException) {
			0
		}
    }
    return buildNumber
}

// Value by which the Godot version code should be offset by to make room for the build number
val editorBuildNumberOffset = 100

// Return the keystore file used for signing the release build.
fun getGodotKeystoreFile(): File? {
    val keyStore = System.getenv("GODOT_ANDROID_SIGN_KEYSTORE")
    if (keyStore.isNullOrEmpty()) {
        return null
    }
    return file(keyStore)
}

// Return the key alias used for signing the release build.
fun getGodotKeyAlias(): String? {
    return System.getenv("GODOT_ANDROID_KEYSTORE_ALIAS")
}

// Return the password for the key used for signing the release build.
fun getGodotSigningPassword(): String? {
    return System.getenv("GODOT_ANDROID_SIGN_PASSWORD")
}

// Returns true if the environment variables contains the configuration for signing the release
// build.
fun hasReleaseSigningConfigs(): Boolean {
    val keystoreFile = getGodotKeystoreFile()
    val keyAlias = getGodotKeyAlias()
    val signingPassword = getGodotSigningPassword()

    return keystoreFile != null && keystoreFile.isFile
        && !keyAlias.isNullOrEmpty()
        && !signingPassword.isNullOrEmpty()
}

fun generateVersionCode(): Int {
    val libraryVersionCode = getGodotLibraryVersionCode()
    return (libraryVersionCode * editorBuildNumberOffset) + getEditorBuildNumber()
}

fun generateVersionName(): String {
    val libraryVersionName = getGodotLibraryVersionName()
    val buildNumber = getEditorBuildNumber()
    return if (buildNumber == 0) libraryVersionName else "$libraryVersionName.$buildNumber"
}

base {
    archivesName.set("android_editor")
}

android {
    compileSdk = COMPILE_SDK_VERSION
    buildToolsVersion = BUILD_TOOLS_VERSION
    ndkVersion = NDK_VERSION

    namespace = "org.godotengine.editor"

    defaultConfig {
        // The 'applicationId' suffix allows to install Godot 3.x(v3) and 4.x(v4) on the same device
        applicationId = "org.godotengine.editor.v4"
        versionCode = generateVersionCode()
        versionName = generateVersionName()
        minSdk = MIN_SDK_VERSION
        targetSdk = TARGET_SDK_VERSION

        missingDimensionStrategy("products", "editor")
        manifestPlaceholders += mapOf(
            "editorAppName" to "Godot Engine 4",
            "editorBuildSuffix" to ""
        )

        ndk { debugSymbolLevel = "NONE" }

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        // The following argument makes the Android Test Orchestrator run its
        // "pm clear" command after each test invocation. This command ensures
        // that the app's state is completely cleared between tests.
        testInstrumentationRunnerArguments["clearPackageData"] = "true"
    }

    testOptions {
        execution = "ANDROIDX_TEST_ORCHESTRATOR"
    }

    compileOptions {
        sourceCompatibility = JAVA_VERSION
        targetCompatibility = JAVA_VERSION
    }

    signingConfigs {
        register("release") {
            storeFile = getGodotKeystoreFile()
            storePassword = getGodotSigningPassword()
            keyAlias = getGodotKeyAlias()
            keyPassword = getGodotSigningPassword()
        }
    }

    buildFeatures {
        buildConfig = true
    }

    buildTypes {
        named("debug") {
            applicationIdSuffix = ".debug"
            manifestPlaceholders += mapOf("editorBuildSuffix" to " (debug)")
            signingConfig = signingConfigs.getByName("debug")
        }

        register("benchmark") {
            initWith(getByName("release"))
            applicationIdSuffix = ".benchmark"
            manifestPlaceholders += mapOf("editorBuildSuffix" to " (benchmark)")
            signingConfig = signingConfigs.getByName("debug")
            matchingFallbacks += listOf("release")
            isDebuggable = false
        }

        named("release") {
            if (hasReleaseSigningConfigs()) {
                signingConfig = signingConfigs.getByName("release")
            } else {
                // We default to the debug signingConfigs when the release signing configs are not
                // available (e.g: development in Android Studio).
                signingConfig = signingConfigs.getByName("debug")
                // In addition, we update the application ID to allow installing an Android studio release build
                // side by side with a production build from the store.
                applicationIdSuffix = ".release"
                manifestPlaceholders += mapOf("editorBuildSuffix" to " (release)")
            }
        }
    }

    packaging {
        // Debug symbols are kept for development within Android Studio.
        if (shouldNotStrip()) {
            jniLibs {
                keepDebugSymbols += "**/*.so"
            }
        }
    }

    flavorDimensions += "android_distribution"
    productFlavors {
        register("android") {
            dimension = "android_distribution"
            missingDimensionStrategy("products", "editor")
            ndk {
                if (DETECTED_ABIS.isNotEmpty()) {
                    abiFilters += DETECTED_ABIS
                }
            }
        }
        register("horizonos") {
            dimension = "android_distribution"
            missingDimensionStrategy("products", "editor")
            ndk {
                //noinspection ChromeOsAbiSupport
                abiFilters += "arm64-v8a"
            }
            applicationIdSuffix = ".meta"
            versionNameSuffix = "-meta"
            targetSdk = 32
        }
        register("picoos") {
            dimension = "android_distribution"
            missingDimensionStrategy("products", "editor")
            ndk {
                //noinspection ChromeOsAbiSupport
                abiFilters += "arm64-v8a"
            }
            applicationIdSuffix = ".pico"
            versionNameSuffix = "-pico"
            minSdk = 29
            targetSdk = 32
        }
    }
}

dependencies {
    implementation(fileTree(mapOf("dir" to "libs", "include" to listOf("*.jar", "*.aar"))))
	implementation(project(":lib"))

    implementation(libs.androidx.fragment)

    implementation(libs.androidx.window)
    implementation(libs.androidx.core.splashscreen)
    implementation(libs.androidx.constraintlayout)
    implementation(libs.bcprov.jdk15to18)

    implementation(libs.openxr.loader)
    implementation(libs.androidx.profileinstaller)

	// Appfunctions dependencies
	implementation(libs.ini4j)
	implementation(libs.androidx.appfunctions)
	ksp(libs.androidx.appfunctions.compiler)

    // Android XR dependencies
    add("androidImplementation", libs.openxr.vendors.androidxr)
    add("androidImplementation", "androidx.xr.scenecore:scenecore:1.0.0")

    // Meta dependencies
    add("horizonosImplementation", libs.openxr.vendors.meta)
    // Pico dependencies
    add("picoosImplementation", libs.openxr.vendors.pico)

    // Android instrumented test dependencies
    androidTestImplementation(libs.androidx.test.ext.junit)
    androidTestImplementation(libs.androidx.test.espresso.core)
    androidTestImplementation(libs.kotlin.test)
    androidTestImplementation(libs.androidx.test.runner)
    add("androidTestUtil", libs.androidx.test.orchestrator)
}

/*
 * Older versions of our vendor plugin include a loader that we no longer need.
 * This code ensures those are removed.
 */
tasks.withType<com.android.build.gradle.internal.tasks.MergeNativeLibsTask>().configureEach {
    doFirst {
        (externalLibNativeLibs as Iterable<*>).forEach { item ->
            val jniDir = item as File
            if (jniDir.canonicalPath.contains("godot-openxr-") || jniDir.canonicalPath.contains("godotopenxr")) {
                // Delete the 'libopenxr_loader.so' files from the vendors plugin so we only use the version from the
                // openxr loader dependency.
                val armFile = File(jniDir, "arm64-v8a/libopenxr_loader.so")
                if (armFile.exists()) {
                    armFile.delete()
                }
                val x86File = File(jniDir, "x86_64/libopenxr_loader.so")
                if (x86File.exists()) {
                    x86File.delete()
                }
            }
        }
    }
}
