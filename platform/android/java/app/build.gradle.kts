
import com.android.build.api.variant.VariantOutputConfiguration
import java.io.File

buildscript {
	dependencies {
		classpath(libs.kotlin.gradle.plugin)
	}
}

// Gradle build config for Godot Engine's Android port.
plugins {
    alias(libs.plugins.android.application)
	alias(libs.plugins.android.fused.library) apply false
	alias(libs.plugins.android.library) apply false
	alias(libs.plugins.android.asset.pack) apply false
}

allprojects {
	repositories {
		google()
		maven { url = uri("https://maven-central.storage-download.googleapis.com/maven2/") }
		gradlePluginPortal()
		maven { url = uri("https://plugins.gradle.org/m2/") }
		maven {
			url = uri("https://central.sonatype.com/repository/maven-snapshots/")
			mavenContent {
				snapshotsOnly()
			}
		}
		mavenCentral()

        // Godot user plugins custom maven repos
        val mavenRepos = getGodotPluginsMavenRepos()
        if (mavenRepos.isNotEmpty()) {
            for (repoUrl in mavenRepos) {
                maven {
                    url = uri(repoUrl)
                }
            }
        }
    }
}

val monoImplementation = configurations.create("monoImplementation")

dependencies {
    // Android instrumented test dependencies
    androidTestImplementation(libs.androidx.test.ext.junit)
    androidTestImplementation(libs.androidx.test.espresso.core)
    androidTestImplementation(libs.kotlin.test)
    androidTestImplementation(libs.androidx.test.runner)
    add("androidTestUtil", libs.androidx.test.orchestrator)

    implementation(libs.androidx.fragment)
    implementation(libs.androidx.core.splashscreen)
    implementation(libs.androidx.documentfile)

    // Check if we have an exported project AAR to be used as the app core.
    // This is mostly used for development. See https://docs.godotengine.org/en/latest/engine_details/development/configuring_an_ide/android_studio.html#building-debugging-the-app-module
    val exportedProjectAARDirPath = "libs/exportedProjectAAR"
    val exportedProjectAARDir = file(exportedProjectAARDirPath)
    val exportedProjectAARFiles = if (exportedProjectAARDir.exists()) exportedProjectAARDir.list() else null
    val hasExportedProjectAAR = !exportedProjectAARFiles.isNullOrEmpty()
    if (hasExportedProjectAAR) {
        implementation(fileTree(mapOf("dir" to exportedProjectAARDirPath, "include" to listOf("**/*.jar", "**/*.aar"))))
    } else {
        implementation(project(":dataLib"))
        implementation(project(":fusedDepsLib"))
    }

    if (rootProject.findProject(":lib") != null) {
        implementation(project(":lib"))
    } else if (rootProject.findProject(":godot:lib") != null) {
        implementation(project(":godot:lib"))
    } else {
        // Godot gradle build mode. In this scenario this project is the only one around and the Godot
        // library is available through the pre-generated godot-lib.*.aar android archive files.
        add("debugImplementation", fileTree(mapOf("dir" to "libs/debug", "include" to listOf("**/*.jar", "**/*.aar"))))
        add("releaseImplementation", fileTree(mapOf("dir" to "libs/release", "include" to listOf("**/*.jar", "**/*.aar"))))
    }

    // Godot user plugins remote dependencies
    val remoteDeps = getGodotPluginsRemoteBinaries()
    if (remoteDeps.isNotEmpty()) {
        val platformRegex = Regex("""^\s*(platform|enforcedPlatform)\s*\(\s*['"]*(\S+)['"]*\s*\)$""")
        for (dep in remoteDeps) {
            val match = platformRegex.find(dep)
            if (match != null) {
                val kind = match.groupValues[1]
                val target = match.groupValues[2]
                when (kind) {
                    "platform" -> implementation(platform(target))
                    "enforcedPlatform" -> implementation(enforcedPlatform(target))
                    else -> throw GradleException("Invalid remote platform dependency: $dep")
                }
            } else {
                // This is handled in ':fusedDepsLib:build.gradle'
            }
        }
    }

    // Godot user plugins local dependencies
    val pluginsBinaries = getGodotPluginsLocalBinaries()
    if (pluginsBinaries.isNotEmpty()) {
        implementation(files(pluginsBinaries))
    }

    // Automatically pick up local dependencies in res://addons
    val addonsDirectory = getAddonsDirectory()
    if (addonsDirectory.isNotBlank()) {
        implementation(fileTree(mapOf("dir" to addonsDirectory, "include" to listOf("*.jar", "*.aar"))))
    }

    // .NET dependencies
    val jar = "../../../../modules/mono/thirdparty/libSystem.Security.Cryptography.Native.Android.jar"
    if (file(jar).exists()) {
        monoImplementation(files(jar))
    }
}

android {
    compileSdk = COMPILE_SDK_VERSION
    buildToolsVersion = BUILD_TOOLS_VERSION
    ndkVersion = NDK_VERSION

    compileOptions {
        sourceCompatibility = JAVA_VERSION
        targetCompatibility = JAVA_VERSION
    }

    assetPacks += listOf(":assetPackInstallTime")

    namespace = "com.godot.game.app"

    androidResources {
        // The default ignore pattern for the 'assets' directory includes hidden files and directories which are used by Godot projects.
        ignoreAssetsPattern = "!.svn:!.git:!.gitignore:!.ds_store:!*.scc:!CVS:!thumbs.db:!picasa.ini:!*~"
    }

    defaultConfig {
        ndk {
            debugSymbolLevel = "NONE"
            val exportAbiList = getExportEnabledABIs()
            if (exportAbiList.isNotEmpty()) {
                abiFilters += exportAbiList
            }
        }

        // Feel free to modify the application id to your own.
        applicationId = getExportPackageName()
        versionCode = getExportVersionCode()
        versionName = getExportVersionName()
        minSdk = getExportMinSdkVersion()
        targetSdk = getExportTargetSdkVersion()

        missingDimensionStrategy("products", "template")

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        // The following argument makes the Android Test Orchestrator run its
        // "pm clear" command after each test invocation. This command ensures
        // that the app's state is completely cleared between tests.
        testInstrumentationRunnerArguments["clearPackageData"] = "true"
    }

    testOptions {
        execution = "ANDROIDX_TEST_ORCHESTRATOR"
    }

    lint {
        abortOnError = false
        disable += listOf("MissingTranslation", "UnusedResources")
    }

    packaging {
        resources {
            excludes += listOf("META-INF/LICENSE", "META-INF/NOTICE")
            pickFirsts += listOf(
                "lib/x86/libc++_shared.so",
                "lib/x86_64/libc++_shared.so",
                "lib/armeabi-v7a/libc++_shared.so",
                "lib/arm64-v8a/libc++_shared.so"
            )
        }

        // Debug symbols are kept for development within Android Studio.
        if (shouldNotStrip()) {
            jniLibs {
                keepDebugSymbols += "**/*.so"
            }
        }

        jniLibs {
            // Setting this to true causes AGP to package compressed native libraries when building the app
            // For more background, see:
            // - https://developer.android.com/build/releases/past-releases/agp-3-6-0-release-notes#extractNativeLibs
            // - https://stackoverflow.com/a/44704840
            useLegacyPackaging = shouldUseLegacyPackaging()
        }
    }

    signingConfigs {
        named("debug") {
            if (hasCustomDebugKeystore()) {
                storeFile = File(getDebugKeystoreFile())
                storePassword = getDebugKeystorePassword()
                keyAlias = getDebugKeyAlias()
                keyPassword = getDebugKeystorePassword()
            }
        }

        register("release") {
            val keystoreFile = File(getReleaseKeystoreFile())
            if (keystoreFile.isFile) {
                storeFile = keystoreFile
                storePassword = getReleaseKeystorePassword()
                keyAlias = getReleaseKeyAlias()
                keyPassword = getReleaseKeystorePassword()
            }
        }
    }

    buildFeatures {
        buildConfig = true
    }

    buildTypes {
        named("debug") {
            // Signing is skipped for prebuilt builds, but performed for Godot gradle builds.
            signingConfig = if (shouldSign()) signingConfigs.getByName("debug") else null
        }

        named("release") {
            isMinifyEnabled = shouldMinify()
            isShrinkResources = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")

            // Signing is skipped for prebuilt builds, but performed for Godot gradle builds.
            signingConfig = if (shouldSign()) signingConfigs.getByName("release") else null
        }
    }

    flavorDimensions += "edition"

    productFlavors {
        // Product flavor for the standard (no .net support) builds.
        register("standard") {
            isDefault = true
        }

        // Product flavor for the Mono (.net) builds.
        register("mono") {}

        // Product flavor used for running instrumented tests.
        register("instrumented") {
            applicationIdSuffix = ".instrumented"
            versionNameSuffix = "-instrumented"
        }
    }

    sourceSets {
        named("main") {
            res.directories.add("res")
        }
        named("debug") {
            jniLibs.directories.addAll(listOf("libs/debug", "libs/debug/vulkan_validation_layers"))
        }
        named("release") {
            jniLibs.directories.add("libs/release")
        }
    }
}

androidComponents {
    onVariants { variant ->
        val filenameSuffix = if (variant.flavorName == "mono") variant.name else variant.buildType
        val variantOutput = variant.outputs.first {
            // We match against the variant output of type SINGLE, which represents the output for the main APK.
            it.outputType == VariantOutputConfiguration.OutputType.SINGLE
        }
        variantOutput.outputFileName.set("android_${filenameSuffix}.apk")
    }
}

val copyAndRenameBinary = tasks.register<Copy>("copyAndRenameBinary") {
    // The 'doNotTrackState' is added to disable gradle's up-to-date checks for output files
    // and directories. Otherwise this check may cause permissions access failures on Windows
    // machines.
    doNotTrackState("No need for up-to-date checks for the copy-and-rename operation")

    val exportFormat = getExportFormat()

    var sourceFilename = ""
    var sourceFilepath = ""
    if (exportFormat == "aar") {
        sourceFilename = "fusedDepsLib.aar"

        val fusedDepsLibProject = findProject(":fusedDepsLib")
        sourceFilepath = "${fusedDepsLibProject?.layout?.buildDirectory?.get()}/outputs/aar/$sourceFilename"
    } else {
        val exportEdition = getExportEdition()
        val exportBuildType = getExportBuildType()
        val exportBuildTypeCapitalized = exportBuildType.replaceFirstChar { if (it.isLowerCase()) it.titlecase() else it.toString() }

        if (exportFormat == "aab") {
            val filenameSuffix = "$exportEdition-$exportBuildType"
            sourceFilename = "${project.name}-$filenameSuffix.aab"
            sourceFilepath = "${layout.buildDirectory.get()}/outputs/bundle/$exportEdition$exportBuildTypeCapitalized/$sourceFilename"
        } else {
            val filenameSuffix = if (exportEdition == "mono") "$exportEdition$exportBuildTypeCapitalized" else exportBuildType
            sourceFilename = "android_$filenameSuffix.apk"
            sourceFilepath = "${layout.buildDirectory.get()}/outputs/apk/$exportEdition/$exportBuildType/$sourceFilename"
        }
    }

    from(sourceFilepath)
    into(getExportPath())
    rename(sourceFilename, getExportFilename())
}

/**
 * Used to validate the version of the Java SDK used for the Godot gradle builds.
 */
tasks.register("validateJavaVersion") {
    if (!JavaVersion.current().isCompatibleWith(JAVA_VERSION)) {
        throw GradleException("Invalid Java version ${JavaVersion.current()}. Version $JAVA_VERSION is the minimum supported Java version for Godot gradle builds.")
    }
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

/*
When they're scheduled to run, the copy*AARToAppModule tasks generate dependencies for the 'app'
module, so we're ensuring the ':app:preBuild' task is set to run after those tasks.
 */
val preBuild = tasks.named("preBuild")
if (rootProject.tasks.findByPath("copyDebugAARToAppModule") != null) {
    preBuild.configure { mustRunAfter(rootProject.tasks.named("copyDebugAARToAppModule")) }
}
if (rootProject.tasks.findByPath("copyReleaseAARToAppModule") != null) {
    preBuild.configure { mustRunAfter(rootProject.tasks.named("copyReleaseAARToAppModule")) }
}
