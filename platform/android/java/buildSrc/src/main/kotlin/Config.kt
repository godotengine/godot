/**************************************************************************/
/*  Config.kt                                                             */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/

import org.gradle.api.DefaultTask
import org.gradle.api.GradleException
import org.gradle.api.JavaVersion
import org.gradle.api.Project
import org.gradle.api.file.RegularFileProperty
import org.gradle.api.tasks.InputFile
import org.gradle.api.tasks.OutputFile
import org.gradle.api.tasks.PathSensitive
import org.gradle.api.tasks.PathSensitivity
import org.gradle.api.tasks.TaskAction
import java.io.File

// Android build / SDK constants.
const val COMPILE_SDK_VERSION = 37

/**
 * Also update:
 * - 'editor/export/android_sdk_manager.h#DEFAULT_MIN_SDK_VERSION'
 * - 'platform/android/detect.py#get_min_target_api()'
 */
const val MIN_SDK_VERSION = 24

/**
 * Also update 'editor/export/android_sdk_manager.h#DEFAULT_TARGET_SDK_VERSION'.
 */
const val TARGET_SDK_VERSION = 37

/**
 * Also update 'editor/export/android_sdk_manager.cpp#ANDROID_SDK_PACKAGES[build-tools]'.
 */
const val BUILD_TOOLS_VERSION = "37.0.0"

/**
 * Also update:
 * - 'editor/export/android_sdk_manager.cpp#ANDROID_NDK_PACKAGES[ndk]'
 * - 'platform/android/detect.py#get_ndk_version()'
 */
const val NDK_VERSION = "29.0.14206865"

/**
 * Also update 'editor/export/android_sdk_manager.h#DEFAULT_JAVA_VERSION'.
 */
val JAVA_VERSION = JavaVersion.VERSION_17

enum class SupportedAbi {
	arm32, arm64, x86_32, x86_64
}

enum class SupportedFlavor {
	editor, template
}
/**
 * Used by gradle to specify which architecture to build by default when running
 * `./gradlew build` (this command is usually used by Android Studio).
 * If building from the command line, it's recommended to use the `./gradlew generateGodotTemplates` build command
 * instead after running `scons`.
 */
val SELECTED_ABIS = setOf(SupportedAbi.arm64)

/**
 * Used by the editor module to set abiFilters.
 */
val DETECTED_ABIS = mutableSetOf<String>()

val SUPPORTED_FLAVORS_BUILD_TYPES = mapOf(
	SupportedFlavor.editor.name to listOf("debug", "release"),
	SupportedFlavor.template.name to listOf("debug", "release"),
)

abstract class RenameAarTask : DefaultTask() {
	@get:InputFile
	@get:PathSensitive(PathSensitivity.NAME_ONLY)
	abstract val inputAar: RegularFileProperty

	@get:OutputFile
	abstract val outputAar: RegularFileProperty

	@TaskAction
	fun rename() {
		inputAar.get().asFile.copyTo(outputAar.get().asFile, overwrite = true)
	}
}

fun Project.findSconsExecutable(): File {
	var sconsExecutableFile: File? = null
	val sconsName = "scons"
	val sconsExts = if (org.gradle.internal.os.OperatingSystem.current().isWindows) {
		listOf(".bat", ".cmd", ".ps1", ".exe")
	} else {
		listOf("")
	}
	logger.debug("Looking for $sconsName executable path")
	for (ext in sconsExts) {
		val sconsNameExt = sconsName + ext
		logger.debug("Checking $sconsNameExt")
		sconsExecutableFile = org.gradle.internal.os.OperatingSystem.current().findInPath(sconsNameExt)
		if (sconsExecutableFile != null) {
			// We're done!
			break
		}
		// Check all the options in path
		val allOptions = org.gradle.internal.os.OperatingSystem.current().findAllInPath(sconsNameExt)
		if (allOptions.isNotEmpty()) {
			// Pick the first option and we're done!
			sconsExecutableFile = allOptions[0]
			break
		}
	}
	return sconsExecutableFile
		?: throw GradleException("Unable to find executable path for the '$sconsName' command.")
}

fun Project.getExportPackageName(): String {
    val appId = if (hasProperty("export_package_name")) property("export_package_name")?.toString() ?: "" else ""
    return appId.ifEmpty { "com.godot.game" }
}

fun Project.getExportVersionCode(): Int {
    val versionCode = if (hasProperty("export_version_code")) property("export_version_code")?.toString() ?: "" else ""
    if (versionCode.isEmpty()) return 1
    return versionCode.toIntOrNull() ?: 1
}

fun Project.getExportVersionName(): String {
    val versionName = if (hasProperty("export_version_name")) property("export_version_name")?.toString() ?: "" else ""
    return versionName.ifEmpty { "1.0" }
}

// Note: [defaultMinSdk] default value should be updated to match ''
fun Project.getExportMinSdkVersion(defaultMinSdk: Int = 24): Int {
    val minSdkVersion = if (hasProperty("export_version_min_sdk")) property("export_version_min_sdk")?.toString() ?: "" else ""
    if (minSdkVersion.isEmpty()) return defaultMinSdk
    return minSdkVersion.toIntOrNull() ?: defaultMinSdk
}

// Note: [defaultTargetSdk] default value should be updated to match ''
fun Project.getExportTargetSdkVersion(defaultTargetSdk: Int = 37): Int {
    val targetSdkVersion = if (hasProperty("export_version_target_sdk")) property("export_version_target_sdk")?.toString() ?: "" else ""
    if (targetSdkVersion.isEmpty()) return defaultTargetSdk
    return targetSdkVersion.toIntOrNull() ?: defaultTargetSdk
}

fun Project.generateGodotLibraryVersion(requiredKeysInput: List<String>): Pair<String, Int> {
    var libraryVersionName = ""
    var libraryVersionCode = 0
    val requiredKeys = requiredKeysInput.toMutableList()

    val versionFile = rootDir.resolve("../../../version.py")
    if (versionFile.isFile) {
        val map = mutableMapOf<String, String>()
        val lines = versionFile.readLines()
        for (line in lines) {
            val keyValue = line.split("=")
            if (keyValue.size >= 2) {
                val key = keyValue[0].trim()
                val value = keyValue[1].trim().replace("\"", "")

                if (requiredKeys.contains(key)) {
                    if (value.isNotEmpty()) {
                        map[key] = value
                    }
                    requiredKeys.remove(key)
                }
            }
        }

        if (requiredKeys.isEmpty()) {
            libraryVersionName = map.values.joinToString(".")
            try {
                if (map.containsKey("status")) {
                    val statusValue = map["status"]
                    libraryVersionCode = when {
                        statusValue == null -> 0
                        statusValue.startsWith("dev") -> 1
                        statusValue.startsWith("alpha") -> 2
                        statusValue.startsWith("beta") -> 3
                        statusValue.startsWith("rc") -> 4
                        statusValue.startsWith("stable") -> 5
                        else -> 0
                    }
                }

                map["patch"]?.toIntOrNull()?.let { libraryVersionCode += it * 10 }
                map["minor"]?.toIntOrNull()?.let { libraryVersionCode += it * 1000 }
                map["major"]?.toIntOrNull()?.let { libraryVersionCode += it * 100000 }
            } catch (_: NumberFormatException) {
                libraryVersionCode = 1
            }
        }
    }

    if (libraryVersionName.isEmpty()) {
        libraryVersionName = "custom_build"
    }

    if (libraryVersionCode == 0) {
        libraryVersionCode = 1
    }

    return Pair(libraryVersionName, libraryVersionCode)
}

fun Project.getGodotLibraryVersion(): Pair<String, Int> {
    val requiredKeys = listOf("major", "minor", "patch", "status", "module_config")
    return generateGodotLibraryVersion(requiredKeys)
}

fun Project.getGodotLibraryVersionCode(): Int {
    return getGodotLibraryVersion().second
}

fun Project.getGodotLibraryVersionName(): String {
    return getGodotLibraryVersion().first
}

fun Project.getGodotPublishVersion(): String {
    val requiredKeys = listOf("major", "minor", "patch", "status")
    val (versionName, _) = generateGodotLibraryVersion(requiredKeys)
    return if (!versionName.endsWith("stable")) "$versionName-SNAPSHOT" else versionName
}

private const val VALUE_SEPARATOR_REGEX = "|"

fun Project.getExportEnabledABIs(): Set<String> {
    val enabledABIs = if (hasProperty("export_enabled_abis")) property("export_enabled_abis")?.toString() ?: "" else ""
    val abis = enabledABIs.ifEmpty { "armeabi-v7a|arm64-v8a|x86|x86_64|" }
    val exportAbiFilter = mutableSetOf<String>()
    for (abiName in abis.split(VALUE_SEPARATOR_REGEX)) {
        if (abiName.trim().isNotEmpty()) {
            exportAbiFilter.add(abiName.trim())
        }
    }
    return exportAbiFilter
}

fun Project.getExportPath(): String {
    val exportPath = if (hasProperty("export_path")) property("export_path")?.toString() ?: "" else ""
    return exportPath.ifEmpty { "." }
}

fun Project.getExportFilename(): String {
    val exportFilename = if (hasProperty("export_filename")) property("export_filename")?.toString() ?: "" else ""
    return exportFilename.ifEmpty { "godot_android" }
}

fun Project.getExportEdition(): String {
    val exportEdition = if (hasProperty("export_edition")) property("export_edition")?.toString() ?: "" else ""
    return exportEdition.ifEmpty { "standard" }
}

fun Project.getExportBuildType(): String {
    val exportBuildType = if (hasProperty("export_build_type")) property("export_build_type")?.toString() ?: "" else ""
    return exportBuildType.ifEmpty { "debug" }
}

fun Project.getExportFormat(): String {
    val exportFormat = if (hasProperty("export_format")) property("export_format")?.toString() ?: "" else ""
    return exportFormat.ifEmpty { "apk" }
}

fun Project.getGodotPluginsMavenRepos(): Set<String> {
    val mavenRepos = mutableSetOf<String>()
    if (hasProperty("plugins_maven_repos")) {
        val mavenReposProperty = property("plugins_maven_repos")?.toString() ?: ""
        if (mavenReposProperty.trim().isNotEmpty()) {
            for (mavenRepoUrl in mavenReposProperty.split(VALUE_SEPARATOR_REGEX)) {
                if (mavenRepoUrl.trim().isNotEmpty()) {
                    mavenRepos.add(mavenRepoUrl.trim())
                }
            }
        }
    }
    return mavenRepos
}

fun Project.getGodotPluginsRemoteBinaries(): Set<String> {
    val remoteDeps = mutableSetOf<String>()
    if (hasProperty("plugins_remote_binaries")) {
        val remoteDepsList = property("plugins_remote_binaries")?.toString() ?: ""
        if (remoteDepsList.trim().isNotEmpty()) {
            for (dep in remoteDepsList.split(VALUE_SEPARATOR_REGEX)) {
                if (dep.trim().isNotEmpty()) {
                    remoteDeps.add(dep.trim())
                }
            }
        }
    }
    return remoteDeps
}

fun Project.getGodotPluginsLocalBinaries(): Set<String> {
    val binDeps = mutableSetOf<String>()
    if (hasProperty("plugins_local_binaries")) {
        val pluginsList = property("plugins_local_binaries")?.toString() ?: ""
        if (pluginsList.trim().isNotEmpty()) {
            for (plugin in pluginsList.split(VALUE_SEPARATOR_REGEX)) {
                if (plugin.trim().isNotEmpty()) {
                    binDeps.add(plugin.trim())
                }
            }
        }
    }
    return binDeps
}

fun Project.getDebugKeystoreFile(): String {
    val keystoreFile = if (hasProperty("debug_keystore_file")) property("debug_keystore_file")?.toString() ?: "" else ""
    return keystoreFile.ifEmpty { "." }
}

fun Project.hasCustomDebugKeystore(): Boolean {
    val keystoreFile = File(getDebugKeystoreFile())
    return keystoreFile.isFile
}

fun Project.getDebugKeystorePassword(): String {
    val keystorePassword = if (hasProperty("debug_keystore_password")) property("debug_keystore_password")?.toString() ?: "" else ""
    return keystorePassword.ifEmpty { "android" }
}

fun Project.getDebugKeyAlias(): String {
    val keyAlias = if (hasProperty("debug_keystore_alias")) property("debug_keystore_alias")?.toString() ?: "" else ""
    return keyAlias.ifEmpty { "androiddebugkey" }
}

fun Project.getReleaseKeystoreFile(): String {
    val keystoreFile = if (hasProperty("release_keystore_file")) property("release_keystore_file")?.toString() ?: "" else ""
    return keystoreFile.ifEmpty { "." }
}

fun Project.getReleaseKeystorePassword(): String {
    return if (hasProperty("release_keystore_password")) property("release_keystore_password")?.toString() ?: "" else ""
}

fun Project.getReleaseKeyAlias(): String {
    return if (hasProperty("release_key_alias")) property("release_key_alias")?.toString() ?: "" else ""
}

fun Project.isAndroidStudio(): Boolean {
    return hasProperty("android.injected.invoked.from.ide")
}

fun Project.shouldSign(): Boolean {
    val signFlag = if (hasProperty("perform_signing")) property("perform_signing")?.toString() ?: "" else ""
    val flag = signFlag.ifEmpty {
		if (isAndroidStudio()) "true" else "false"
	}
    return flag.toBoolean()
}

fun Project.shouldNotStrip(): Boolean {
    return isAndroidStudio() || hasProperty("doNotStrip")
}

fun Project.shouldUseLegacyPackaging(): Boolean {
    val legacyPackagingFlag = if (hasProperty("compress_native_libraries")) property("compress_native_libraries")?.toString() ?: "" else ""
    if (legacyPackagingFlag.isNotEmpty()) {
        return legacyPackagingFlag.toBoolean()
    }

    if (getExportMinSdkVersion() <= 29) {
        return true
    }

    return false
}

fun Project.getAddonsDirectory(): String {
    return if (hasProperty("addons_directory")) property("addons_directory")?.toString() ?: "" else ""
}

fun Project.shouldMinify(): Boolean {
    val minifyFlag = if (hasProperty("enable_minification")) property("enable_minification")?.toString() ?: "" else ""
    return minifyFlag.isNotEmpty() && minifyFlag.toBoolean()
}

fun Project.getSconsTaskName(flavor: String, buildType: String, abi: String): String {
	val capitalizedFlavor = flavor.replaceFirstChar { if (it.isLowerCase()) it.titlecase() else it.toString() }
	val capitalizedBuildType = buildType.replaceFirstChar { if (it.isLowerCase()) it.titlecase() else it.toString() }
	val capitalizedAbi = abi.replaceFirstChar { if (it.isLowerCase()) it.titlecase() else it.toString() }
	return "compileGodotNativeLibs$capitalizedFlavor$capitalizedBuildType$capitalizedAbi"
}
