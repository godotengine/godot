import org.gradle.api.tasks.Delete
import org.gradle.api.tasks.bundling.Zip
import java.io.File
import java.util.Collections.emptyList
import kotlin.text.replaceFirstChar

buildscript {
	dependencies {
		classpath(libs.kotlin.gradle.plugin)
	}
}

plugins {
    alias(libs.plugins.android.application) apply false
    alias(libs.plugins.android.library) apply false
    alias(libs.plugins.android.asset.pack) apply false
    alias(libs.plugins.nexus.publish)
    alias(libs.plugins.android.test) apply false
    alias(libs.plugins.android.fused.library) apply false
	alias(libs.plugins.google.devtools.ksp) apply false
}

apply(from = "scripts/publish-root.gradle")

group = extra["ossrhGroupId"]?.toString() ?: ""
version = getGodotPublishVersion()

allprojects {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
        maven { url = uri("https://plugins.gradle.org/m2/") }
        maven { url = uri("https://central.sonatype.com/repository/maven-snapshots/") }
    }
}

enum class SupportedAndroidDistro {
	android, horizonos, picoos
}

enum class SupportedEdition {
	standard, mono
}

val rootDirStr = "../../.."
val binDir = "$rootDirStr/bin/"
val androidEditorBuildsDir = "$binDir/android_editor_builds/"

/**
 * Unless the 'generateNativeLibs` argument is specified, the Godot shared libraries
 * must have been generated (via scons) prior to running the 'generateGodot*' gradle tasks below.
 * This ensures the tasks used to build the shared libraries are excluded from the build task unless
 * 'generateNativeLibs' is specified.
 */
gradle.startParameter.excludedTaskNames.addAll(templateExcludedBuildTask())

// Lazily generate the tasks used for the build process.
for (flavor in SupportedFlavor.entries) {
	val isTemplate = flavor == SupportedFlavor.template
	val supportedBuildTypes = SUPPORTED_FLAVORS_BUILD_TYPES[flavor.name] ?: emptyList()
	for (buildType in supportedBuildTypes) {
		val capitalizedTarget = buildType.replaceFirstChar { if (it.isLowerCase()) it.titlecase() else it.toString() }

		if (isTemplate) {
			// Copy the Godot android library archive file into the app module libs directory.
			// Depends on the library build task to ensure the AAR file is generated prior to copying.
			val copyAARTaskName = "copy${capitalizedTarget}AARToAppModule"
			logger.info("Registering task $copyAARTaskName...")
			tasks.register<Copy>(copyAARTaskName) {
				dependsOn(":lib:assembleTemplate${capitalizedTarget}")
				from("lib/build/outputs/aar")
				include("godot-lib.template_${buildType}.aar")
				into("app/libs/${buildType}")
			}

			// Copy the Godot android library archive file into the root bin directory.
			// Depends on the library build task to ensure the AAR file is generated prior to copying.
			val copyAARToBinTaskName = "copy${capitalizedTarget}AARToBin"
			logger.info("Registering task $copyAARToBinTaskName...")
			tasks.register<Copy>(copyAARToBinTaskName) {
				dependsOn(":lib:assembleTemplate${capitalizedTarget}")
				from("lib/build/outputs/aar")
				include("godot-lib.template_${buildType}.aar")
				into(binDir)
			}

			for (edition in SupportedEdition.entries) {
				val capitalizedEdition =
					edition.name.replaceFirstChar { if (it.isLowerCase()) it.titlecase() else it.toString() }

				// Copy the generated binary template into the Godot bin directory.
				// Depends on the app build task to ensure the binary is generated prior to copying.
				val copyBinaryTaskName = "copy${capitalizedEdition}${capitalizedTarget}BinaryToBin"
				logger.info("Registering task $copyBinaryTaskName...")
				val filenameSuffix =
					if (edition == SupportedEdition.mono) "$edition$capitalizedTarget" else buildType
				tasks.register<Copy>(copyBinaryTaskName) {
					dependsOn(":app:assemble${capitalizedEdition}${capitalizedTarget}")
					from("app/build/outputs/apk/${edition}/${buildType}") {
						include("android_${filenameSuffix}.apk")
					}
					into(binDir)
				}
			}
		} else {
			for (androidDistro in SupportedAndroidDistro.entries) {
				val capitalizedAndroidDistro =
					androidDistro.name.replaceFirstChar { if (it.isLowerCase()) it.titlecase() else it.toString() }

				// Copy the generated editor apk to the bin directory.
				val copyEditorApkTaskName = "copyEditor${capitalizedAndroidDistro}${capitalizedTarget}ApkToBin"
				logger.info("Registering task $copyEditorApkTaskName...")
				tasks.register<Copy>(copyEditorApkTaskName) {
					dependsOn(":editor:assemble${capitalizedAndroidDistro}${capitalizedTarget}")
					from("editor/build/outputs/apk/${androidDistro}/${buildType}") {
						include("android_editor-${androidDistro}-${buildType}*.apk")
					}
					into(androidEditorBuildsDir)
				}

				// Copy the generated editor aab to the bin directory.
				val copyEditorAabTaskName = "copyEditor${capitalizedAndroidDistro}${capitalizedTarget}AabToBin"
				logger.info("Registering task $copyEditorAabTaskName...")
				tasks.register<Copy>(copyEditorAabTaskName) {
					dependsOn(":editor:bundle${capitalizedAndroidDistro}${capitalizedTarget}")
					from("editor/build/outputs/bundle/${androidDistro}${capitalizedTarget}")
					into(androidEditorBuildsDir)
					include("android_editor-${androidDistro}-${buildType}*.aab")
				}
			}
		}
	}
}

/**
 * Generate Godot gradle build template by zipping the source files from the app directory, as well
 * as the AAR files generated by 'copyDebugAAR' and 'copyReleaseAAR'.
 * The zip file also includes some gradle tools to enable gradle builds from the Godot Editor.
 */
val zipGradleBuild = tasks.register<Zip>("zipGradleBuild") {
    onlyIf {
        val genTemplates = tasks.findByName("generateGodotTemplates")?.state?.executed == true
        val genMonoTemplates = tasks.findByName("generateGodotMonoTemplates")?.state?.executed == true
        genTemplates || genMonoTemplates
    }
    doFirst {
        logger.lifecycle("Generating Godot gradle build template")
    }
    from(
        fileTree("app") {
            exclude(
                "dataLib/src/main/assets/**",
                "libs/exportedProjectAAR/**",
                "src/androidTestInstrumented/**",
                "src/instrumented/**",
                "src/main/assets/**",
                "**/build/**",
                "**/.gradle/**",
                "**/*.iml"
            )
        },
        fileTree(".") {
            include("gradle/**", "buildSrc/**")
			exclude("**/build/**", "**/.gradle/**", "**/*.iml", "**/.kotlin/**")
        }
    )
	from("gradlew") {
		filePermissions {
			unix("rwxr-xr-x") // Equivalent to 0755
		}
	}
	from("gradlew.bat") {
		filePermissions {
			unix("rwxr-xr-x") // Equivalent to 0755
		}
	}
    include("**/*")
    archiveFileName.set("android_source.zip")
    destinationDirectory.set(file(binDir))
}

/**
 * Returns true if the scons build tasks responsible for generating the Godot native shared
 * libraries should be excluded.
 */
fun excludeSconsBuildTask(): Boolean {
    return !isAndroidStudio() && !project.hasProperty("generateNativeLibs")
}

/**
 * Generates the list of build tasks that should be excluded from the build process.
 */
fun templateExcludedBuildTask(): List<String> {
    // We exclude these gradle tasks so we can run the scons command manually.
    val excludedTasks = mutableListOf<String>()
    if (excludeSconsBuildTask()) {
        logger.info("Excluding Android studio build tasks")

        for (flavor in SupportedFlavor.entries) {
            val supportedBuildTypes = SUPPORTED_FLAVORS_BUILD_TYPES[flavor.name] ?: emptyList()
            for (buildType in supportedBuildTypes) {
                for (abi in SELECTED_ABIS) {
                    excludedTasks.add(":lib:" + getSconsTaskName(flavor.name, buildType, abi.name))
                }
            }
        }
    }
    return excludedTasks
}

/**
 * Generates the build tasks for the given flavor.
 *
 * @param flavor Must be one of the supported flavors ('template' / 'editor')
 * @param edition Must be one of the supported editions ('standard' / 'mono')
 * @param androidDistro Must be one of the supported Android distributions ('android' / 'horizonos' / 'picoos')
 */
fun generateBuildTasks(
    flavor: SupportedFlavor = SupportedFlavor.template,
    edition: SupportedEdition = SupportedEdition.standard,
    androidDistro: SupportedAndroidDistro = SupportedAndroidDistro.android
): List<TaskProvider<out Task>> {
    if (edition == SupportedEdition.mono && flavor != SupportedFlavor.template) {
        throw GradleException("'mono' edition only supports the 'template' flavor.")
    }

    val buildTasks = mutableListOf<TaskProvider<out Task>>()

	// Only build the binaries for which we have native shared libraries unless we intend to run the scons build tasks.
    val excludeSconsBuildTasks = excludeSconsBuildTask()
    val isTemplate = flavor == SupportedFlavor.template
    val libsDir = if (isTemplate) "lib/libs/" else "lib/libs/tools/"
    val validAbis = listOf("arm64-v8a", "armeabi-v7a", "x86_64", "x86")
    val targets = SUPPORTED_FLAVORS_BUILD_TYPES[flavor.name] ?: emptyList()

    for (target in targets) {
        val targetLibs = File(libsDir + target)
        if (targetLibs.isDirectory) {
            targetLibs.listFiles()?.forEach { abiDir ->
                if (abiDir.isDirectory && validAbis.contains(abiDir.name) && (abiDir.listFiles()?.isNotEmpty() == true)) {
					DETECTED_ABIS.add(abiDir.name)
                }
            }
        }

        if (!excludeSconsBuildTasks || (targetLibs.isDirectory && targetLibs.listFiles()?.isNotEmpty() == true)) {
            val capitalizedTarget = target.replaceFirstChar { if (it.isLowerCase()) it.titlecase() else it.toString() }
            val capitalizedEdition = edition.name.replaceFirstChar { if (it.isLowerCase()) it.titlecase() else it.toString() }
			val capitalizedAndroidDistro = androidDistro.name.replaceFirstChar { if (it.isLowerCase()) it.titlecase() else it.toString() }
            if (isTemplate) {
				// The task copies the Godot android library archive file into the app module libs directory.
				// It depends on the library build task to ensure the AAR file is generated prior to copying.
                val copyAARTaskName = "copy${capitalizedTarget}AARToAppModule"
				val existingAARTask = tasks.named(copyAARTaskName)
				buildTasks.add(existingAARTask)

				// The task copies the Godot android library archive file into the root bin directory.
				// It depends on the library build task to ensure the AAR file is generated prior to copying.
                val copyAARToBinTaskName = "copy${capitalizedTarget}AARToBin"
				val existingBinTask = tasks.named(copyAARToBinTaskName)
				buildTasks.add(existingBinTask)

				// This task copies the generated binary template into the Godot bin directory.
				// It depends on the app build task to ensure the binary is generated prior to copying.
                val copyBinaryTaskName = "copy${capitalizedEdition}${capitalizedTarget}BinaryToBin"
				val existingBinaryTask = tasks.named(copyBinaryTaskName)
				buildTasks.add(existingBinaryTask)
            } else {
				// This task copies the generated editor apk to the bin directory.
                val copyEditorApkTaskName = "copyEditor${capitalizedAndroidDistro}${capitalizedTarget}ApkToBin"
                val existingApkTask = tasks.named(copyEditorApkTaskName)
				buildTasks.add(existingApkTask)

				// This task copies the generated editor aab to the bin directory.
                val copyEditorAabTaskName = "copyEditor${capitalizedAndroidDistro}${capitalizedTarget}AabToBin"
                val existingAabTask = tasks.named(copyEditorAabTaskName)
				buildTasks.add(existingAabTask)
            }
        } else {
            logger.info("No native shared libs for target $target. Skipping build.")
        }
    }

    return buildTasks
}

/**
 * Generate the Godot Editor binaries for Android devices.
 */
tasks.register("generateGodotEditor") {
    dependsOn(generateBuildTasks(SupportedFlavor.editor, SupportedEdition.standard, SupportedAndroidDistro.android))
}

/**
 * Generate the Godot Editor binaries for HorizonOS devices.
 */
tasks.register("generateGodotHorizonOSEditor") {
    dependsOn(generateBuildTasks(SupportedFlavor.editor, SupportedEdition.standard, SupportedAndroidDistro.horizonos))
}

/**
 * Generate the Godot Editor binaries for PicoOS devices.
 */
tasks.register("generateGodotPicoOSEditor") {
    dependsOn(generateBuildTasks(SupportedFlavor.editor, SupportedEdition.standard, SupportedAndroidDistro.picoos))
}

/**
 * Master task used to coordinate the tasks defined above to generate the set of Godot templates.
 */
tasks.register("generateGodotTemplates") {
    dependsOn(generateBuildTasks(SupportedFlavor.template))
    finalizedBy(zipGradleBuild)
}

/**
 * Master task used to coordinate the tasks defined above to generate the set of Godot templates
 * for the 'mono' edition of the engine.
 */
tasks.register("generateGodotMonoTemplates") {
    dependsOn(generateBuildTasks(SupportedFlavor.template, SupportedEdition.mono))
    finalizedBy(zipGradleBuild)
}

tasks.register<Delete>("clean") {
    dependsOn("cleanGodotEditor", "cleanGodotTemplates")
}

/**
 * Clean the generated editor artifacts.
 */
tasks.register<Delete>("cleanGodotEditor") {
	// Delete the generated native tools libs
    delete("lib/libs/tools")

	// Delete the library generated AAR files
    delete("lib/build/outputs/aar")

	// Delete the generated binary apks
    delete("editor/build/outputs/apk")

	// Delete the generated aab binaries
    delete("editor/build/outputs/bundle")

	// Delete the Godot editor apks & aabs in the Godot bin directory
    delete(androidEditorBuildsDir)
}

/**
 * Clean the generated template artifacts.
 */
tasks.register<Delete>("cleanGodotTemplates") {
	// Delete the generated native libs
    delete("lib/libs")

	// Delete the library generated AAR files
    delete("lib/build/outputs/aar")

	// Delete the app libs directory contents
    delete("app/libs")

	// Delete the generated binary apks
    delete("app/build/outputs/apk")

	// Delete the Godot templates in the Godot bin directory
    delete("$binDir/android_debug.apk")
    delete("$binDir/android_release.apk")
    delete("$binDir/android_monoDebug.apk")
    delete("$binDir/android_monoRelease.apk")
    delete("$binDir/android_source.zip")
    delete("$binDir/godot-lib.template_debug.aar")
    delete("$binDir/godot-lib.template_release.aar")

	// Cover deletion for the libs using the deprecated naming scheme
    delete("$binDir/godot-lib.debug.aar")
    delete("$binDir/godot-lib.release.aar")

	// Delete the native debug symbols files.
    delete("$binDir/android-editor-debug-native-symbols.zip")
    delete("$binDir/android-editor-release-native-symbols.zip")
    delete("$binDir/android-template-debug-native-symbols.zip")
    delete("$binDir/android-template-release-native-symbols.zip")
}
