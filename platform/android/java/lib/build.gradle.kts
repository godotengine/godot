import org.gradle.api.tasks.Exec
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import java.io.File

plugins {
    alias(libs.plugins.android.library)
    id("org.jetbrains.kotlin.android")
	`maven-publish`
	signing
}

dependencies {
    implementation(libs.androidx.fragment)
    implementation(libs.androidx.documentfile)

    testImplementation(libs.junit)
}

val pathToRootDir = "../../../../"

android {
    compileSdk = COMPILE_SDK_VERSION
    buildToolsVersion = BUILD_TOOLS_VERSION
    ndkVersion = NDK_VERSION

    defaultConfig {
        minSdk = MIN_SDK_VERSION

        manifestPlaceholders["godotLibraryVersion"] = getGodotLibraryVersionName()
    }

    namespace = "org.godotengine.godot"

    compileOptions {
        sourceCompatibility = JAVA_VERSION
        targetCompatibility = JAVA_VERSION
    }

    kotlin {
        compilerOptions {
            jvmTarget.set(JvmTarget.JVM_17)
        }
    }

    buildFeatures {
        aidl = true
        buildConfig = true
    }

    flavorDimensions += "products"
    productFlavors {
        create("editor") {}
        create("template") {}
    }

	lint {
		abortOnError = false
		disable += listOf("MissingTranslation", "UnusedResources")
	}

    packaging {
        resources {
            excludes += listOf("META-INF/LICENSE", "META-INF/NOTICE")
        }

        // Debug symbols are kept for development within Android Studio.
        if (shouldNotStrip()) {
            jniLibs {
                keepDebugSymbols += "**/*.so"
            }
        }
    }

    sourceSets {
        getByName("debug") {
            jniLibs.srcDirs("libs/debug")
        }
        getByName("release") {
            jniLibs.srcDirs("libs/release")
        }

        // Editor jni library
        create("editorRelease") {
            jniLibs.srcDirs("libs/tools/release")
        }
        create("editorDebug") {
            jniLibs.srcDirs("libs/tools/debug")
        }
    }

    libraryVariants.configureEach {
        val flavorName = flavorName
        if (flavorName.isNullOrEmpty()) {
            throw GradleException("Invalid product flavor: $flavorName")
        }

        val buildTypeName = buildType.name
        if (buildTypeName.isEmpty() || SUPPORTED_FLAVORS_BUILD_TYPES[flavorName]?.contains(buildTypeName) != true) {
            throw GradleException("Invalid build type: $buildTypeName")
        }

        val debugBuild = buildTypeName == "debug"
		var runTests = debugBuild
        val storeRelease = buildTypeName == "release"

		var sconsTarget = flavorName
        if (sconsTarget == "template") {
            // Tests are not supported on template builds
            runTests = false

            sconsTarget += when (buildTypeName) {
                "release" -> "_release"
                "debug" -> "_debug"
                else -> "_debug"
            }
        }

        // Update the name of the generated library
        val outputSuffix = sconsTarget
        outputs.configureEach {
            val outputImpl = this as com.android.build.gradle.internal.api.BaseVariantOutputImpl
            outputImpl.outputFileName = "godot-lib.${outputSuffix}.aar"
        }

        // Find scons' executable path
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
        val sconsExecutable = sconsExecutableFile
        if (sconsExecutable == null) {
            throw GradleException("Unable to find executable path for the '$sconsName' command.")
        } else {
            logger.debug("Found executable path for $sconsName: ${sconsExecutable.absolutePath}")
        }

        for (selectedAbi in SELECTED_ABIS) {
            // Creating gradle task to generate the native libraries for the selected abi.
            val taskName = getSconsTaskName(flavorName, buildTypeName, selectedAbi.name)
            tasks.register<Exec>(taskName) {
                executable = sconsExecutable.absolutePath
                setArgs(
                    listOf(
                        "--directory=$pathToRootDir",
                        "platform=android",
                        "store_release=$storeRelease",
                        "production=$storeRelease",
                        "dev_mode=$debugBuild",
                        "dev_build=$debugBuild",
                        "debug_symbols=$debugBuild",
                        "tests=$runTests",
                        "target=$sconsTarget",
                        "arch=$selectedAbi",
                        "-j${Runtime.getRuntime().availableProcessors()}"
                    )
                )
            }

            // Schedule the tasks so the generated libs are present before the aar file is packaged.
            val capitalizedFlavor = flavorName.replaceFirstChar { if (it.isLowerCase()) it.titlecase() else it.toString() }
            val capitalizedBuildType = buildTypeName.replaceFirstChar { if (it.isLowerCase()) it.titlecase() else it.toString() }
            tasks.named("merge${capitalizedFlavor}${capitalizedBuildType}JniLibFolders").configure {
                dependsOn(taskName)
            }
        }
    }

    publishing {
        singleVariant("templateDebug") {
            withSourcesJar()
            withJavadocJar()
        }
        singleVariant("templateRelease") {
            withSourcesJar()
            withJavadocJar()
        }
        singleVariant("editorRelease") {
            withSourcesJar()
            withJavadocJar()
        }
    }
}

afterEvaluate {
	val ossrhGroupId = rootProject.extra["ossrhGroupId"]?.toString() ?: ""
	val publishVersion = getGodotPublishVersion()

	val debugPublishArtifactId = "godot-debug"
	val publishArtifactId = "godot"
	val toolsPublishArtifactId = "godot-tools"

	group = ossrhGroupId
	version = publishVersion

	publishing {
		publications {
			create<MavenPublication>("templateDebug") {
				from(components["templateDebug"])

				groupId = ossrhGroupId
				artifactId = debugPublishArtifactId
				version = publishVersion

				pom {
					name.set(debugPublishArtifactId)
					description.set("Godot Engine Android Library - (Debug) Template Build")
					url.set("https://godotengine.org/")
					licenses {
						license {
							name.set("MIT License")
							url.set("https://github.com/godotengine/godot/blob/master/LICENSE.txt")
						}
					}
					developers {
						developer {
							id.set("m4gr3d")
							name.set("Fredia Huya-Kouadio")
							email.set("fhuyakou@gmail.com")
						}
						developer {
							id.set("reduz")
							name.set("Juan Linietsky")
							email.set("reduzio@gmail.com")
						}
						developer {
							id.set("akien-mga")
							name.set("Rémi Verschelde")
							email.set("rverschelde@gmail.com")
						}
						developer {
							id.set("godotengine")
							name.set("Godot Engine contributors")
							email.set("contact@godotengine.org")
						}
					}

					scm {
						connection.set("scm:git:github.com/godotengine/godot.git")
						developerConnection.set("scm:git:ssh://github.com/godotengine/godot.git")
						url.set("https://github.com/godotengine/godot/tree/master")
					}
				}
			}

			create<MavenPublication>("templateRelease") {
				from(components["templateRelease"])

				groupId = ossrhGroupId
				artifactId = publishArtifactId
				version = publishVersion

				pom {
					name.set(publishArtifactId)
					description.set("Godot Engine Android Library - Template Build")
					url.set("https://godotengine.org/")
					licenses {
						license {
							name.set("MIT License")
							url.set("https://github.com/godotengine/godot/blob/master/LICENSE.txt")
						}
					}
					developers {
						developer {
							id.set("m4gr3d")
							name.set("Fredia Huya-Kouadio")
							email.set("fhuyakou@gmail.com")
						}
						developer {
							id.set("reduz")
							name.set("Juan Linietsky")
							email.set("reduzio@gmail.com")
						}
						developer {
							id.set("akien-mga")
							name.set("Rémi Verschelde")
							email.set("rverschelde@gmail.com")
						}
						developer {
							id.set("godotengine")
							name.set("Godot Engine contributors")
							email.set("contact@godotengine.org")
						}
					}

					scm {
						connection.set("scm:git:github.com/godotengine/godot.git")
						developerConnection.set("scm:git:ssh://github.com/godotengine/godot.git")
						url.set("https://github.com/godotengine/godot/tree/master")
					}
				}
			}

			create<MavenPublication>("toolsRelease") {
				from(components["editorRelease"])

				groupId = ossrhGroupId
				artifactId = toolsPublishArtifactId
				version = publishVersion

				pom {
					name.set(toolsPublishArtifactId)
					description.set("Godot Engine Tools Android Library - Editor Build")
					url.set("https://godotengine.org/")
					licenses {
						license {
							name.set("MIT License")
							url.set("https://github.com/godotengine/godot/blob/master/LICENSE.txt")
						}
					}
					developers {
						developer {
							id.set("m4gr3d")
							name.set("Fredia Huya-Kouadio")
							email.set("fhuyakou@gmail.com")
						}
						developer {
							id.set("reduz")
							name.set("Juan Linietsky")
							email.set("reduzio@gmail.com")
						}
						developer {
							id.set("akien-mga")
							name.set("Rémi Verschelde")
							email.set("rverschelde@gmail.com")
						}
						developer {
							id.set("godotengine")
							name.set("Godot Engine contributors")
							email.set("contact@godotengine.org")
						}
					}

					scm {
						connection.set("scm:git:github.com/godotengine/godot.git")
						developerConnection.set("scm:git:ssh://github.com/godotengine/godot.git")
						url.set("https://github.com/godotengine/godot/tree/master")
					}
				}
			}
		}
	}
}

signing {
	useInMemoryPgpKeys(
		rootProject.extra["signing.keyId"]?.toString(),
		rootProject.extra["signing.key"]?.toString(),
		rootProject.extra["signing.password"]?.toString()
	)
	sign(publishing.publications)
}
