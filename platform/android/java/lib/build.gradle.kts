import com.android.build.api.artifact.SingleArtifact
import org.gradle.api.tasks.Exec

plugins {
    alias(libs.plugins.android.library)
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

    buildFeatures {
        aidl = true
        buildConfig = true
    }

    flavorDimensions += "products"
    productFlavors {
        register("editor") {}
        register("template") {}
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
        named("debug") {
            jniLibs.directories.add("libs/debug")
        }
        named("release") {
            jniLibs.directories.add("libs/release")
        }

        // Editor jni library
        register("editorRelease") {
            jniLibs.directories.add("libs/tools/release")
        }
        register("editorDebug") {
            jniLibs.directories.add("libs/tools/debug")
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

val sconsExecutable by lazy { findSconsExecutable() }

androidComponents {
    onVariants { variant ->
        val flavorName = variant.flavorName
        if (flavorName.isNullOrEmpty()) {
            throw GradleException("Invalid product flavor: $flavorName")
        }

        val buildTypeName = variant.buildType
        if (buildTypeName.isNullOrEmpty() || SUPPORTED_FLAVORS_BUILD_TYPES[flavorName]?.contains(buildTypeName) != true) {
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

        val capitalizedFlavor = flavorName.replaceFirstChar { if (it.isLowerCase()) it.titlecase() else it.toString() }
        val capitalizedBuildType = buildTypeName.replaceFirstChar { if (it.isLowerCase()) it.titlecase() else it.toString() }

        // Update the name of the generated library
        val outputSuffix = sconsTarget
        val renameAarTask = tasks.register<RenameAarTask>("rename${capitalizedFlavor}${capitalizedBuildType}Aar")
        variant.artifacts.use(renameAarTask)
            .wiredWithFiles(RenameAarTask::inputAar, RenameAarTask::outputAar)
            .withName("godot-lib.${outputSuffix}.aar")
            .toTransform(SingleArtifact.AAR)

        for (selectedAbi in SELECTED_ABIS) {
            // Creating gradle task to generate the native libraries for the selected abi.
            val taskName = getSconsTaskName(flavorName, buildTypeName, selectedAbi.name)
            val sconsTask = tasks.register<Exec>(taskName) {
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
            tasks.matching { it.name == "merge${capitalizedFlavor}${capitalizedBuildType}JniLibFolders" }.configureEach {
                dependsOn(sconsTask)
            }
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
			register<MavenPublication>("templateDebug") {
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

			register<MavenPublication>("templateRelease") {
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

			register<MavenPublication>("toolsRelease") {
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
