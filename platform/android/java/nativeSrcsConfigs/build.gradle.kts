// Non-functional android library used to provide Android Studio editor support to the project.
plugins {
    alias(libs.plugins.android.library)
}

android {
    compileSdk = COMPILE_SDK_VERSION
    buildToolsVersion = BUILD_TOOLS_VERSION
    ndkVersion = NDK_VERSION

    namespace = "org.godotengine.godot"

    defaultConfig {
        minSdk = MIN_SDK_VERSION
    }

    compileOptions {
        sourceCompatibility = JAVA_VERSION
        targetCompatibility = JAVA_VERSION
    }

    packaging {
        resources {
            excludes += listOf("META-INF/LICENSE", "META-INF/NOTICE")
        }
    }

    sourceSets {
        named("main") {
            manifest.srcFile("AndroidManifest.xml")
        }
    }

    externalNativeBuild {
        cmake {
            path("CMakeLists.txt")
        }
    }
}

androidComponents {
    onVariants { variant ->
        val buildTypeName = variant.buildType?.replaceFirstChar {
            if (it.isLowerCase()) it.titlecase() else it.toString()
        } ?: return@onVariants

        val taskPrefix = if (project.path != ":") "${project.path}:" else ""

        // Disable the externalNativeBuild* task as it would cause build failures since the cmake build
        // files is only setup for editing support.
        gradle.startParameter.excludedTaskNames += "${taskPrefix}externalNativeBuild$buildTypeName"
    }
}

dependencies {}
