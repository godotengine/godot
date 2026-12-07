import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.android.library)
	id("org.jetbrains.kotlin.android")
}

dependencies {
    implementation(libs.androidx.fragment)
    implementation(libs.androidx.core.splashscreen)

    if (rootProject.findProject(":lib") != null) {
        compileOnly(project(":lib"))
    } else if (rootProject.findProject(":godot:lib") != null) {
        compileOnly(project(":godot:lib"))
    } else {
        // Godot gradle build mode. In this scenario this project is the only one around and the Godot
        // library is available through the pre-generated godot-lib.*.aar android archive files.
        add("debugCompileOnly", fileTree(mapOf("dir" to "../libs/debug", "include" to listOf("**/*.jar", "**/*.aar"))))
        add("releaseCompileOnly", fileTree(mapOf("dir" to "../libs/release", "include" to listOf("**/*.jar", "**/*.aar"))))
    }
}

android {
    namespace = "com.godot.game"
    compileSdk = COMPILE_SDK_VERSION
	buildToolsVersion = BUILD_TOOLS_VERSION

    defaultConfig {
        // The default ignore pattern for the 'assets' directory includes hidden files and directories which are used by Godot projects.
        aaptOptions {
            ignoreAssetsPattern = "!.svn:!.git:!.gitignore:!.ds_store:!*.scc:!CVS:!thumbs.db:!picasa.ini:!*~"
        }

        minSdk = MIN_SDK_VERSION

        missingDimensionStrategy("products", "template")
    }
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
        buildConfig = true
    }
}
