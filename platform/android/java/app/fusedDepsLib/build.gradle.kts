import org.gradle.kotlin.dsl.include

plugins {
    alias(libs.plugins.android.fused.library)
}

androidFusedLibrary {
    namespace = "com.godot.game.fuseddeps"
	minSdk {
		version = release(MIN_SDK_VERSION)
	}
}

dependencies {
    include(project(":dataLib"))

    // Godot user plugins remote dependencies
    val remoteDeps = getGodotPluginsRemoteBinaries()
    if (remoteDeps.isNotEmpty()) {
        val platformRegex = Regex("""^\s*(platform|enforcedPlatform)\s*\(\s*['"]*(\S+)['"]*\s*\)$""")
        for (dep in remoteDeps) {
            if (!platformRegex.containsMatchIn(dep)) {
                logger.lifecycle("Including dep $dep")
                include(dep)
            }
        }
    }
}
