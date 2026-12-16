// This is the root directory of the Godot Android gradle build.
pluginManagement {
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
	}
}

include(":assetPackInstallTime")
include(":dataLib")
include(":fusedDepsLib")
