// Configure the root project.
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

rootProject.name = "Godot"

// App modules
include(":app")
include(":assetPackInstallTime")
project(":assetPackInstallTime").projectDir = file("app/assetPackInstallTime")
include(":dataLib")
project(":dataLib").projectDir = file("app/dataLib")
include(":fusedDepsLib")
project(":fusedDepsLib").projectDir = file("app/fusedDepsLib")

// Editor modules
include(":editor")
include(":editor:macrobenchmark")

// Godot Android library modules
include(":lib")
include(":nativeSrcsConfigs")
