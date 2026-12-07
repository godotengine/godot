plugins {
    `kotlin-dsl`
}

repositories {
	google()
	mavenCentral()
	gradlePluginPortal()
	maven { url = uri("https://plugins.gradle.org/m2/") }
	maven { url = uri("https://central.sonatype.com/repository/maven-snapshots/") }
}
