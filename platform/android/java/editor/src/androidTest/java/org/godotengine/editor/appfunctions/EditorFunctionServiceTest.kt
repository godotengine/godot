/**************************************************************************/
/*  EditorFunctionServiceTest.kt                                          */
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

package org.godotengine.editor.appfunctions

import android.content.ComponentName
import android.content.Context
import android.content.ContextWrapper
import android.content.Intent
import androidx.appfunctions.AppFunctionDisabledException
import androidx.appfunctions.AppFunctionElementAlreadyExistsException
import androidx.appfunctions.AppFunctionElementNotFoundException
import androidx.appfunctions.AppFunctionInvalidArgumentException
import androidx.appfunctions.AppFunctionManager
import androidx.appfunctions.AppFunctionName
import androidx.appfunctions.AppFunctionSearchSpec
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.filters.SdkSuppress
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import org.godotengine.editor.BaseGodotEditor
import org.godotengine.editor.BuildConfig
import org.godotengine.editor.GodotEditor
import org.godotengine.godot.GodotActivity.Companion.EXTRA_COMMAND_LINE_PARAMS
import org.godotengine.godot.GodotLib
import org.junit.After
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.time.Instant
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import kotlin.test.fail

/**
 * Instrumented integration tests for the Godot Android Editor AppFunctions API.
 */
@RunWith(AndroidJUnit4::class)
@SdkSuppress(minSdkVersion = 36)
class EditorFunctionServiceTest {

	companion object {
		private const val GODOT_EDITOR_CLASS_NAME = "org.godotengine.editor.GodotEditor"

		private val ALWAYS_ENABLED_FUNCTION_IDS = setOf(
			EditorFunctionService.FUNCTION_ID_LIST_PROJECTS,
			EditorFunctionService.FUNCTION_ID_OPEN_PROJECT,
			EditorFunctionService.FUNCTION_ID_CREATE_PROJECT,
			EditorFunctionService.FUNCTION_ID_RUN_PROJECT,
			EditorFunctionService.FUNCTION_ID_OPEN_PROJECT_MANAGER,
			EditorFunctionService.FUNCTION_ID_REMOVE_PROJECT,
			EditorFunctionService.FUNCTION_ID_SCAN_FOR_PROJECTS,
			EditorFunctionService.FUNCTION_ID_UPDATE_PROJECT_DETAILS,
			EditorFunctionService.FUNCTION_ID_GET_EDITOR_STATUS,
		)

		private val LIVE_ONLY_FUNCTION_IDS = setOf(
			EditorFunctionService.FUNCTION_ID_PLAY_CURRENT_PROJECT,
			EditorFunctionService.FUNCTION_ID_SET_GAME_PAUSED,
			EditorFunctionService.FUNCTION_ID_SET_GAME_TIME_SCALE,
			EditorFunctionService.FUNCTION_ID_SET_GAME_AUDIO_MUTED,
		)

		private val ALL_FUNCTION_IDS = ALWAYS_ENABLED_FUNCTION_IDS + LIVE_ONLY_FUNCTION_IDS
	}

	private lateinit var targetContext: Context
	private lateinit var service: EditorFunctionService
	private lateinit var testProjectsRoot: File

	@Before
	fun setUp() {
		targetContext = InstrumentationRegistry.getInstrumentation().targetContext
		service = EditorFunctionService().also { svc ->
			val attachBaseContext = ContextWrapper::class.java.getDeclaredMethod(
				"attachBaseContext",
				Context::class.java,
			)
			attachBaseContext.isAccessible = true
			attachBaseContext.invoke(svc, targetContext)
		}
		File(targetContext.filesDir, "godot/projects.cfg").delete()
		testProjectsRoot = File(targetContext.filesDir, "appfunctions_test_projects").apply {
			deleteRecursively()
			mkdirs()
		}
	}

	@After
	fun tearDown() {
		testProjectsRoot.deleteRecursively()
		File(targetContext.filesDir, "godot/projects.cfg").delete()
	}

	/**
	 * Verifies that all editor AppFunctions are indexed by the platform with non-empty metadata
	 * descriptions and expected default enabled states.
	 */
	@Test
	fun testAllAppFunctionsRegisteredWithMetadata(): Unit = runBlocking {
		val manager = AppFunctionManager.getInstance(targetContext)
		assertNotNull(manager, "AppFunctionManager should be available on API 36+")

		val packageName = targetContext.packageName
		val searchSpec = AppFunctionSearchSpec(packageNames = setOf(packageName))

		val metadataList = pollUntil(timeoutMs = 10_000L) {
			val found = manager.searchAppFunctions(searchSpec)
			found.takeIf { it.size >= ALL_FUNCTION_IDS.size }
		}
		assertNotNull(metadataList, "Expected all ${ALL_FUNCTION_IDS.size} AppFunctions to be indexed")

		val metadataById = metadataList.associateBy { it.id }
		assertEquals(ALL_FUNCTION_IDS, metadataById.keys)

		for ((functionId, metadata) in metadataById) {
			assertTrue(
				metadata.description.isNotBlank(),
				"AppFunction '$functionId' should expose a non-blank description",
			)
		}

		val functionNames = ALL_FUNCTION_IDS.map { AppFunctionName(packageName, it) }
		val statesById = manager.getAppFunctionStates(functionNames)
			.associate { it.functionName.functionIdentifier to it.isEnabled }

		for (id in ALWAYS_ENABLED_FUNCTION_IDS) {
			assertEquals(true, statesById[id], "Expected '$id' to be enabled by default")
		}
		for (id in LIVE_ONLY_FUNCTION_IDS) {
			assertEquals(false, statesById[id], "Expected live function '$id' to be disabled by default")
		}
	}

	/**
	 * Verifies project creation, duplicate/validation errors, listing, filtering, and sorting.
	 */
	@Test
	fun testCreateAndListProjectsWithFilters(): Unit = runBlocking {
		assertTrue(service.listProjects().isEmpty())

		val alphaResult = service.createProject(
			projectName = "Alpha Quest",
			parentDirectory = testProjectsRoot.absolutePath,
			renderer = "gl_compatibility",
		)
		assertNotNull(alphaResult.openIntent)
		assertEquals("Alpha Quest", alphaResult.project.projectName)
		assertEquals("gl_compatibility", alphaResult.project.renderer)
		assertEquals(GodotLib.getProjectConfigVersion(), alphaResult.project.configVersion)
		assertFalse(alphaResult.project.isMissing)
		assertFalse(alphaResult.project.favorite)
		assertTrue(alphaResult.project.lastEdited.isAfter(Instant.EPOCH))
		assertTrue(File(alphaResult.project.path, "project.godot").isFile)
		assertTrue(File(alphaResult.project.path, ".nomedia").isFile)

		// Creating a duplicate project at the same location fails with ElementAlreadyExists.
		assertSuspendFailsWith<AppFunctionElementAlreadyExistsException> {
			service.createProject(
				projectName = "Alpha Quest",
				parentDirectory = testProjectsRoot.absolutePath,
			)
		}

		// Blank project name or unsupported renderer fails with InvalidArgument.
		assertSuspendFailsWith<AppFunctionInvalidArgumentException> {
			service.createProject(
				projectName = "   ",
				parentDirectory = testProjectsRoot.absolutePath,
			)
		}
		assertSuspendFailsWith<AppFunctionInvalidArgumentException> {
			service.createProject(
				projectName = "Bad Renderer",
				parentDirectory = testProjectsRoot.absolutePath,
				renderer = "unknown_renderer",
			)
		}

		val betaResult = service.createProject(
			projectName = "Beta Runner",
			parentDirectory = testProjectsRoot.absolutePath,
			renderer = "mobile",
		)
		assertEquals("mobile", betaResult.project.renderer)

		// Mark Alpha Quest as favorite and tag it so we can test filtering and sort order.
		service.updateProjectDetails(
			projectPath = alphaResult.project.path,
			favorite = BaseEditorFunctionService.SetBooleanField(true),
			tags = BaseEditorFunctionService.SetStringListField(listOf("rpg", "2d")),
		)

		val allProjects = service.listProjects()
		assertEquals(2, allProjects.size)
		assertEquals("Alpha Quest", allProjects[0].projectName, "Favorite project should sort first")
		assertEquals("Beta Runner", allProjects[1].projectName)

		val favoritesOnly = service.listProjects(favoritesOnly = true)
		assertEquals(1, favoritesOnly.size)
		assertEquals(alphaResult.project.path, favoritesOnly[0].path)

		val byTag = service.listProjects(tag = "RPG")
		assertEquals(1, byTag.size)
		assertEquals(alphaResult.project.path, byTag[0].path)

		val byQuery = service.listProjects(query = "runner")
		assertEquals(1, byQuery.size)
		assertEquals(betaResult.project.path, byQuery[0].path)
	}

	/**
	 * Verifies partial metadata updates, field clearing, and error validation in updateProjectDetails.
	 */
	@Test
	fun testUpdateProjectDetailsPartialAndValidation(): Unit = runBlocking {
		val created = service.createProject(
			projectName = "Original Name",
			parentDirectory = testProjectsRoot.absolutePath,
			renderer = "mobile",
		)
		val path = created.project.path

		val updated = service.updateProjectDetails(
			projectPath = path,
			projectName = BaseEditorFunctionService.SetStringField("Updated Name"),
			description = BaseEditorFunctionService.SetStringField("A test description"),
			favorite = BaseEditorFunctionService.SetBooleanField(true),
			tags = BaseEditorFunctionService.SetStringListField(listOf("action", "3d", "action")),
		)
		assertEquals("Updated Name", updated.projectName)
		assertEquals("A test description", updated.description)
		assertTrue(updated.favorite)
		assertEquals(listOf("action", "3d"), updated.tags)

		// Clear description while omitting all other fields; other fields must remain untouched.
		val clearedDesc = service.updateProjectDetails(
			projectPath = path,
			description = BaseEditorFunctionService.SetStringField(null),
		)
		assertEquals("Updated Name", clearedDesc.projectName)
		assertEquals("", clearedDesc.description)
		assertTrue(clearedDesc.favorite)
		assertEquals(listOf("action", "3d"), clearedDesc.tags)

		// Blank project name is rejected.
		assertSuspendFailsWith<AppFunctionInvalidArgumentException> {
			service.updateProjectDetails(
				projectPath = path,
				projectName = BaseEditorFunctionService.SetStringField("  "),
			)
		}

		// Non-indexed path fails with ElementNotFound.
		assertSuspendFailsWith<AppFunctionElementNotFoundException> {
			service.updateProjectDetails(
				projectPath = File(testProjectsRoot, "NotIndexed").absolutePath,
				favorite = BaseEditorFunctionService.SetBooleanField(true),
			)
		}
	}

	/**
	 * Verifies recursive scanning (skipping hidden folders) and non-destructive removal including stale entries.
	 */
	@Test
	fun testScanForProjectsAndRemoveStaleProject(): Unit = runBlocking {
		val nestedProjectDir = File(testProjectsRoot, "nested/GammaGame").apply { mkdirs() }
		File(nestedProjectDir, "project.godot").writeText(
			"""
			config_version=5

			[application]
			config/name="Gamma Game"
			config/tags=PackedStringArray("puzzle")

			[rendering]
			renderer/rendering_method="gl_compatibility"
			""".trimIndent()
		)

		val hiddenProjectDir = File(testProjectsRoot, ".hidden/IgnoredGame").apply { mkdirs() }
		File(hiddenProjectDir, "project.godot").writeText(
			"""
			config_version=5

			[application]
			config/name="Ignored Game"
			""".trimIndent()
		)

		val scanned = service.scanForProjects(testProjectsRoot.absolutePath)
		assertEquals(1, scanned.size)
		assertEquals("Gamma Game", scanned[0].projectName)
		assertEquals(listOf("puzzle"), scanned[0].tags)
		assertEquals("gl_compatibility", scanned[0].renderer)

		// Scanning non-existent directory or a regular file throws appropriate exceptions.
		assertSuspendFailsWith<AppFunctionElementNotFoundException> {
			service.scanForProjects(File(testProjectsRoot, "MissingDir").absolutePath)
		}
		assertSuspendFailsWith<AppFunctionInvalidArgumentException> {
			service.scanForProjects(File(nestedProjectDir, "project.godot").absolutePath)
		}

		// Delete project directory on disk to simulate a stale entry, verify isMissing, and remove from index.
		assertTrue(nestedProjectDir.deleteRecursively())
		val afterDelete = service.listProjects()
		assertEquals(1, afterDelete.size)
		assertTrue(afterDelete[0].isMissing)

		assertTrue(service.removeProject(scanned[0].path))
		assertTrue(service.listProjects().isEmpty())

		// Removing an already removed project throws ElementNotFound.
		assertSuspendFailsWith<AppFunctionElementNotFoundException> {
			service.removeProject(scanned[0].path)
		}
	}

	/**
	 * Verifies PendingIntent generation and validation for openProject, runProject, and openProjectManager.
	 */
	@Test
	fun testOpenProjectRunProjectAndOpenProjectManager(): Unit = runBlocking {
		val created = service.createProject(
			projectName = "Launchable Project",
			parentDirectory = testProjectsRoot.absolutePath,
		)
		val path = created.project.path

		assertNotNull(service.openProject(path))
		assertNotNull(service.openProjectManager())

		assertSuspendFailsWith<AppFunctionElementNotFoundException> {
			service.openProject(File(testProjectsRoot, "DoesNotExist").absolutePath)
		}

		// Without run/main_scene configured, runProject without scenePath must fail.
		assertSuspendFailsWith<AppFunctionInvalidArgumentException> {
			service.runProject(path)
		}

		// Explicit scenePath succeeds even without a configured main_scene.
		assertNotNull(service.runProject(path, scenePath = "res://main.tscn"))

		// Configure run/main_scene and verify runProject without scenePath now succeeds.
		val projectFile = File(path, "project.godot")
		projectFile.writeText(
			projectFile.readText().replace(
				"[application]",
				"[application]\nrun/main_scene=\"res://main.tscn\"",
			)
		)
		assertNotNull(service.runProject(path))
		return@runBlocking
	}

	/**
	 * Verifies getEditorStatus and error behavior of live functions when no editor is running.
	 */
	@Test
	fun testEditorStatusAndLiveFunctionsWhenStopped(): Unit = runBlocking {
		val status = service.getEditorStatus()
		assertFalse(status.isRunning)
		assertEquals("STOPPED", status.mode)
		assertEquals("", status.currentProjectPath)
		assertFalse(status.isGameRunning)
		assertFalse(status.isGamePaused)
		assertFalse(status.isGameAudioMuted)

		assertSuspendFailsWith<AppFunctionDisabledException> {
			service.playCurrentProject()
		}
		assertSuspendFailsWith<AppFunctionDisabledException> {
			service.setGamePaused(true)
		}
		assertSuspendFailsWith<AppFunctionDisabledException> {
			service.setGameAudioMuted(true)
		}
		assertSuspendFailsWith<AppFunctionDisabledException> {
			service.setGameTimeScale(0.5)
		}
		assertSuspendFailsWith<AppFunctionInvalidArgumentException> {
			service.setGameTimeScale(0.0)
		}
		assertSuspendFailsWith<AppFunctionInvalidArgumentException> {
			service.setGameTimeScale(-1.0)
		}
	}

	/**
	 * End-to-end test launching GodotEditor on a real test project, verifying dynamic enabling of
	 * live editor/playtest AppFunctions, exercising playback controls, and verifying platform Binder
	 * invocation via `cmd app_function execute-app-function`.
	 */
	@Test
	fun testLiveEditorAndPlaytestAppFunctionsEndToEnd(): Unit = runBlocking {
		val created = service.createProject(
			projectName = "Live Test Game",
			parentDirectory = testProjectsRoot.absolutePath,
			renderer = "gl_compatibility",
		)
		val projectPath = created.project.path
		File(projectPath, "main.tscn").writeText("[gd_scene format=3]\n\n[node name=\"Main\" type=\"Node2D\"]\n")
		val projectFile = File(projectPath, "project.godot")
		projectFile.writeText(
			projectFile.readText().replace(
				"[application]",
				"[application]\nrun/main_scene=\"res://main.tscn\"",
			)
		)

		val manager = assertNotNull(AppFunctionManager.getInstance(targetContext))
		val packageName = targetContext.packageName
		val playCurrentName = AppFunctionName(packageName, EditorFunctionService.FUNCTION_ID_PLAY_CURRENT_PROJECT)
		val pauseGameName = AppFunctionName(packageName, EditorFunctionService.FUNCTION_ID_SET_GAME_PAUSED)

		val editorIntent = Intent().apply {
			component = ComponentName(BuildConfig.APPLICATION_ID, GODOT_EDITOR_CLASS_NAME)
			putExtra(
				EXTRA_COMMAND_LINE_PARAMS,
				arrayOf(BaseGodotEditor.EDITOR_ARG, BaseGodotEditor.PATH_ARG, projectPath),
			)
		}

		ActivityScenario.launch<GodotEditor>(editorIntent).use {
			// Wait for the editor main loop to initialize and report EDITOR mode.
			val editorStatus = pollUntil(timeoutMs = 20_000L) {
				val status = service.getEditorStatus()
				status.takeIf { it.isRunning && it.mode == "EDITOR" && it.currentProjectPath == projectPath }
			}
			assertNotNull(editorStatus, "Expected GodotEditor to reach EDITOR mode for $projectPath")
			assertFalse(editorStatus.isGameRunning)

			// Verify platform state dynamically enabled playCurrentProject while keeping game controls disabled.
			val editorEnabledState = pollUntil(timeoutMs = 10_000L) {
				val states = manager.getAppFunctionStates(listOf(playCurrentName, pauseGameName))
					.associate { it.functionName.functionIdentifier to it.isEnabled }
				states.takeIf { it[EditorFunctionService.FUNCTION_ID_PLAY_CURRENT_PROJECT] == true }
			}
			assertNotNull(editorEnabledState, "Expected playCurrentProject to be dynamically enabled in EDITOR mode")
			assertEquals(false, editorEnabledState[EditorFunctionService.FUNCTION_ID_SET_GAME_PAUSED])

			// Verify OS-level Binder dispatch through EditorFunctionService via shell command.
			val shellOutput = executeShellCommand(
				"cmd app_function execute-app-function " +
					"--package $packageName " +
					"--function ${EditorFunctionService.FUNCTION_ID_GET_EDITOR_STATUS} " +
					"--parameters {} --brief-yaml"
			)
			assertTrue(shellOutput.contains("mode: EDITOR"), "Unexpected shell output: $shellOutput")
			assertTrue(shellOutput.contains(projectPath), "Expected currentProjectPath in output: $shellOutput")

			// Start playtesting the current project and verify game controls become enabled and functional.
			assertTrue(service.playCurrentProject())

			val gameRunningStatus = pollUntil(timeoutMs = 20_000L) {
				val status = service.getEditorStatus()
				status.takeIf { it.isGameRunning }
			}
			assertNotNull(gameRunningStatus, "Expected playtest game session to connect to editor")

			val gameControlsEnabled = pollUntil(timeoutMs = 10_000L) {
				val states = manager.getAppFunctionStates(listOf(pauseGameName))
					.associate { it.functionName.functionIdentifier to it.isEnabled }
				states.takeIf { it[EditorFunctionService.FUNCTION_ID_SET_GAME_PAUSED] == true }
			}
			assertNotNull(gameControlsEnabled, "Expected game controls to be dynamically enabled while playing")

			assertTrue(service.setGamePaused(true))
			assertTrue(service.setGameAudioMuted(true))
			assertTrue(service.setGameTimeScale(0.5))

			val pausedStatus = service.getEditorStatus()
			assertTrue(pausedStatus.isGamePaused)
			assertTrue(pausedStatus.isGameAudioMuted)

			assertTrue(service.setGameTimeScale(1.0))
			assertTrue(service.setGameAudioMuted(false))
			assertTrue(service.setGamePaused(false))

			val resumedStatus = service.getEditorStatus()
			assertFalse(resumedStatus.isGamePaused)
			assertFalse(resumedStatus.isGameAudioMuted)
		}
	}

	private suspend inline fun <reified T : Throwable> assertSuspendFailsWith(
		crossinline block: suspend () -> Unit,
	) {
		try {
			block()
		} catch (e: Throwable) {
			if (e is T) {
				return
			}
			fail("Expected ${T::class.java.simpleName}, but caught ${e::class.java.simpleName}: ${e.message}")
		}
		fail("Expected ${T::class.java.simpleName}, but block completed without throwing.")
	}

	private suspend fun <T> pollUntil(
		timeoutMs: Long,
		intervalMs: Long = 250L,
		predicate: suspend () -> T?,
	): T? {
		val deadline = System.currentTimeMillis() + timeoutMs
		while (System.currentTimeMillis() < deadline) {
			val result = predicate()
			if (result != null) {
				return result
			}
			delay(intervalMs)
		}
		return predicate()
	}

	private fun executeShellCommand(command: String): String {
		val pfd = InstrumentationRegistry.getInstrumentation().uiAutomation.executeShellCommand(command)
		return android.os.ParcelFileDescriptor.AutoCloseInputStream(pfd).bufferedReader().use { it.readText() }
	}
}
