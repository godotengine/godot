/**************************************************************************/
/*  BaseEditorFunctionService.kt                                          */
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

import android.app.PendingIntent
import android.content.Context
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.util.Log
import androidx.annotation.RequiresApi
import androidx.appfunctions.AppFunctionAppUnknownException
import androidx.appfunctions.AppFunctionDeclaration
import androidx.appfunctions.AppFunctionDisabledException
import androidx.appfunctions.AppFunctionElementAlreadyExistsException
import androidx.appfunctions.AppFunctionElementNotFoundException
import androidx.appfunctions.AppFunctionInvalidArgumentException
import androidx.appfunctions.AppFunctionManager
import androidx.appfunctions.AppFunctionPermissionRequiredException
import androidx.appfunctions.AppFunctionSerializable
import androidx.appfunctions.AppFunctionService
import androidx.appfunctions.AppFunctionServiceEntryPoint
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.godotengine.editor.BaseGodotEditor
import org.godotengine.godot.Godot
import org.godotengine.godot.GodotIO
import org.godotengine.godot.GodotLib
import org.ini4j.Wini
import java.io.File
import java.time.Instant

/**
 * Entry point exposing Godot Android Editor capabilities through the Android AppFunctions API.
 */
@RequiresApi(36)
@AppFunctionServiceEntryPoint(
	serviceName = "EditorFunctionService",
	appFunctionXmlFileName = "editor_function_service",
)
abstract class BaseEditorFunctionService : AppFunctionService() {

	companion object {
		private val TAG = BaseEditorFunctionService::class.java.simpleName

		private const val PROJECT_METADATA_FILE_NAME = "project.godot"
		private const val NOMEDIA_FILE_NAME = ".nomedia"

		private const val MAX_SCAN_DEPTH = 8
		private const val DEFAULT_PROJECTS_FOLDER_NAME = "Godot"

		private const val MODE_EDITOR = "EDITOR"
		private const val MODE_PROJECT_MANAGER = "PROJECT_MANAGER"
		private const val MODE_STOPPED = "STOPPED"

		// On Android, the default renderer is 'mobile'.
		private const val DEFAULT_RENDERER = "mobile"
		private val SUPPORTED_RENDERERS = mapOf(
			"mobile" to "Mobile",
			"gl_compatibility" to "GL Compatibility",
			"forward_plus" to "Forward Plus",
		)

		private val SERVICE_ID_PREFIX = "${BaseEditorFunctionService::class.java.name}#"

		/**
		 * Set of functions that are enabled when the editor is running.
		 */
		private val LIVE_EDITOR_FUNCTION_IDS = listOf(
			"${SERVICE_ID_PREFIX}playCurrentProject",
		)

		/**
		 * Set of functions that are enabled when a game is running in the editor.
		 */
		private val LIVE_GAME_FUNCTION_IDS = listOf(
			"${SERVICE_ID_PREFIX}setGamePaused",
			"${SERVICE_ID_PREFIX}setGameTimeScale",
			"${SERVICE_ID_PREFIX}setGameAudioMuted",
		)

		private val projectsConfigMutex = Mutex()
		private val stateUpdateScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

		private val PACKED_STRING_ITEM_REGEX = Regex(""""((?:[^"\\]|\\.)*)"""")
		private val UNSAFE_DIR_CHARS_REGEX = Regex("""[^a-zA-Z0-9._ -]""")

		private fun isEditorRunning(context: Context): Boolean {
			val godot = Godot.getInstance(context)
			return godot.isInitialized() && godot.getActivity() != null
		}

		private fun getRunningEditorActivity(context: Context): BaseGodotEditor? {
			if (!isEditorRunning(context)) {
				return null
			}
			return Godot.getInstance(context).getActivity() as? BaseGodotEditor
		}

		private fun getEditorProjectConfigFile(context: Context): File {
			return File(GodotIO.getDataDir(context), "godot/projects.cfg")
		}

		private fun createGodotWini(file: File): Wini {
			val ini = Wini()
			ini.config.apply {
				isGlobalSection = true
				globalSectionName = ""
				isTree = false
				isEscape = false
				isEscapeNewline = false
				isStrictOperator = true
			}
			if (file.exists()) {
				ini.load(file)
			}
			return ini
		}

		private fun normalizePath(rawPath: String): String {
			val trimmed = rawPath.trim()
			if (trimmed.isEmpty()) {
				throw AppFunctionInvalidArgumentException("Project path must not be empty.")
			}
			val file = File(trimmed)
			return try {
				file.canonicalPath
			} catch (_: Exception) {
				file.absolutePath
			}
		}

		private fun unquoteGodotString(raw: String?): String {
			if (raw == null) {
				return ""
			}
			val unquoted = raw.trim().removeSurrounding("\"")
			return unquoted
				.replace("\\\"", "\"")
				.replace("\\\\", "\\")
		}

		private fun quoteGodotString(value: String): String {
			val escaped = value
				.replace("\\", "\\\\")
				.replace("\"", "\\\"")
				.replace("\n", "\\n")
				.replace("\r", "")
			return "\"$escaped\""
		}

		private fun parsePackedStringArray(raw: String?): List<String> {
			if (raw.isNullOrBlank()) {
				return emptyList()
			}
			val trimmed = raw.trim()
			if (!trimmed.startsWith("PackedStringArray(") || !trimmed.endsWith(")")) {
				return emptyList()
			}
			val inner = trimmed.substring("PackedStringArray(".length, trimmed.length - 1)
			return PACKED_STRING_ITEM_REGEX.findAll(inner)
				.map { match ->
					match.groupValues[1]
						.replace("\\\"", "\"")
						.replace("\\\\", "\\")
				}
				.filter { it.isNotEmpty() }
				.toList()
		}

		private fun formatPackedStringArray(items: List<String>): String {
			val cleaned = items.map { it.trim() }.filter { it.isNotEmpty() }.distinct()
			val quoted = cleaned.joinToString(", ") { quoteGodotString(it) }
			return "PackedStringArray($quoted)"
		}

		private fun sanitizeDirectoryName(projectName: String): String {
			val sanitized = projectName.trim()
				.replace(UNSAFE_DIR_CHARS_REGEX, "_")
				.replace(Regex("\\s+"), "_")
				.trim('_', '.')
			return sanitized.ifEmpty { "godot_project" }
		}

		private fun hasExternalStorageAccess(context: Context, targetDir: File): Boolean {
			val appDataDir = context.filesDir.canonicalPath
			val appExternalDir = context.getExternalFilesDir(null)?.canonicalPath
			val targetPath = try {
				targetDir.canonicalPath
			} catch (_: Exception) {
				targetDir.absolutePath
			}

			if (targetPath == appDataDir || targetPath.startsWith("$appDataDir${File.separator}")) {
				return true
			}
			if (appExternalDir != null &&
				(targetPath == appExternalDir || targetPath.startsWith("$appExternalDir${File.separator}"))
			) {
				return true
			}

			return Environment.isExternalStorageManager()
		}

		/**
		 * Updates the runtime enabled state of live editor and playtesting AppFunctions.
		 */
		internal fun updateLiveEditorFunctionsState(
			context: Context,
			isEditingProject: Boolean,
			isGameRunning: Boolean,
		) {
			val appContext = context.applicationContext
			stateUpdateScope.launch {
				val manager = AppFunctionManager.getInstance(appContext) ?: return@launch
				val editorState = if (isEditingProject) {
					AppFunctionManager.APP_FUNCTION_STATE_ENABLED
				} else {
					AppFunctionManager.APP_FUNCTION_STATE_DISABLED
				}
				val gameState = if (isEditingProject && isGameRunning) {
					AppFunctionManager.APP_FUNCTION_STATE_ENABLED
				} else {
					AppFunctionManager.APP_FUNCTION_STATE_DISABLED
				}

				for (functionId in LIVE_EDITOR_FUNCTION_IDS) {
					try {
						manager.setAppFunctionEnabled(functionId, editorState)
					} catch (e: Exception) {
						Log.w(TAG, "Unable to update enabled state for $functionId", e)
					}
				}
				for (functionId in LIVE_GAME_FUNCTION_IDS) {
					try {
						manager.setAppFunctionEnabled(functionId, gameState)
					} catch (e: Exception) {
						Log.w(TAG, "Unable to update enabled state for $functionId", e)
					}
				}
			}
		}
	}

	/**
	 * Metadata describing a Godot project in the Project Manager.
	 */
	@AppFunctionSerializable(isDescribedByKDoc = true)
	data class ProjectMetadata(
		/** Absolute filesystem path to the project directory. */
		val path: String,
		/** Display name of the project from project.godot. */
		val projectName: String,
		/** Project description from project.godot, or an empty string if unset. */
		val description: String,
		/** Whether the project is marked as a favorite in the Project Manager. */
		val favorite: Boolean,
		/** Tags assigned to the project in project.godot. */
		val tags: List<String>,
		/** Main scene resource path (for example res://main.tscn), or an empty string if unset. */
		val mainScene: String,
		/** Configured rendering method (for example mobile, gl_compatibility, or forward_plus), or an empty string if unset. */
		val renderer: String,
		/** Timestamp when project.godot was last modified, or the Unix epoch if the project file is missing. */
		val lastEdited: Instant,
		/** Godot project configuration format version from project.godot, or 0 if unavailable. */
		val configVersion: Int,
		/** Whether project.godot is missing from the project directory on disk. */
		val isMissing: Boolean,
	)

	/**
	 * Result of creating a new Godot project.
	 */
	@AppFunctionSerializable(isDescribedByKDoc = true)
	data class CreateProjectResult(
		/** Metadata for the newly created project. */
		val project: ProjectMetadata,
		/** Intent that launches the newly created project in the Godot Editor. */
		val openIntent: PendingIntent,
	)

	/**
	 * Runtime status of the Godot Android Editor and any active playtest session.
	 */
	@AppFunctionSerializable(isDescribedByKDoc = true)
	data class EditorStatus(
		/** Whether the Godot Editor activity is currently running. */
		val isRunning: Boolean,
		/** Active editor mode: EDITOR, PROJECT_MANAGER, or STOPPED. */
		val mode: String,
		/** Absolute path of the currently open project when mode is EDITOR, or an empty string otherwise. */
		val currentProjectPath: String,
		/** Whether a playtest game session is currently running from the editor. */
		val isGameRunning: Boolean,
		/** Whether the active playtest game session is paused. */
		val isGamePaused: Boolean,
		/** Whether debug audio is muted for the active playtest game session. */
		val isGameAudioMuted: Boolean,
	)

	/**
	 * Wrapper specifying a new string value for a partial update.
	 */
	@AppFunctionSerializable(isDescribedByKDoc = true)
	data class SetStringField(
		/** The new string value, or null to clear the field. */
		val value: String?,
	)

	/**
	 * Wrapper specifying a new boolean value for a partial update.
	 */
	@AppFunctionSerializable(isDescribedByKDoc = true)
	data class SetBooleanField(
		/** The new boolean value. */
		val value: Boolean,
	)

	/**
	 * Wrapper specifying a new list of string values for a partial update.
	 */
	@AppFunctionSerializable(isDescribedByKDoc = true)
	data class SetStringListField(
		/** The new list of string values, replacing any existing values. */
		val value: List<String>,
	)

	/**
	 * Lists Godot projects indexed in the Project Manager, optionally filtered by query, favorite status, or tag.
	 *
	 * Results are sorted with favorite projects first, followed by most recently edited.
	 *
	 * @param query Optional case-insensitive text matched against project name, description, or path. If null or blank, all projects match.
	 * @param favoritesOnly If true, returns only projects marked as favorites. Defaults to false.
	 * @param tag Optional case-insensitive tag name filter. If null or blank, projects with any tags match.
	 * @return List of matching project metadata entries.
	 */
	@AppFunctionDeclaration(isDescribedByKDoc = true)
	suspend fun listProjects(
		query: String? = null,
		favoritesOnly: Boolean = false,
		tag: String? = null,
	): List<ProjectMetadata> = withContext(Dispatchers.IO) {
		val projectPaths = readIndexedProjects()
		if (projectPaths.isEmpty()) {
			return@withContext emptyList()
		}

		val normalizedQuery = query?.trim()?.takeIf { it.isNotEmpty() }
		val normalizedTag = tag?.trim()?.takeIf { it.isNotEmpty() }

		val results = mutableListOf<ProjectMetadata>()
		for ((path, favorite) in projectPaths) {
			currentCoroutineContext().ensureActive()
			if (favoritesOnly && !favorite) {
				continue
			}

			val metadata = loadProjectMetadata(path, favorite)
			if (normalizedTag != null && metadata.tags.none { it.equals(normalizedTag, ignoreCase = true) }) {
				continue
			}
			if (normalizedQuery != null &&
				!metadata.projectName.contains(normalizedQuery, ignoreCase = true) &&
				!metadata.description.contains(normalizedQuery, ignoreCase = true) &&
				!metadata.path.contains(normalizedQuery, ignoreCase = true)
			) {
				continue
			}
			results.add(metadata)
		}

		results.sortWith(
			compareByDescending<ProjectMetadata> { it.favorite }
				.thenByDescending { it.lastEdited }
				.thenBy { it.projectName.lowercase() }
		)
		return@withContext results
	}

	/**
	 * Opens an existing Godot project in the Godot Editor.
	 *
	 * @param projectPath Absolute filesystem path to the Godot project directory containing project.godot.
	 * @return PendingIntent that opens the project in the Godot Editor.
	 */
	@AppFunctionDeclaration(isDescribedByKDoc = true)
	suspend fun openProject(
		projectPath: String,
	): PendingIntent = withContext(Dispatchers.IO) {
		val canonicalPath = normalizePath(projectPath)
		val projectDir = File(canonicalPath)
		if (!hasExternalStorageAccess(this@BaseEditorFunctionService, projectDir)) {
			throw AppFunctionPermissionRequiredException(
				"Storage access permission is required to access $canonicalPath. Open Godot Engine to grant storage access."
			)
		}

		val projectFile = File(projectDir, PROJECT_METADATA_FILE_NAME)
		if (!projectFile.isFile) {
			throw AppFunctionElementNotFoundException("No Godot project found at $canonicalPath.")
		}

		return@withContext buildOpenProjectPendingIntent(canonicalPath)
	}

	/**
	 * Creates a new Godot project on disk and registers it in the Project Manager.
	 *
	 * @param projectName Display name for the new project. Must not be blank.
	 * @param parentDirectory Optional absolute path to the parent directory where the project folder is created. If null or blank, defaults to the Documents/Godot folder (or app-private storage if external storage permission is not granted).
	 * @param renderer Optional rendering method: mobile, gl_compatibility, or forward_plus. Defaults to mobile when null or blank.
	 * @return Metadata for the created project and a PendingIntent to open it in the Godot Editor.
	 */
	@AppFunctionDeclaration(isDescribedByKDoc = true)
	suspend fun createProject(
		projectName: String,
		parentDirectory: String? = null,
		renderer: String? = null,
	): CreateProjectResult = withContext(Dispatchers.IO) {
		val trimmedName = projectName.trim()
		if (trimmedName.isEmpty()) {
			throw AppFunctionInvalidArgumentException("Project name must not be empty.")
		}

		val resolvedRenderer = renderer?.trim()?.lowercase()?.takeIf { it.isNotEmpty() } ?: DEFAULT_RENDERER
		val rendererFeature = SUPPORTED_RENDERERS[resolvedRenderer]
			?: throw AppFunctionInvalidArgumentException(
				"Unsupported renderer '$renderer'. Supported values: mobile, gl_compatibility, forward_plus."
			)

		val baseDir = if (!parentDirectory.isNullOrBlank()) {
			File(normalizePath(parentDirectory))
		} else {
			val documentsGodotDir = File(
				Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOCUMENTS),
				DEFAULT_PROJECTS_FOLDER_NAME,
			)
			if (hasExternalStorageAccess(this@BaseEditorFunctionService, documentsGodotDir)) {
				documentsGodotDir
			} else {
				File(getExternalFilesDir(null) ?: filesDir, "projects")
			}
		}

		if (!hasExternalStorageAccess(this@BaseEditorFunctionService, baseDir)) {
			throw AppFunctionPermissionRequiredException(
				"Storage access permission is required to create a project in ${baseDir.absolutePath}. Open Godot Engine to grant storage access."
			)
		}

		val projectDir = File(baseDir, sanitizeDirectoryName(trimmedName))
		val projectFile = File(projectDir, PROJECT_METADATA_FILE_NAME)
		if (projectFile.exists()) {
			throw AppFunctionElementAlreadyExistsException(
				"A Godot project already exists at ${projectDir.absolutePath}."
			)
		}

		if (!projectDir.exists() && !projectDir.mkdirs()) {
			throw AppFunctionAppUnknownException(
				"Unable to create project directory at ${projectDir.absolutePath}."
			)
		}

		val features = listOf(GodotLib.getGodotVersionBranch(), rendererFeature)
		val projectConfigContent = buildString {
			appendLine("config_version=${GodotLib.getProjectConfigVersion()}")
			appendLine()
			appendLine("[application]")
			appendLine()
			appendLine("config/name=${quoteGodotString(trimmedName)}")
			appendLine("config/features=${formatPackedStringArray(features)}")
			appendLine()
			appendLine("[rendering]")
			appendLine()
			appendLine("renderer/rendering_method=${quoteGodotString(resolvedRenderer)}")
			if (resolvedRenderer == "gl_compatibility") {
				appendLine("renderer/rendering_method.mobile=${quoteGodotString(resolvedRenderer)}")
			}
		}

		try {
			projectFile.writeText(projectConfigContent)
			File(projectDir, NOMEDIA_FILE_NAME).createNewFile()
		} catch (e: Exception) {
			Log.e(TAG, "Unable to initialize project files in $projectDir", e)
			throw AppFunctionAppUnknownException("Unable to write project.godot in ${projectDir.absolutePath}.")
		}

		val canonicalPath = normalizePath(projectDir.absolutePath)
		registerProjectInIndex(canonicalPath, favorite = false)

		val metadata = loadProjectMetadata(canonicalPath, favorite = false)
		return@withContext CreateProjectResult(
			project = metadata,
			openIntent = buildOpenProjectPendingIntent(canonicalPath),
		)
	}

	/**
	 * Runs an existing Godot project or a specific scene in the play window without opening the editor UI.
	 *
	 * @param projectPath Absolute filesystem path to the Godot project directory containing project.godot.
	 * @param scenePath Optional scene resource path (for example res://levels/level1.tscn) to run instead of the project's configured main scene.
	 * @return PendingIntent that launches the project in the Godot play window.
	 */
	@AppFunctionDeclaration(isDescribedByKDoc = true)
	suspend fun runProject(
		projectPath: String,
		scenePath: String? = null,
	): PendingIntent = withContext(Dispatchers.IO) {
		val canonicalPath = normalizePath(projectPath)
		val projectDir = File(canonicalPath)
		if (!hasExternalStorageAccess(this@BaseEditorFunctionService, projectDir)) {
			throw AppFunctionPermissionRequiredException(
				"Storage access permission is required to run the project at $canonicalPath. Open Godot Engine to grant storage access."
			)
		}

		val projectFile = File(projectDir, PROJECT_METADATA_FILE_NAME)
		if (!projectFile.isFile) {
			throw AppFunctionElementNotFoundException("No Godot project found at $canonicalPath.")
		}

		val normalizedScene = scenePath?.trim()?.takeIf { it.isNotEmpty() }
		if (normalizedScene == null) {
			val metadata = loadProjectMetadata(canonicalPath, favorite = false)
			if (metadata.mainScene.isBlank()) {
				throw AppFunctionInvalidArgumentException(
					"Project at $canonicalPath has no configured main scene. Provide scenePath to run a specific scene."
				)
			}
		}

		val args = mutableListOf(BaseGodotEditor.PATH_ARG, canonicalPath)
		if (normalizedScene != null) {
			args.add(BaseGodotEditor.SCENE_ARG)
			args.add(normalizedScene)
		}

		val gameIntent = BaseGodotEditor.getNewGodotInstanceIntent(
			this@BaseEditorFunctionService,
			args.toTypedArray(),
		)

		val requestCode = ("run:$canonicalPath:${normalizedScene ?: ""}").hashCode()
		return@withContext PendingIntent.getActivity(
			this@BaseEditorFunctionService,
			requestCode,
			gameIntent,
			PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
		)
	}

	/**
	 * Opens the Godot Project Manager window.
	 *
	 * @return PendingIntent that opens the Godot Project Manager.
	 */
	@AppFunctionDeclaration(isDescribedByKDoc = true)
	fun openProjectManager(): PendingIntent {
		val managerIntent = BaseGodotEditor.getNewGodotInstanceIntent(
			this,
			arrayOf(BaseGodotEditor.EDITOR_PROJECT_MANAGER_ARG),
		)

		return PendingIntent.getActivity(
			this,
			"open_project_manager".hashCode(),
			managerIntent,
			PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
		)
	}

	/**
	 * Removes a project entry from the Godot Project Manager index without deleting project files from disk.
	 *
	 * @param projectPath Absolute filesystem path of the indexed project to remove.
	 * @return True if the project was removed from the Project Manager index.
	 */
	@AppFunctionDeclaration(isDescribedByKDoc = true)
	suspend fun removeProject(projectPath: String): Boolean = withContext(Dispatchers.IO) {
		val trimmedPath = projectPath.trim()
		if (trimmedPath.isEmpty()) {
			throw AppFunctionInvalidArgumentException("Project path must not be empty.")
		}
		val canonicalPath = normalizePath(trimmedPath)

		val removedKey = projectsConfigMutex.withLock {
			val editorProjectConfigFile = getEditorProjectConfigFile(this@BaseEditorFunctionService)
			if (!editorProjectConfigFile.exists()) {
				throw AppFunctionElementNotFoundException("Project '$trimmedPath' is not in the Project Manager index.")
			}

			try {
				val editorProjectConfigs = createGodotWini(editorProjectConfigFile)
				val matchingKey = editorProjectConfigs.keys.firstOrNull { key ->
					key == trimmedPath || key == canonicalPath || normalizePathOrOriginal(key) == canonicalPath
				} ?: throw AppFunctionElementNotFoundException(
					"Project '$trimmedPath' is not in the Project Manager index."
				)

				editorProjectConfigs.remove(matchingKey)
				editorProjectConfigs.store(editorProjectConfigFile)
				matchingKey
			} catch (e: AppFunctionElementNotFoundException) {
				throw e
			} catch (e: Exception) {
				Log.e(TAG, "Unable to remove project $trimmedPath from $editorProjectConfigFile", e)
				throw AppFunctionAppUnknownException("Unable to update the Project Manager index.")
			}
		}

		withContext(Dispatchers.Main) {
			val godot = Godot.getInstance(this@BaseEditorFunctionService)
			val editorActivity = getRunningEditorActivity(this@BaseEditorFunctionService)
			if (editorActivity != null) {
				val currentPath = editorActivity.getCurrentProjectPath()
				val matchesOpenProject = godot.isEditorHint() &&
					(currentPath == removedKey || normalizePathOrOriginal(currentPath) == canonicalPath)
				if (matchesOpenProject || godot.isProjectManagerHint()) {
					Log.d(TAG, "Scheduling project manager reload after removing $removedKey")
					// Delay rebirth slightly so the AppFunction IPC response returns before process restart.
					Handler(Looper.getMainLooper()).postDelayed({
						editorActivity.launchProjectManager()
					}, 250L)
				}
			}
		}

		return@withContext true
	}

	/**
	 * Scans a directory recursively for Godot projects and registers newly found projects in the Project Manager.
	 *
	 * Hidden directories starting with '.' are skipped.
	 *
	 * @param directoryPath Absolute filesystem path to the directory to scan.
	 * @return List of metadata for all Godot projects discovered under directoryPath.
	 */
	@AppFunctionDeclaration(isDescribedByKDoc = true)
	suspend fun scanForProjects(
		directoryPath: String,
	): List<ProjectMetadata> = withContext(Dispatchers.IO) {
		val canonicalRoot = normalizePath(directoryPath)
		val rootDir = File(canonicalRoot)
		if (!hasExternalStorageAccess(this@BaseEditorFunctionService, rootDir)) {
			throw AppFunctionPermissionRequiredException(
				"Storage access permission is required to scan $canonicalRoot. Open Godot Engine to grant storage access."
			)
		}
		if (!rootDir.exists()) {
			throw AppFunctionElementNotFoundException("Directory does not exist: $canonicalRoot")
		}
		if (!rootDir.isDirectory) {
			throw AppFunctionInvalidArgumentException("Path is not a directory: $canonicalRoot")
		}

		val discoveredPaths = mutableListOf<String>()
		scanDirectoryRecursive(rootDir, depth = 0, discoveredPaths = discoveredPaths)

		if (discoveredPaths.isEmpty()) {
			return@withContext emptyList()
		}

		val favoritesMap = projectsConfigMutex.withLock {
			val editorProjectConfigFile = getEditorProjectConfigFile(this@BaseEditorFunctionService)
			editorProjectConfigFile.parentFile?.mkdirs()
			val editorProjectConfigs = createGodotWini(editorProjectConfigFile)
			var modified = false

			val existingFavorites = mutableMapOf<String, Boolean>()
			for (discoveredPath in discoveredPaths) {
				val existingKey = editorProjectConfigs.keys.firstOrNull { key ->
					key == discoveredPath || normalizePathOrOriginal(key) == discoveredPath
				}
				if (existingKey != null) {
					existingFavorites[discoveredPath] = editorProjectConfigs[existingKey]?.get("favorite").toBoolean()
				} else {
					editorProjectConfigs.put(discoveredPath, "favorite", "false")
					existingFavorites[discoveredPath] = false
					modified = true
				}
			}

			if (modified) {
				try {
					editorProjectConfigs.store(editorProjectConfigFile)
				} catch (e: Exception) {
					Log.e(TAG, "Unable to save scanned projects to $editorProjectConfigFile", e)
					throw AppFunctionAppUnknownException("Unable to save discovered projects to the Project Manager index.")
				}
			}
			existingFavorites
		}

		return@withContext discoveredPaths.map { path ->
			loadProjectMetadata(path, favoritesMap[path] ?: false)
		}
	}

	/**
	 * Updates metadata for an indexed Godot project.
	 *
	 * Any omitted parameter is left unchanged.
	 *
	 * @param projectPath Absolute filesystem path of the indexed project to update.
	 * @param projectName Optional wrapper holding the new display name. Cannot be null or blank when provided.
	 * @param description Optional wrapper holding the new project description, or null inside the wrapper to clear it.
	 * @param favorite Optional wrapper holding whether the project is marked as a favorite.
	 * @param tags Optional wrapper holding the replacement list of project tags.
	 * @return Updated project metadata.
	 */
	@AppFunctionDeclaration(isDescribedByKDoc = true)
	suspend fun updateProjectDetails(
		projectPath: String,
		projectName: SetStringField? = null,
		description: SetStringField? = null,
		favorite: SetBooleanField? = null,
		tags: SetStringListField? = null,
	): ProjectMetadata = withContext(Dispatchers.IO) {
		val canonicalPath = normalizePath(projectPath)

		if (projectName != null && projectName.value.isNullOrBlank()) {
			throw AppFunctionInvalidArgumentException("Project name cannot be empty.")
		}

		val updatesProjectFile = projectName != null || description != null || tags != null
		val projectDir = File(canonicalPath)
		val projectFile = File(projectDir, PROJECT_METADATA_FILE_NAME)

		if (updatesProjectFile) {
			if (!hasExternalStorageAccess(this@BaseEditorFunctionService, projectDir)) {
				throw AppFunctionPermissionRequiredException(
					"Storage access permission is required to modify $canonicalPath. Open Godot Engine to grant storage access."
				)
			}
			if (!projectFile.isFile) {
				throw AppFunctionElementNotFoundException("No project.godot file found at $canonicalPath.")
			}
		}

		val updatedFavorite = projectsConfigMutex.withLock {
			val editorProjectConfigFile = getEditorProjectConfigFile(this@BaseEditorFunctionService)
			if (!editorProjectConfigFile.exists()) {
				throw AppFunctionElementNotFoundException("Project '$canonicalPath' is not in the Project Manager index.")
			}

			val editorProjectConfigs = try {
				createGodotWini(editorProjectConfigFile)
			} catch (e: Exception) {
				Log.e(TAG, "Unable to load $editorProjectConfigFile", e)
				throw AppFunctionAppUnknownException("Unable to read the Project Manager index.")
			}

			val matchingKey = editorProjectConfigs.keys.firstOrNull { key ->
				key == projectPath.trim() || key == canonicalPath || normalizePathOrOriginal(key) == canonicalPath
			} ?: throw AppFunctionElementNotFoundException(
				"Project '$canonicalPath' is not in the Project Manager index."
			)

			var currentFavorite = editorProjectConfigs[matchingKey]?.get("favorite").toBoolean()
			if (favorite != null) {
				currentFavorite = favorite.value
				editorProjectConfigs.put(matchingKey, "favorite", currentFavorite.toString())
				try {
					editorProjectConfigs.store(editorProjectConfigFile)
				} catch (e: Exception) {
					Log.e(TAG, "Unable to update favorite status in $editorProjectConfigFile", e)
					throw AppFunctionAppUnknownException("Unable to save favorite status to the Project Manager index.")
				}
			}

			if (updatesProjectFile) {
				try {
					val projectConfig = createGodotWini(projectFile)
					if (projectName != null) {
						projectConfig.put("application", "config/name", quoteGodotString(projectName.value!!.trim()))
					}
					if (description != null) {
						val newDescription = description.value?.trim()
						if (newDescription.isNullOrEmpty()) {
							projectConfig["application"]?.remove("config/description")
						} else {
							projectConfig.put("application", "config/description", quoteGodotString(newDescription))
						}
					}
					if (tags != null) {
						val cleanedTags = tags.value.map { it.trim() }.filter { it.isNotEmpty() }.distinct()
						if (cleanedTags.isEmpty()) {
							projectConfig["application"]?.remove("config/tags")
						} else {
							projectConfig.put("application", "config/tags", formatPackedStringArray(cleanedTags))
						}
					}
					projectConfig.store(projectFile)
				} catch (e: Exception) {
					Log.e(TAG, "Unable to update project metadata at $projectFile", e)
					throw AppFunctionAppUnknownException("Unable to save changes to project.godot.")
				}
			}

			currentFavorite
		}

		return@withContext loadProjectMetadata(canonicalPath, updatedFavorite)
	}

	/**
	 * Returns the current runtime state of the Godot Editor and any active playtest session.
	 *
	 * @return Current editor running state, mode, open project path, and playtest session status.
	 */
	@AppFunctionDeclaration(isDescribedByKDoc = true)
	suspend fun getEditorStatus(): EditorStatus = withContext(Dispatchers.Main) {
		val godot = Godot.getInstance(this@BaseEditorFunctionService)
		val editorActivity = getRunningEditorActivity(this@BaseEditorFunctionService)
		if (editorActivity == null) {
			return@withContext EditorStatus(
				isRunning = false,
				mode = MODE_STOPPED,
				currentProjectPath = "",
				isGameRunning = false,
				isGamePaused = false,
				isGameAudioMuted = false,
			)
		}

		val mode = when {
			godot.isEditorHint() -> MODE_EDITOR
			godot.isProjectManagerHint() -> MODE_PROJECT_MANAGER
			else -> MODE_STOPPED
		}
		val currentProjectPath = if (mode == MODE_EDITOR) editorActivity.getCurrentProjectPath() else ""
		val isGameRunning = editorActivity.hasRunningGame()

		return@withContext EditorStatus(
			isRunning = mode != MODE_STOPPED,
			mode = mode,
			currentProjectPath = currentProjectPath,
			isGameRunning = isGameRunning,
			isGamePaused = isGameRunning && editorActivity.isGamePaused(),
			isGameAudioMuted = isGameRunning && editorActivity.isGameAudioMuted(),
		)
	}

	/**
	 * Plays the currently open project's main scene or a specified scene in the active Godot Editor session.
	 *
	 * @param scenePath Optional scene resource path (for example res://levels/level1.tscn). If null or blank, plays the project's main scene.
	 * @return True if the play request was dispatched to the running editor.
	 */
	@AppFunctionDeclaration(isDescribedByKDoc = true, isEnabled = false)
	suspend fun playCurrentProject(
		scenePath: String? = null,
	): Boolean = withContext(Dispatchers.Main) {
		val editorActivity = requireEditingProjectActivity()
		editorActivity.playProjectScene(scenePath?.trim()?.takeIf { it.isNotEmpty() })
		return@withContext true
	}

	/**
	 * Pauses or resumes the active playtest game session running from the Godot Editor.
	 *
	 * @param paused True to pause the running game, false to resume it.
	 * @return True if the pause state was applied.
	 */
	@AppFunctionDeclaration(isDescribedByKDoc = true, isEnabled = false)
	suspend fun setGamePaused(paused: Boolean): Boolean = withContext(Dispatchers.Main) {
		val editorActivity = requireRunningGameEditorActivity()
		editorActivity.suspendGame(paused)
		return@withContext true
	}

	/**
	 * Sets the playback time scale of the active playtest game session.
	 *
	 * @param scale Positive playback speed multiplier (for example 0.5 for half speed, 1.0 for normal speed, or 2.0 for double speed).
	 * @return True if the time scale was applied.
	 */
	@AppFunctionDeclaration(isDescribedByKDoc = true, isEnabled = false)
	suspend fun setGameTimeScale(scale: Double): Boolean = withContext(Dispatchers.Main) {
		if (!scale.isFinite() || scale <= 0.0) {
			throw AppFunctionInvalidArgumentException("Time scale must be a finite number greater than 0.")
		}
		val editorActivity = requireRunningGameEditorActivity()
		if (scale == 1.0) {
			editorActivity.resetTimeScale()
		} else {
			editorActivity.setTimeScale(scale)
		}
		return@withContext true
	}

	/**
	 * Mutes or unmutes debug audio for the active playtest game session.
	 *
	 * @param muted True to mute game audio, false to unmute it.
	 * @return True if the audio mute state was applied.
	 */
	@AppFunctionDeclaration(isDescribedByKDoc = true, isEnabled = false)
	suspend fun setGameAudioMuted(muted: Boolean): Boolean = withContext(Dispatchers.Main) {
		val editorActivity = requireRunningGameEditorActivity()
		editorActivity.muteAudio(muted)
		return@withContext true
	}

	private fun requireEditingProjectActivity(): BaseGodotEditor {
		val godot = Godot.getInstance(this)
		val editorActivity = getRunningEditorActivity(this)
		if (editorActivity == null || !godot.isEditorHint()) {
			throw AppFunctionDisabledException("No Godot project is currently open in the editor.")
		}
		return editorActivity
	}

	private fun requireRunningGameEditorActivity(): BaseGodotEditor {
		val editorActivity = requireEditingProjectActivity()
		if (!editorActivity.hasRunningGame()) {
			throw AppFunctionDisabledException("No playtest game session is currently running.")
		}
		return editorActivity
	}

	private suspend fun readIndexedProjects(): Map<String, Boolean> = projectsConfigMutex.withLock {
		val editorProjectConfigFile = getEditorProjectConfigFile(this)
		if (!editorProjectConfigFile.exists()) {
			return@withLock emptyMap()
		}

		val projectPaths = linkedMapOf<String, Boolean>()
		try {
			val editorProjectConfigs = createGodotWini(editorProjectConfigFile)
			for ((sectionPath, section) in editorProjectConfigs) {
				projectPaths[sectionPath] = section["favorite"].toBoolean()
			}
		} catch (e: Exception) {
			Log.e(TAG, "Unable to parse editor project configs $editorProjectConfigFile", e)
			throw AppFunctionAppUnknownException("Unable to read the Project Manager index.")
		}
		return@withLock projectPaths
	}

	/**
	 * Register the project located at [canonicalPath] in the editor's projects index.
	 */
	private suspend fun registerProjectInIndex(canonicalPath: String, favorite: Boolean) {
		projectsConfigMutex.withLock {
			val editorProjectConfigFile = getEditorProjectConfigFile(this)
			editorProjectConfigFile.parentFile?.mkdirs()
			try {
				val editorProjectConfigs = createGodotWini(editorProjectConfigFile)
				val existingKey = editorProjectConfigs.keys.firstOrNull { key ->
					key == canonicalPath || normalizePathOrOriginal(key) == canonicalPath
				}
				if (existingKey == null) {
					editorProjectConfigs.put(canonicalPath, "favorite", favorite.toString())
					editorProjectConfigs.store(editorProjectConfigFile)
				}
			} catch (e: Exception) {
				Log.e(TAG, "Unable to register project $canonicalPath in $editorProjectConfigFile", e)
				throw AppFunctionAppUnknownException("Unable to register project in the Project Manager index.")
			}
		}
	}

	private fun loadProjectMetadata(path: String, favorite: Boolean): ProjectMetadata {
		val projectConfigFile = File(path, PROJECT_METADATA_FILE_NAME)
		if (!projectConfigFile.isFile) {
			return ProjectMetadata(
				path = path,
				projectName = File(path).name.ifEmpty { "Unnamed Project" },
				description = "",
				favorite = favorite,
				tags = emptyList(),
				mainScene = "",
				renderer = "",
				lastEdited = Instant.EPOCH,
				configVersion = 0,
				isMissing = true,
			)
		}

		return try {
			val projectConfig = createGodotWini(projectConfigFile)
			val applicationSection = projectConfig["application"]
			val renderingSection = projectConfig["rendering"]

			val rawName = unquoteGodotString(applicationSection?.get("config/name"))
			val projectName = rawName.ifBlank { "Unnamed Project" }
			val description = unquoteGodotString(applicationSection?.get("config/description"))
			val tags = parsePackedStringArray(applicationSection?.get("config/tags"))
			val mainScene = unquoteGodotString(applicationSection?.get("run/main_scene"))
			val renderer = unquoteGodotString(renderingSection?.get("renderer/rendering_method"))
			val configVersion = projectConfig.get("", "config_version")?.trim()?.toIntOrNull() ?: 0
			val lastEdited = Instant.ofEpochMilli(projectConfigFile.lastModified())

			ProjectMetadata(
				path = path,
				projectName = projectName,
				description = description,
				favorite = favorite,
				tags = tags,
				mainScene = mainScene,
				renderer = renderer,
				lastEdited = lastEdited,
				configVersion = configVersion,
				isMissing = false,
			)
		} catch (e: Exception) {
			Log.e(TAG, "Unable to load data for project under $path", e)
			ProjectMetadata(
				path = path,
				projectName = File(path).name.ifEmpty { "Unnamed Project" },
				description = "",
				favorite = favorite,
				tags = emptyList(),
				mainScene = "",
				renderer = "",
				lastEdited = Instant.ofEpochMilli(projectConfigFile.lastModified()),
				configVersion = 0,
				isMissing = false,
			)
		}
	}

	private suspend fun scanDirectoryRecursive(
		dir: File,
		depth: Int,
		discoveredPaths: MutableList<String>,
	) {
		currentCoroutineContext().ensureActive()
		if (depth > MAX_SCAN_DEPTH) {
			return
		}

		val projectFile = File(dir, PROJECT_METADATA_FILE_NAME)
		if (projectFile.isFile) {
			discoveredPaths.add(normalizePath(dir.absolutePath))
			return
		}

		val children = dir.listFiles() ?: return
		for (child in children) {
			currentCoroutineContext().ensureActive()
			if (child.isDirectory && !child.name.startsWith(".")) {
				scanDirectoryRecursive(child, depth + 1, discoveredPaths)
			}
		}
	}

	/**
	 * Build a [PendingIntent] to open the Godot project located at [canonicalPath].
	 */
	private fun buildOpenProjectPendingIntent(canonicalPath: String): PendingIntent {
		val editorIntent = BaseGodotEditor.getNewGodotInstanceIntent(
			this,
			arrayOf(BaseGodotEditor.EDITOR_ARG, BaseGodotEditor.PATH_ARG, canonicalPath),
		)

		return PendingIntent.getActivity(
			this,
			("open:$canonicalPath").hashCode(),
			editorIntent,
			PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
		)
	}

	private fun normalizePathOrOriginal(path: String): String {
		if (path.isBlank()) {
			return path
		}
		return try {
			File(path).canonicalPath
		} catch (_: Exception) {
			path
		}
	}
}
