/**************************************************************************/
/*  BaseGodotEditor.kt                                                    */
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

package org.godotengine.editor

import android.Manifest
import android.app.ActivityManager
import android.app.ActivityOptions
import android.content.ComponentName
import android.content.ContentResolver
import android.content.Context
import android.content.Intent
import android.content.pm.ActivityInfo
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.os.Build
import android.os.Bundle
import android.os.Debug
import android.os.Environment
import android.os.Process
import android.system.Os
import android.util.Log
import android.view.View
import android.widget.TextView
import android.widget.Toast
import androidx.activity.enableEdgeToEdge
import androidx.annotation.CallSuper
import androidx.core.content.edit
import androidx.core.splashscreen.SplashScreen.Companion.installSplashScreen
import androidx.core.view.isVisible
import androidx.window.layout.WindowMetricsCalculator
import org.godotengine.editor.appfunctions.BaseEditorFunctionService
import org.godotengine.editor.buildprovider.GradleBuildProvider
import org.godotengine.editor.embed.EmbeddedGodotGame
import org.godotengine.editor.embed.GameMenuFragment
import org.godotengine.editor.utils.Utils
import org.godotengine.editor.utils.signApk
import org.godotengine.editor.utils.verifyApk
import org.godotengine.godot.BuildProvider
import org.godotengine.godot.Godot
import org.godotengine.godot.GodotActivity
import org.godotengine.godot.GodotLib
import org.godotengine.godot.editor.utils.EditorUtils
import org.godotengine.godot.editor.utils.GameMenuUtils
import org.godotengine.godot.editor.utils.GameMenuUtils.GameEmbedMode
import org.godotengine.godot.editor.utils.GameMenuUtils.fetchGameEmbedMode
import org.godotengine.godot.error.Error
import org.godotengine.godot.utils.DialogUtils
import org.godotengine.godot.utils.PermissionsUtil
import org.godotengine.godot.utils.ProcessPhoenix
import org.godotengine.openxr.vendors.utils.*
import java.io.File
import kotlin.math.min
import kotlin.text.indexOf

/**
 * Base class for the Godot Android Editor activities.
 *
 * This provides the basic templates for the activities making up this application.
 * Each derived activity runs in its own process, which enable up to have several instances of
 * the Godot engine up and running at the same time.
 */
abstract class BaseGodotEditor : GodotActivity(), GameMenuFragment.GameMenuListener {

	companion object {
		private val TAG = BaseGodotEditor::class.java.simpleName

		private const val WAIT_FOR_DEBUGGER = false

		internal const val EXTRA_EDITOR_HINT = "editor_hint"
		internal const val EXTRA_PROJECT_MANAGER_HINT = "project_manager_hint"
		internal const val EXTRA_GAME_MENU_STATE = "game_menu_state"
		internal const val EXTRA_IS_GAME_EMBEDDED = "is_game_embedded"
		internal const val EXTRA_IS_GAME_RUNNING = "is_game_running"
		private const val EXTRA_EDITOR_ENV_VARIABLES = "editor_env_variables"

		// Benchmarking extras.
		private const val EXTRA_LOAD_EMPTY_BENCHMARK_PROJECT = "load_empty_benchmark_project"
		private const val EXTRA_BENCHMARK_RENDERING_METHOD = "benchmark_rendering_method"

		// Command line arguments.
		private const val FULLSCREEN_ARG = "--fullscreen"
		private const val FULLSCREEN_ARG_SHORT = "-f"
		internal const val EDITOR_ARG = "--editor"
		internal const val EDITOR_ARG_SHORT = "-e"
		internal const val EDITOR_PROJECT_MANAGER_ARG = "--project-manager"
		internal const val EDITOR_PROJECT_MANAGER_ARG_SHORT = "-p"
		internal const val XR_MODE_ARG = "--xr-mode"
		internal const val SCENE_ARG = "--scene"
		internal const val PATH_ARG = "--path"
		private const val RUN_INSTANCE_ARG = "--run_instance"

		// Info for the various classes used by the editor.
		internal val EDITOR_MAIN_INFO = EditorWindowInfo(GodotEditor::class.java, 777, "")
		internal val EMBEDDED_RUN_GAME_INFO = EditorWindowInfo(EmbeddedGodotGame::class.java, 2667, ":EmbeddedGodotGame")
		internal val XR_RUN_GAME_INFO = EditorWindowInfo(GodotXRGame::class.java, 1667, ":GodotXRGame", LaunchPolicy.ADJACENT)

		internal val SPATIAL_CONTAINER_RUN_GAME_INFO_0 = EditorWindowInfo(GodotSpatialContainerGame0::class.java,
			3667, ":GodotSpatialContainerGame0", LaunchPolicy.ADJACENT)
		internal val SPATIAL_CONTAINER_RUN_GAME_INFO_1 = EditorWindowInfo(GodotSpatialContainerGame1::class.java,
			3668, ":GodotSpatialContainerGame1", LaunchPolicy.ADJACENT)

		internal val RUN_GAME_INFO_0 = EditorWindowInfo(GodotGame0::class.java, 667, ":GodotGame0", LaunchPolicy.AUTO)
		internal val RUN_GAME_INFO_1 = EditorWindowInfo(GodotGame1::class.java, 668, ":GodotGame1", LaunchPolicy.AUTO)

		private fun isRunGameInfo(editorWindowInfo: EditorWindowInfo): Boolean {
			return editorWindowInfo == RUN_GAME_INFO_0 || editorWindowInfo == RUN_GAME_INFO_1
		}

		private fun getRunGameInfoForInstance(runInstance: Int): EditorWindowInfo {
			return when (runInstance) {
				1 -> RUN_GAME_INFO_1
				else -> RUN_GAME_INFO_0
			}
		}

		internal fun isSpatialContainerRunGameInfo(editorWindowInfo: EditorWindowInfo): Boolean {
			return editorWindowInfo == SPATIAL_CONTAINER_RUN_GAME_INFO_0 ||
				editorWindowInfo == SPATIAL_CONTAINER_RUN_GAME_INFO_1
		}

		internal fun isSpatialContainerRunGameInfoWindowId(windowId: Int): Boolean {
			return windowId == SPATIAL_CONTAINER_RUN_GAME_INFO_0.windowId ||
				windowId == SPATIAL_CONTAINER_RUN_GAME_INFO_1.windowId
		}

		private fun getSpatialContainerRunGameInfoForInstance(runInstance: Int): EditorWindowInfo {
			return when (runInstance) {
				1 -> SPATIAL_CONTAINER_RUN_GAME_INFO_1
				else -> SPATIAL_CONTAINER_RUN_GAME_INFO_0
			}
		}

		/** Default behavior, means we check project settings **/
		private const val XR_MODE_DEFAULT = "default"

		/**
		 * Ignore project settings, OpenXR is disabled
		 */
		private const val XR_MODE_OFF = "off"

		/**
		 * Ignore project settings, OpenXR is enabled
		 */
		private const val XR_MODE_ON = "on"

		/**
		 * Sets of constants to specify the window to use to run the project.
		 *
		 * Should match the values in 'editor/editor_settings.cpp' for the
		 * 'run/window_placement/android_window' setting.
		 */
		private const val ANDROID_WINDOW_AUTO = 0
		private const val ANDROID_WINDOW_SAME_AS_EDITOR = 1
		private const val ANDROID_WINDOW_SIDE_BY_SIDE_WITH_EDITOR = 2

		// Game menu constants.
		internal const val KEY_GAME_MENU_ACTION = "key_game_menu_action"
		internal const val KEY_GAME_MENU_ACTION_PARAM1 = "key_game_menu_action_param1"

		internal const val GAME_MENU_ACTION_SET_SUSPEND = "setSuspend"
		internal const val GAME_MENU_ACTION_NEXT_FRAME = "nextFrame"
		internal const val GAME_MENU_ACTION_SET_NODE_TYPE = "setNodeType"
		internal const val GAME_MENU_ACTION_SET_SELECT_MODE = "setSelectMode"
		internal const val GAME_MENU_ACTION_SET_SELECTION_VISIBLE = "setSelectionVisible"
		internal const val GAME_MENU_ACTION_SET_SELECTION_AVOID_LOCKED = "setSelectionAvoidLocked"
		internal const val GAME_MENU_ACTION_SET_SELECTION_PREFER_GROUP = "setSelectionPreferGroup"
		internal const val GAME_MENU_ACTION_SET_CAMERA_OVERRIDE = "setCameraOverride"
		internal const val GAME_MENU_ACTION_SET_CAMERA_MANIPULATE_MODE = "setCameraManipulateMode"
		internal const val GAME_MENU_ACTION_RESET_CAMERA_2D_POSITION = "resetCamera2DPosition"
		internal const val GAME_MENU_ACTION_RESET_CAMERA_3D_POSITION = "resetCamera3DPosition"
		internal const val GAME_MENU_ACTION_EMBED_GAME_ON_PLAY = "embedGameOnPlay"
		internal const val GAME_MENU_ACTION_SET_DEBUG_MUTE_AUDIO = "setDebugMuteAudio"
		internal const val GAME_MENU_ACTION_RESET_TIME_SCALE = "resetTimeScale"
		internal const val GAME_MENU_ACTION_SET_TIME_SCALE = "setTimeScale"

		private const val GAME_WORKSPACE = "Game"
		private const val SCRIPT_WORKSPACE = "Script"

		internal const val SNACKBAR_SHOW_DURATION_MS = 5000L

		private const val PREF_KEY_DONT_SHOW_GAME_RESUME_HINT = "pref_key_dont_show_game_resume_hint"

		@JvmStatic
		fun isRunningInInstrumentationOrUserTestHarness(): Boolean {
			// Check if running in user test harness.
			if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && ActivityManager.isRunningInUserTestHarness()) {
				return true
			}

			if (BuildConfig.BUILD_TYPE == "release") {
				return false
			}

			if (BuildConfig.BUILD_TYPE == "benchmark") {
				return true
			}

			// Check if running in instrumentation.
			return try {
				Class.forName("org.godotengine.editor.GodotEditorTest")
				true
			} catch (_: ClassNotFoundException) {
				false
			}
		}

		private fun resolveGameEmbedModeIfNeeded(context: Context, embedMode: GameEmbedMode): GameEmbedMode {
			return when (embedMode) {
				GameEmbedMode.AUTO -> {
					val editor = context as? BaseGodotEditor
					if (editor == null || editor.isInMultiWindowMode || editor.isLargeScreen || isNativeXRDevice(context)) {
						GameEmbedMode.DISABLED
					} else {
						GameEmbedMode.ENABLED
					}
				}

				else -> embedMode
			}
		}

		/**
		 * If the launch policy is [LaunchPolicy.AUTO], resolve it into a specific policy based on the
		 * editor setting or device and screen metrics.
		 */
		private fun resolveLaunchPolicyIfNeeded(context: Context, policy: LaunchPolicy): LaunchPolicy {
			return when (policy) {
				LaunchPolicy.AUTO -> {
					val editor = context as? BaseGodotEditor ?: return LaunchPolicy.SAME
					val defaultLaunchPolicy = if (editor.isInMultiWindowMode || editor.isLargeScreen || isNativeXRDevice(context)) {
						LaunchPolicy.ADJACENT
					} else {
						LaunchPolicy.SAME
					}

					try {
						when (Integer.parseInt(GodotLib.getEditorSetting("run/window_placement/android_window"))) {
							ANDROID_WINDOW_SAME_AS_EDITOR -> LaunchPolicy.SAME
							ANDROID_WINDOW_SIDE_BY_SIDE_WITH_EDITOR -> LaunchPolicy.ADJACENT

							else -> {
								// ANDROID_WINDOW_AUTO
								defaultLaunchPolicy
							}
						}
					} catch (e: NumberFormatException) {
						Log.w(TAG, "Error parsing the Android window placement editor setting", e)
						// Fall-back to the default launch policy.
						defaultLaunchPolicy
					}
				}

				else -> {
					policy
				}
			}
		}

		internal fun retrieveEditorWindowInfo(context: Context, args: Array<String>, gameEmbedMode: GameEmbedMode = GameEmbedMode.AUTO): EditorWindowInfo {
			var hasEditor = false
			var xrMode = XR_MODE_DEFAULT
			var runInstance = 0

			var i = 0
			while (i < args.size) {
				when (args[i++]) {
					EDITOR_ARG, EDITOR_ARG_SHORT, EDITOR_PROJECT_MANAGER_ARG, EDITOR_PROJECT_MANAGER_ARG_SHORT -> hasEditor = true
					XR_MODE_ARG -> {
						xrMode = args[i++]
					}
					RUN_INSTANCE_ARG -> {
						val runInstanceValue = args[i++]
						try {
							runInstance = runInstanceValue.toInt()
						} catch (e: NumberFormatException) {
							Log.w(TAG, "Unable to parse run instance number: $runInstanceValue", e)
						}
					}
				}
			}

			if (hasEditor) {
				return EDITOR_MAIN_INFO
			}

			// Launching a game.
			if (isNativeXRDevice(context)) {
				val gameInfo = if (xrMode == XR_MODE_ON) {
					XR_RUN_GAME_INFO
				} else if ((xrMode == XR_MODE_DEFAULT && GodotLib.getGlobal("xr/openxr/enabled").toBoolean())) {
					if (getHybridAppLaunchMode() == HybridLaunchMode.PANEL) {
						getRunGameInfoForInstance(runInstance)
					} else {
						XR_RUN_GAME_INFO
					}
				} else {
					// Native XR devices don't support embed mode yet.
					getRunGameInfoForInstance(runInstance)
				}

				return if (gameInfo == XR_RUN_GAME_INFO && GodotSpatialContainerGame.isSpatialContainerEnabled()) {
					getSpatialContainerRunGameInfoForInstance(runInstance)
				} else {
					gameInfo
				}
			}

			// Project manager doesn't support embed mode.
			val editor = context as? BaseGodotEditor
			if (editor?.godot?.isProjectManagerHint() == true) {
				return RUN_GAME_INFO_0
			}

			// Check for embed mode launch (not supported on native XR devices).
			val resolvedEmbedMode = resolveGameEmbedModeIfNeeded(context, gameEmbedMode)
			return if (resolvedEmbedMode == GameEmbedMode.DISABLED) {
				RUN_GAME_INFO_0
			} else {
				EMBEDDED_RUN_GAME_INFO
			}
		}

		/**
		 * Retrieve the [Intent] that can handle the given [editorWindowInfo] and [args].
		 */
		internal fun getNewGodotInstanceIntent(context: Context, args: Array<String>, editorWindowInfo: EditorWindowInfo = retrieveEditorWindowInfo(context, args)): Intent {
			// If we're launching an editor window (project manager or editor) and we're in
			// fullscreen mode, we want to remain in fullscreen mode.
			// This doesn't apply to the play / game window since for that window fullscreen is
			// controlled by the game logic.
			val editor = context as? BaseGodotEditor
			val updatedArgs = if ((editorWindowInfo == EDITOR_MAIN_INFO || isRunGameInfo(editorWindowInfo)) &&
				editor?.godot?.isInImmersiveMode() == true &&
				!args.contains(FULLSCREEN_ARG) &&
				!args.contains(FULLSCREEN_ARG_SHORT)
			) {
				args + FULLSCREEN_ARG
			} else {
				args
			}

			// Retrieve the environment variables.
			val envVariables = Bundle().apply {
				val customFeatures = Os.getenv("GODOT_EDITOR_CUSTOM_FEATURES")
				if (!customFeatures.isNullOrEmpty()) {
					putString("GODOT_EDITOR_CUSTOM_FEATURES", customFeatures)
				}
			}

			val newInstance = Intent()
				.setComponent(ComponentName(context, editorWindowInfo.windowClassName))
				.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
				.putExtra(EXTRA_COMMAND_LINE_PARAMS, updatedArgs)
				.putExtra(EXTRA_EDITOR_HINT, editor?.godot?.isEditorHint() == true)
				.putExtra(EXTRA_PROJECT_MANAGER_HINT, editor?.godot?.isProjectManagerHint() == true)
				// Environment variables are process specific, so we need to pass them to the new process we're starting.
				.putExtra(EXTRA_EDITOR_ENV_VARIABLES, envVariables)

			val launchPolicy = resolveLaunchPolicyIfNeeded(context, editorWindowInfo.launchPolicy)
			if (launchPolicy == LaunchPolicy.ADJACENT) {
				Log.v(TAG, "Adding flag for adjacent launch")
				newInstance.addFlags(Intent.FLAG_ACTIVITY_LAUNCH_ADJACENT)
			}
			return newInstance
		}
	}

	internal val gradleBuildProvider: GradleBuildProvider = GradleBuildProvider(this, this)
	internal val editorMessageDispatcher = EditorMessageDispatcher(this)
	private val editorLoadingIndicator: View? by lazy { findViewById(R.id.editor_loading_indicator) }

	private val embeddedGameViewContainerWindow: View? by lazy { findViewById<View?>(R.id.embedded_game_view_container_window)?.apply {
		setOnClickListener {
			// Hide the game menu screen overlay.
			it.isVisible = false
		}

		// Prevent the game menu screen overlay from hiding when clicking inside of the panel bounds.
		findViewById<View?>(R.id.embedded_game_view_container)?.isClickable = true
	} }
	private val embeddedGameStateLabel: TextView? by lazy { findViewById<TextView?>(R.id.embedded_game_state_label)?.apply {
		setOnClickListener {
			godot?.runOnRenderThread {
				GameMenuUtils.playMainScene()
			}
		}
	} }
	protected val gameMenuContainer: View? by lazy {
		findViewById(R.id.game_menu_fragment_container)
	}
	protected var gameMenuFragment: GameMenuFragment? = null
	protected val gameMenuState = Bundle()

	private val updatedCommandLineParams = ArrayList<String>()

	private var changingOrientationAllowed = false
	private var distractionFreeModeEnabled = false
	private var activeWorkspace: String? = null
	private var currentOrientation = Configuration.ORIENTATION_UNDEFINED

	override fun getGodotAppLayout() = R.layout.godot_editor_layout

	internal open fun getEditorWindowInfo() = EDITOR_MAIN_INFO

	/**
	 * Set of permissions to be excluded when requesting all permissions at startup.
	 *
	 * The permissions in this set will be requested on demand based on use cases.
	 */
	@CallSuper
	protected open fun getExcludedPermissions(): MutableSet<String> {
		val excludedPermissions = mutableSetOf(
			// The RECORD_AUDIO permission is requested when the "audio/driver/enable_input" project
			// setting is enabled.
			Manifest.permission.RECORD_AUDIO,
			// The CAMERA permission is requested when `CameraFeed.feed_is_active` is enabled.
			Manifest.permission.CAMERA,
			// The REQUEST_INSTALL_PACKAGES permission is requested the first time we attempt to
			// open an apk file.
			Manifest.permission.REQUEST_INSTALL_PACKAGES,
		)

		// XR runtime permissions should only be requested when the "xr/openxr/enabled" project setting
		// is enabled.
		excludedPermissions.addAll(getXRRuntimePermissions())
		return excludedPermissions
	}

	/**
	 * Set of permissions to request when the "xr/openxr/enabled" project setting is enabled.
	 */
	@CallSuper
	protected open fun getXRRuntimePermissions(): MutableSet<String> {
		return mutableSetOf()
	}

	override fun shouldSanitizeLaunchIntent(): Boolean {
		return BuildConfig.BUILD_TYPE == "release" || (isRunningInInstrumentationOrUserTestHarness() && BuildConfig.BUILD_TYPE != "benchmark")
	}

	override fun onCreate(savedInstanceState: Bundle?) {
		installSplashScreen()

		val editorWindowInfo = getEditorWindowInfo()
		if (editorWindowInfo == EDITOR_MAIN_INFO || isRunGameInfo(editorWindowInfo)) {
			enableEdgeToEdge()
		}

		// Skip permissions request if running in a device farm (e.g. firebase test lab) or if requested via the launch
		// intent (e.g. instrumentation tests).
		val skipPermissionsRequest = isRunningInInstrumentationOrUserTestHarness()
		if (!skipPermissionsRequest) {
			// We exclude certain permissions from the set we request at startup, as they'll be
			// requested on demand based on use cases.
			PermissionsUtil.requestManifestPermissions(this, getExcludedPermissions())
		}

		editorMessageDispatcher.parseStartIntent(packageManager, intent)

		if (BuildConfig.BUILD_TYPE == "debug" && WAIT_FOR_DEBUGGER) {
			Debug.waitForDebugger()
		}

		super.onCreate(savedInstanceState)

		// Add the game menu bar.
		setupGameMenuBar()

		if (!isLargeScreen && !isNativeXRDevice(applicationContext) && godot?.isEditorHint() == true) {
			// Lock the editor screen orientation to landscape on small screens.
			changingOrientationAllowed = true
			requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_USER_LANDSCAPE
			changingOrientationAllowed = false
		}
	}

	override fun onConfigurationChanged(newConfig: Configuration) {
		super.onConfigurationChanged(newConfig)

		// Some editor parts are hidden on small screens due to width limitations in portrait.
		if (!isLargeScreen && currentOrientation != newConfig.orientation) {
			currentOrientation = newConfig.orientation
			godot?.runOnRenderThread {
				EditorUtils.orientationChanged(currentOrientation == Configuration.ORIENTATION_PORTRAIT)
			}
		}
	}

	override fun onDestroy() {
		syncAppFunctionStates(isDestroyed = true)
		gradleBuildProvider.buildEnvDisconnect()
		super.onDestroy()
	}

	override fun onNewIntent(newIntent: Intent) {
		if (newIntent.hasCategory(HYBRID_APP_PANEL_CATEGORY) || newIntent.hasCategory(HYBRID_APP_IMMERSIVE_CATEGORY) || newIntent.hasCategory(HYBRID_APP_SPATIAL_CATEGORY)) {
			val params = retrieveCommandLineParamsFromLaunchIntent(newIntent)
			Log.d(TAG, "Received hybrid transition intent $newIntent with parameters ${params.contentToString()}")
			// Override EXTRA_NEW_LAUNCH so the editor is not restarted
			newIntent.putExtra(EXTRA_NEW_LAUNCH, false)

			// Look for the scene, XR-mode, and hybrid data arguments.
			var scene = ""
			var xrMode = XR_MODE_DEFAULT
			var path = ""
			var base64HybridData = ""
			var explicitHybridSwitchFlag = false
			if (params.isNotEmpty()) {
				val sceneIndex = params.indexOf(SCENE_ARG)
				if (sceneIndex != -1 && sceneIndex + 1 < params.size) {
					scene = params[sceneIndex +1]
				}

				val xrModeIndex = params.indexOf(XR_MODE_ARG)
				if (xrModeIndex != -1 && xrModeIndex + 1 < params.size) {
					xrMode = params[xrModeIndex + 1]
				}

				val pathIndex = params.indexOf(PATH_ARG)
				if (pathIndex != -1 && pathIndex + 1 < params.size) {
					path = params[pathIndex + 1]
				}

				val hybridDataIndex = params.indexOf(HYBRID_DATA_ARG)
				if (hybridDataIndex != -1 && hybridDataIndex + 1 < params.size) {
					base64HybridData = params[hybridDataIndex + 1]
				}

				explicitHybridSwitchFlag = params.contains(EXPLICIT_HYBRID_SWITCH_ARG)
			}

			val sceneArgs = mutableSetOf(XR_MODE_ARG, xrMode, HYBRID_DATA_ARG, base64HybridData).apply {
				if (path.isNotEmpty() && scene.isEmpty()) {
					add(PATH_ARG)
					add(path)
				}

				if (explicitHybridSwitchFlag) {
					add(EXPLICIT_HYBRID_SWITCH_ARG)
				}
			}

			playProjectScene(scene, sceneArgs.toTypedArray())
		}

		super.onNewIntent(newIntent)
	}

	override fun handleStartIntent(intent: Intent, newLaunch: Boolean) {
		// Apply the passed on environment variables.
		val envVariables = intent.getBundleExtra(EXTRA_EDITOR_ENV_VARIABLES)
		if (envVariables != null && !envVariables.isEmpty) {
			for (env in envVariables.keySet()) {
				Os.setenv(env, envVariables.getString(env), true)
			}
		}

		when (intent.action) {
			Intent.ACTION_VIEW -> {
				val rootDir = Environment.getExternalStorageDirectory().canonicalPath

				val dataPath = when (intent.scheme) {
					ContentResolver.SCHEME_FILE -> {
						intent.data?.path
					}

					ContentResolver.SCHEME_CONTENT -> {
						// This approach is not recommend with 'content' scheme, but we require the filesystem path in
						// order to open its parent directory and load the project.
						val uriPath = intent.data?.path
						if (uriPath != null) {
							// Try and see if the external storage directory is part of the uri path.
							val rootDirIndex = uriPath.indexOf(rootDir)
							if (rootDirIndex != -1) {
								uriPath.substring(rootDirIndex)
							} else {
								// Try and see if we can retrieve an existing relative path.
								val pathParts = uriPath.split(':', '/')
								var currentPath = ""
								for (index in pathParts.size -1 downTo 0) {
									currentPath = if (currentPath == "") {
										pathParts[index]
									} else {
										"${pathParts[index]}/$currentPath"
									}
									val currentFile = File(rootDir, currentPath)
									if (currentFile.exists()) {
										break
									}
								}
								currentPath
							}
						} else {
							null
						}
					}

					else -> null
				}

				if (!dataPath.isNullOrBlank()) {
					var dataFile = File(dataPath)
					if (!dataFile.isAbsolute) {
						dataFile = File(rootDir, dataPath)
					}

					val dataDir = dataFile.parentFile
					if (dataDir?.isDirectory == true) {
						val loadProjectArgs = arrayOf(EDITOR_ARG, PATH_ARG, dataDir.absolutePath)
						if (newLaunch) {
							// Update the command line parameters to load the specified project.
							updatedCommandLineParams.addAll(loadProjectArgs)
						} else {
							// Check if we are already editing the specified directory.
							var isEditor = false
							val currentPath = getCurrentProjectPath()
							for (arg in commandLine) {
								if (arg == EDITOR_ARG || arg == EDITOR_ARG_SHORT) {
									isEditor = true
									break
								}
							}
							if (!isEditor || currentPath != dataDir.absolutePath) {
								onNewGodotInstanceRequested(loadProjectArgs)
							}
						}
					}
				}
			}

			else -> {
				if (BuildConfig.BUILD_TYPE == "benchmark") {
					val benchmarkRenderingMethod = intent.getStringExtra(EXTRA_BENCHMARK_RENDERING_METHOD)
					if (!benchmarkRenderingMethod.isNullOrBlank()) {
						updatedCommandLineParams.addAll(arrayOf("--rendering-method", benchmarkRenderingMethod))
					}

					val shouldLoadEmptyBenchmarkProject = intent.getBooleanExtra(EXTRA_LOAD_EMPTY_BENCHMARK_PROJECT, false)
					if (shouldLoadEmptyBenchmarkProject) {
						val projectParentDir = getExternalFilesDir(null)
						if (projectParentDir != null) {
							val benchmarkDir = File(projectParentDir, "godot_benchmark")
							try {
								Log.v(TAG, "Benchmark directory is $benchmarkDir")
								if (!benchmarkDir.exists()) {
									if (benchmarkDir.mkdirs()) {
										Log.v(TAG, "Created benchmark directory: $benchmarkDir")
									} else {
										Log.e(TAG, "Unable to create editor benchmark directory")
									}
								}

								val projectMetadata = File(benchmarkDir, "project.godot")
								if (projectMetadata.createNewFile()) {
									Log.v(TAG, "Created project metadata file: $projectMetadata")
								}

								// Load the empty project.
								updatedCommandLineParams.addAll(
									arrayOf(
										EDITOR_ARG,
										PATH_ARG,
										benchmarkDir.canonicalPath
									)
								)
							} catch(e: Exception) {
								Log.e(TAG, "Unable to set up benchmark directory", e)
							}
						} else {
							Log.e(TAG, "Unable to access empty benchmark project directory.")
						}
					}
				}
			}
		}

		val newLaunchRequested = intent.getBooleanExtra(EXTRA_NEW_LAUNCH, false)
		if (!newLaunch && newLaunchRequested) {
			val requestedParams = retrieveCommandLineParamsFromLaunchIntent(intent)
			if (requestedParams.isNotEmpty()) {
				val wantsProjectManager = requestedParams.contains(EDITOR_PROJECT_MANAGER_ARG) ||
					requestedParams.contains(EDITOR_PROJECT_MANAGER_ARG_SHORT)
				val wantsEditor = requestedParams.contains(EDITOR_ARG) ||
					requestedParams.contains(EDITOR_ARG_SHORT)
				val pathIndex = requestedParams.indexOf(PATH_ARG)
				val requestedPath = if (pathIndex != -1 && pathIndex + 1 < requestedParams.size) {
					requestedParams[pathIndex + 1]
				} else {
					""
				}

				if (wantsProjectManager && godot?.isProjectManagerHint() == true) {
					intent.putExtra(EXTRA_NEW_LAUNCH, false)
				} else if (wantsEditor && requestedPath.isNotEmpty() &&
					godot?.isEditorHint() == true &&
					getCurrentProjectPath() == requestedPath
				) {
					intent.putExtra(EXTRA_NEW_LAUNCH, false)
				} else if (wantsProjectManager || wantsEditor) {
					onNewGodotInstanceRequested(requestedParams)
					return
				}
			}
		}

		super.handleStartIntent(intent, newLaunch)
	}

	internal fun getCurrentProjectPath(): String {
		var nextIsPath = false
		for (arg in commandLine) {
			if (nextIsPath) {
				return arg
			}

			if (arg == PATH_ARG) {
				nextIsPath = true
			}
		}
		return ""
	}

	internal fun launchProjectManager(): Boolean {
		if (godot?.isProjectManagerHint() == true || godot?.isEditorHint() == true) {
			onNewGodotInstanceRequested(arrayOf(EDITOR_PROJECT_MANAGER_ARG))
			return true
		}
		return false
	}

	internal fun hasRunningGame(): Boolean {
		return editorMessageDispatcher.hasEditorConnection(EMBEDDED_RUN_GAME_INFO) ||
			editorMessageDispatcher.hasEditorConnection(RUN_GAME_INFO_0) ||
			editorMessageDispatcher.hasEditorConnection(RUN_GAME_INFO_1) ||
			editorMessageDispatcher.hasEditorConnection(XR_RUN_GAME_INFO) ||
			editorMessageDispatcher.hasEditorConnection(SPATIAL_CONTAINER_RUN_GAME_INFO_0) ||
			editorMessageDispatcher.hasEditorConnection(SPATIAL_CONTAINER_RUN_GAME_INFO_1)
	}

	internal fun isGamePaused(): Boolean {
		return gameMenuState.getBoolean(GAME_MENU_ACTION_SET_SUSPEND, false)
	}

	internal fun isGameAudioMuted(): Boolean {
		return gameMenuState.getBoolean(GAME_MENU_ACTION_SET_DEBUG_MUTE_AUDIO, false)
	}

	internal fun playProjectScene(scenePath: String? = null, sceneArgs: Array<String> = emptyArray()) {
		godot?.runOnRenderThread {
			Log.d(TAG, "Running scene $scenePath with arguments: ${sceneArgs.contentToString()}")
			if (scenePath.isNullOrBlank()) {
				EditorUtils.runScene("", sceneArgs)
			} else {
				EditorUtils.runScene(scenePath, sceneArgs)
			}
		}
	}

	private fun syncAppFunctionStates(isDestroyed: Boolean = false) {
		if (Build.VERSION.SDK_INT < Build.VERSION_CODES.BAKLAVA || getEditorWindowInfo() != EDITOR_MAIN_INFO) {
			return
		}

		val isEditingProject = !isDestroyed && godot?.isEditorHint() == true
		val isGameRunning = !isDestroyed && hasRunningGame()
		BaseEditorFunctionService.updateLiveEditorFunctionsState(
			context = applicationContext,
			isEditingProject = isEditingProject,
			isGameRunning = isGameRunning,
		)
	}

	protected open fun shouldShowGameMenuBar() = gameMenuContainer != null

	private fun setupGameMenuBar() {
		if (shouldShowGameMenuBar()) {
			var currentFragment = supportFragmentManager.findFragmentById(R.id.game_menu_fragment_container)
			if (currentFragment !is GameMenuFragment) {
				Log.v(TAG, "Creating game menu fragment instance")
				currentFragment = GameMenuFragment().apply {
					arguments = Bundle().apply {
						putBundle(EXTRA_GAME_MENU_STATE, gameMenuState)
					}
				}
				supportFragmentManager.beginTransaction()
					.replace(R.id.game_menu_fragment_container, currentFragment, GameMenuFragment.TAG)
					.commitNowAllowingStateLoss()
			}

			gameMenuFragment = currentFragment
		}
	}

	override fun onGodotSetupCompleted() {
		super.onGodotSetupCompleted()
		val rightClickEmulationEnabled = enableRightClickEmulation()
		val panScaleEnabled = enablePanAndScaleGestures()
		val overrideVolumeButtonsEnabled = overrideVolumeButtons()
		val hapticEnabled = enableHapticOnLongPress()

		runOnUiThread {
			// Enable long press, panning and scaling gestures
			godotFragment?.godot?.renderView?.inputHandler?.apply {
				enableRightClickEmulation(rightClickEmulationEnabled)
				enablePanningAndScalingGestures(panScaleEnabled)
				setOverrideVolumeButtons(overrideVolumeButtonsEnabled)
				enableHapticFeedback(hapticEnabled)
			}
		}
	}

	private fun updateWindowAppearance() {
		val editorWindowInfo = getEditorWindowInfo()
		if (editorWindowInfo == EDITOR_MAIN_INFO || isRunGameInfo(editorWindowInfo)) {
			godot?.apply {
				enableImmersiveMode(isInImmersiveMode(), true)
				enableEdgeToEdge(isInEdgeToEdgeMode(), true)
				setSystemBarsAppearance()
			}
		}
	}

	override fun onGodotMainLoopStarted() {
		super.onGodotMainLoopStarted()
		syncAppFunctionStates()
		runOnUiThread {
			// Hide the loading indicator
			editorLoadingIndicator?.visibility = View.GONE
			updateWindowAppearance()
		}
	}

	override fun onResume() {
		super.onResume()
		updateWindowAppearance()

		if (getEditorWindowInfo() == EDITOR_MAIN_INFO &&
			godot?.isEditorHint() == true &&
			(editorMessageDispatcher.hasEditorConnection(EMBEDDED_RUN_GAME_INFO) ||
				editorMessageDispatcher.hasEditorConnection(RUN_GAME_INFO_0) ||
				editorMessageDispatcher.hasEditorConnection(RUN_GAME_INFO_1))) {
			// If this is the editor window, and this is not the project manager, and we have a running game, then show
			// a hint for how to resume the playing game.
			val sharedPrefs = Utils.getDefaultSharedPreferences(applicationContext)
			if (sharedPrefs?.getBoolean(PREF_KEY_DONT_SHOW_GAME_RESUME_HINT, false) == false) {
				DialogUtils.showSnackbar(
					this,
					getString(R.string.show_game_resume_hint),
					SNACKBAR_SHOW_DURATION_MS,
					getString(R.string.dont_show_again_message)
				) {
					sharedPrefs.edit {
						putBoolean(PREF_KEY_DONT_SHOW_GAME_RESUME_HINT, true)
					}
				}
			}
		}
	}

	override fun getCommandLine(): MutableList<String> {
		val params = super.getCommandLine()
		if (updatedCommandLineParams.isNotEmpty()) {
			params.addAll(updatedCommandLineParams)
		}
		if ((BuildConfig.BUILD_TYPE == "debug" || BuildConfig.BUILD_TYPE == "benchmark") && !params.contains("--benchmark")) {
			params.add("--benchmark")
		}
		return params
	}

	private fun getEditorWindowInfoForInstanceId(instanceId: Int): EditorWindowInfo? {
		return when (instanceId) {
			EDITOR_MAIN_INFO.windowId -> EDITOR_MAIN_INFO
			XR_RUN_GAME_INFO.windowId -> XR_RUN_GAME_INFO
			EMBEDDED_RUN_GAME_INFO.windowId -> EMBEDDED_RUN_GAME_INFO

			RUN_GAME_INFO_0.windowId -> RUN_GAME_INFO_0
			RUN_GAME_INFO_1.windowId -> RUN_GAME_INFO_1

			SPATIAL_CONTAINER_RUN_GAME_INFO_0.windowId -> SPATIAL_CONTAINER_RUN_GAME_INFO_0
			SPATIAL_CONTAINER_RUN_GAME_INFO_1.windowId -> SPATIAL_CONTAINER_RUN_GAME_INFO_1

			else -> null
		}
	}

	final override fun onNewGodotInstanceRequested(args: Array<String>): Int {
		val editorWindowInfo = retrieveEditorWindowInfo(this, args, fetchGameEmbedMode())

		// Check if this editor window is being terminated. If it's, delay the creation of a new instance until the
		// termination is complete.
		if (editorMessageDispatcher.isPendingForceQuit(editorWindowInfo)) {
			Log.v(TAG, "Scheduling new launch after termination of ${editorWindowInfo.windowId}")
			editorMessageDispatcher.runTaskAfterForceQuit(editorWindowInfo) {
				onNewGodotInstanceRequested(args)
			}
			return editorWindowInfo.windowId
		}

		val sourceView = godotFragment?.view
		val activityOptions = if (sourceView == null) {
			null
		} else {
			val startX = sourceView.width / 2
			val startY = sourceView.height / 2
			ActivityOptions.makeScaleUpAnimation(sourceView, startX, startY, 0, 0)
		}

		val newInstance = getNewGodotInstanceIntent(this, args, editorWindowInfo)
		newInstance.apply {
			putExtra(EXTRA_GAME_MENU_STATE, gameMenuState)
		}

		if (editorWindowInfo.windowClassName == javaClass.name) {
			Log.d(TAG, "Restarting ${editorWindowInfo.windowClassName} with parameters ${args.contentToString()}")
			triggerRebirth(activityOptions?.toBundle(), newInstance)
		} else {
			Log.d(TAG, "Starting ${editorWindowInfo.windowClassName} with parameters ${args.contentToString()}")
			newInstance.putExtra(EXTRA_NEW_LAUNCH, true)
				.putExtra(EditorMessageDispatcher.EXTRA_MSG_DISPATCHER_PAYLOAD, editorMessageDispatcher.getMessageDispatcherPayload())
			dispatchNewInstance(editorWindowInfo, newInstance, activityOptions)
		}
		return editorWindowInfo.windowId
	}

	protected open fun dispatchNewInstance(editorWindowInfo: EditorWindowInfo, newInstance: Intent, activityOptions: ActivityOptions?) {
		startActivity(newInstance, activityOptions?.toBundle())
	}

	override fun onGodotForceQuit(instance: Godot) {
		if (!isRunningInInstrumentationOrUserTestHarness()) {
			// For instrumented tests, we disable force-quitting to allow the tests to complete successfully, otherwise
			// they fail when the process crashes.
			super.onGodotForceQuit(instance)
		}
	}

	final override fun onGodotForceQuit(godotInstanceId: Int): Boolean {
		val editorWindowInfo = getEditorWindowInfoForInstanceId(godotInstanceId) ?: return super.onGodotForceQuit(godotInstanceId)

		if (editorWindowInfo.windowClassName == javaClass.name) {
			Log.d(TAG, "Force quitting ${editorWindowInfo.windowClassName}")
			ProcessPhoenix.forceQuit(this)
			return true
		}

		// Send an inter-process message to request the target editor window to force quit.
		if (editorMessageDispatcher.requestForceQuit(editorWindowInfo)) {
			return true
		}

		// Fallback to killing the target process.
		val processName = packageName + editorWindowInfo.processNameSuffix
		val activityManager = getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
		val runningProcesses = activityManager.runningAppProcesses
		for (runningProcess in runningProcesses) {
			if (runningProcess.processName == processName) {
				// Killing process directly
				Log.v(TAG, "Killing Godot process ${runningProcess.processName}")
				Process.killProcess(runningProcess.pid)
				return true
			}
		}

		return super.onGodotForceQuit(godotInstanceId)
	}

	// Get the screen's density scale
	private val isLargeScreen: Boolean
		// Get the minimum window size // Correspond to the EXPANDED window size class.
		get() {
			val metrics = WindowMetricsCalculator.getOrCreate().computeMaximumWindowMetrics(this)

			// Get the screen's density scale
			val scale = resources.displayMetrics.density

			// Get the minimum window size
			val minSize = min(metrics.bounds.width(), metrics.bounds.height()).toFloat()
			val minSizeDp = minSize / scale
			return minSizeDp >= 840f // Correspond to the EXPANDED window size class.
		}

	override fun setRequestedOrientation(requestedOrientation: Int) {
		if (!overrideOrientationRequest()) {
			super.setRequestedOrientation(requestedOrientation)
		}
	}

	/**
	 * The Godot Android Editor sets its own orientation via its AndroidManifest
	 */
	protected open fun overrideOrientationRequest() = isLargeScreen || godot?.isProjectManagerHint() == true || !changingOrientationAllowed

	protected open fun overrideVolumeButtons() = false

	/**
	 * Enable long press gestures for the Godot Android editor.
	 */
	protected open fun enableRightClickEmulation() =
		java.lang.Boolean.parseBoolean(GodotLib.getEditorSetting("interface/touchscreen/enable_long_press_as_right_click"))

	/**
	 * Enable haptic feedback on long-press right-click for the Godot Android editor.
	 */
	protected open fun enableHapticOnLongPress() =
		java.lang.Boolean.parseBoolean(GodotLib.getEditorSetting("interface/touchscreen/haptic_on_long_press"))

	/**
	 * Disable scroll deadzone for the Godot Android editor.
	 */
	protected open fun disableScrollDeadzone() = true

	/**
	 * Enable pan and scale gestures for the Godot Android editor.
	 */
	protected open fun enablePanAndScaleGestures() =
		java.lang.Boolean.parseBoolean(GodotLib.getEditorSetting("interface/touchscreen/enable_pan_and_scale_gestures"))

	override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
		super.onActivityResult(requestCode, resultCode, data)
		// Check if we got the MANAGE_EXTERNAL_STORAGE permission
		when (requestCode) {
			PermissionsUtil.REQUEST_MANAGE_EXTERNAL_STORAGE_REQ_CODE -> {
				if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && !Environment.isExternalStorageManager()) {
					Toast.makeText(
						this,
						R.string.denied_storage_permission_error_msg,
						Toast.LENGTH_LONG
					).show()
				}
			}

			PermissionsUtil.REQUEST_INSTALL_PACKAGES_REQ_CODE -> {
				if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && !packageManager.canRequestPackageInstalls()) {
					Toast.makeText(
						this,
						R.string.denied_install_packages_permission_error_msg,
						Toast.LENGTH_LONG
					).show()
				}
			}
		}
	}

	override fun onRequestPermissionsResult(
		requestCode: Int,
		permissions: Array<String>,
		grantResults: IntArray
	) {
		super.onRequestPermissionsResult(requestCode, permissions, grantResults)
		// Check if we got access to the necessary storage permissions
		if (requestCode == PermissionsUtil.REQUEST_ALL_PERMISSION_REQ_CODE) {
			if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) {
				var hasReadAccess = false
				var hasWriteAccess = false
				for (i in permissions.indices) {
					if (Manifest.permission.READ_EXTERNAL_STORAGE == permissions[i] && grantResults[i] == PackageManager.PERMISSION_GRANTED) {
						hasReadAccess = true
					}
					if (Manifest.permission.WRITE_EXTERNAL_STORAGE == permissions[i] && grantResults[i] == PackageManager.PERMISSION_GRANTED) {
						hasWriteAccess = true
					}
				}
				if (!hasReadAccess || !hasWriteAccess) {
					Toast.makeText(
						this,
						R.string.denied_storage_permission_error_msg,
						Toast.LENGTH_LONG
					).show()
				}
			}
		}
	}

	override fun signApk(
		inputPath: String,
		outputPath: String,
		keystorePath: String,
		keystoreUser: String,
		keystorePassword: String
	): Error {
		val godot = godot ?: return Error.ERR_UNCONFIGURED
		return signApk(godot.fileAccessHandler, inputPath, outputPath, keystorePath, keystoreUser, keystorePassword)
	}

	override fun verifyApk(apkPath: String): Error {
		val godot = godot ?: return Error.ERR_UNCONFIGURED
		return verifyApk(godot.fileAccessHandler, apkPath)
	}

	@CallSuper
	override fun supportsFeature(featureTag: String): Boolean {
		if (featureTag == "xr_editor") {
			return isNativeXRDevice(applicationContext)
		}

		if (featureTag == BuildConfig.FLAVOR) {
			return true
		}

        return super.supportsFeature(featureTag)
    }

	@CallSuper
	internal open fun onEditorConnected(editorId: Int) {
		Log.d(TAG, "Editor $editorId connected!")
		syncAppFunctionStates()
		when (editorId) {
			EMBEDDED_RUN_GAME_INFO.windowId,
			RUN_GAME_INFO_0.windowId,
			RUN_GAME_INFO_1.windowId -> {
				runOnUiThread {
					embeddedGameViewContainerWindow?.isVisible = false
				}
			}

			XR_RUN_GAME_INFO.windowId -> {
				runOnUiThread {
					updateEmbeddedGameView(gameRunning = true, gameEmbedded = false)
				}
			}
		}
	}

	@CallSuper
	internal open fun onEditorDisconnected(editorId: Int) {
		Log.d(TAG, "Editor $editorId disconnected!")
		syncAppFunctionStates()
	}

	private fun updateEmbeddedGameView(gameRunning: Boolean, gameEmbedded: Boolean) {
		if (gameRunning) {
			embeddedGameStateLabel?.apply {
				setText(R.string.running_game_not_embedded_message)
				setCompoundDrawablesRelativeWithIntrinsicBounds(0, 0, 0, 0)
				isClickable = false
			}
		} else {
			embeddedGameStateLabel?.apply{
				setText(R.string.embedded_game_not_running_message)
				setCompoundDrawablesRelativeWithIntrinsicBounds(0, 0, 0, R.drawable.play_48dp)
				isClickable = true
			}
		}

		gameMenuState.putBoolean(EXTRA_IS_GAME_EMBEDDED, gameEmbedded)
		gameMenuState.putBoolean(EXTRA_IS_GAME_RUNNING, gameRunning)
		gameMenuFragment?.refreshGameMenu(gameMenuState)
	}

	override fun onEditorWorkspaceSelected(workspace: String) {
		activeWorkspace = workspace

		if (workspace == GAME_WORKSPACE) {
			showEditorGameDock()
		}

		if (!isLargeScreen) {
			toggleEditorOrientation()
		}
	}

	final override fun showEditorGameDock() {
		if (shouldShowGameMenuBar()) {
			if (editorMessageDispatcher.bringEditorWindowToFront(EMBEDDED_RUN_GAME_INFO) ||
				editorMessageDispatcher.bringEditorWindowToFront(RUN_GAME_INFO_0) ||
				editorMessageDispatcher.bringEditorWindowToFront(RUN_GAME_INFO_1)) {
				return
			}

			val spatialContainerRunning =
				editorMessageDispatcher.hasEditorConnection(SPATIAL_CONTAINER_RUN_GAME_INFO_0) ||
					editorMessageDispatcher.hasEditorConnection(SPATIAL_CONTAINER_RUN_GAME_INFO_1)
			val xrGameRunning = editorMessageDispatcher.hasEditorConnection(XR_RUN_GAME_INFO)
			val gameRunning = spatialContainerRunning || xrGameRunning
			val gameEmbedMode = resolveGameEmbedModeIfNeeded(this, fetchGameEmbedMode())
			runOnUiThread {
				updateEmbeddedGameView(gameRunning, gameEmbedMode != GameEmbedMode.DISABLED)
				embeddedGameViewContainerWindow?.isVisible = true
			}
		}
	}

	override fun onDistractionFreeModeChanged(enabled: Boolean) {
		distractionFreeModeEnabled = enabled
		if (!isLargeScreen) {
			toggleEditorOrientation()
		}
	}

	private fun toggleEditorOrientation() {
		if (distractionFreeModeEnabled) {
			changingOrientationAllowed = true
			requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_SENSOR
		} else if (changingOrientationAllowed) {
			requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_USER_LANDSCAPE
			changingOrientationAllowed = false
		}
	}

	internal open fun bringSelfToFront() {
		runOnUiThread {
			Log.v(TAG, "Bringing self to front")
			val relaunchIntent = Intent(intent)
			// Don't restart.
			relaunchIntent.putExtra(EXTRA_NEW_LAUNCH, false)
			dispatchNewInstance(getEditorWindowInfo(), relaunchIntent, null)
		}
	}

	internal fun parseGameMenuAction(actionData: Bundle) {
		val action = actionData.getString(KEY_GAME_MENU_ACTION) ?: return
		when (action) {
			GAME_MENU_ACTION_SET_SUSPEND -> {
				val suspended = actionData.getBoolean(KEY_GAME_MENU_ACTION_PARAM1)
				suspendGame(suspended)
			}
			GAME_MENU_ACTION_NEXT_FRAME -> {
				dispatchNextFrame()
			}
			GAME_MENU_ACTION_SET_NODE_TYPE -> {
				val nodeType = actionData.getSerializable(KEY_GAME_MENU_ACTION_PARAM1) as GameMenuFragment.GameMenuListener.NodeType?
				if (nodeType != null) {
					selectRuntimeNode(nodeType)
				}
			}
			GAME_MENU_ACTION_SET_SELECTION_VISIBLE -> {
				val enabled = actionData.getBoolean(KEY_GAME_MENU_ACTION_PARAM1)
				toggleSelectionVisibility(enabled)
			}
			GAME_MENU_ACTION_SET_SELECTION_AVOID_LOCKED -> {
				val enabled = actionData.getBoolean(KEY_GAME_MENU_ACTION_PARAM1)
				toggleSelectionAvoidLocked(enabled)
			}
			GAME_MENU_ACTION_SET_SELECTION_PREFER_GROUP -> {
				val enabled = actionData.getBoolean(KEY_GAME_MENU_ACTION_PARAM1)
				toggleSelectionPreferGroup(enabled)
			}
			GAME_MENU_ACTION_SET_CAMERA_OVERRIDE -> {
				val enabled = actionData.getBoolean(KEY_GAME_MENU_ACTION_PARAM1)
				overrideCamera(enabled)
			}
			GAME_MENU_ACTION_SET_SELECT_MODE -> {
				val selectMode = actionData.getSerializable(KEY_GAME_MENU_ACTION_PARAM1) as GameMenuFragment.GameMenuListener.SelectMode?
				if (selectMode != null) {
					selectRuntimeNodeSelectMode(selectMode)
				}
			}
			GAME_MENU_ACTION_RESET_CAMERA_2D_POSITION -> {
				reset2DCamera()
			}
			GAME_MENU_ACTION_RESET_CAMERA_3D_POSITION -> {
				reset3DCamera()
			}
			GAME_MENU_ACTION_SET_CAMERA_MANIPULATE_MODE -> {
				val mode = actionData.getSerializable(KEY_GAME_MENU_ACTION_PARAM1) as? GameMenuFragment.GameMenuListener.CameraMode?
				if (mode != null) {
					manipulateCamera(mode)
				}
			}
			GAME_MENU_ACTION_EMBED_GAME_ON_PLAY -> {
				val embedded = actionData.getBoolean(KEY_GAME_MENU_ACTION_PARAM1)
				embedGameOnPlay(embedded)
			}
			GAME_MENU_ACTION_SET_DEBUG_MUTE_AUDIO -> {
				val enabled = actionData.getBoolean(KEY_GAME_MENU_ACTION_PARAM1)
				muteAudio(enabled)
			}
			GAME_MENU_ACTION_RESET_TIME_SCALE -> {
				resetTimeScale()
			}
			GAME_MENU_ACTION_SET_TIME_SCALE -> {
				val scale = actionData.getDouble(KEY_GAME_MENU_ACTION_PARAM1)
				setTimeScale(scale)
			}
		}
	}

	override fun suspendGame(suspended: Boolean) {
		gameMenuState.putBoolean(GAME_MENU_ACTION_SET_SUSPEND, suspended)
		godot?.runOnRenderThread {
			GameMenuUtils.setSuspend(suspended)
		}
	}

	override fun dispatchNextFrame() {
		godot?.runOnRenderThread {
			GameMenuUtils.nextFrame()
		}
	}

	override fun toggleSelectionVisibility(enabled: Boolean) {
		gameMenuState.putBoolean(GAME_MENU_ACTION_SET_SELECTION_VISIBLE, enabled)
		godot?.runOnRenderThread {
			GameMenuUtils.setSelectionVisible(enabled)
		}
	}

	override fun toggleSelectionAvoidLocked(enabled: Boolean) {
		gameMenuState.putBoolean(GAME_MENU_ACTION_SET_SELECTION_AVOID_LOCKED, enabled)
		godot?.runOnRenderThread {
			GameMenuUtils.setSelectionAvoidLocked(enabled)
		}
	}

	override fun toggleSelectionPreferGroup(enabled: Boolean) {
		gameMenuState.putBoolean(GAME_MENU_ACTION_SET_SELECTION_PREFER_GROUP, enabled)
		godot?.runOnRenderThread {
			GameMenuUtils.setSelectionPreferGroup(enabled)
		}
	}

	override fun overrideCamera(enabled: Boolean) {
		gameMenuState.putBoolean(GAME_MENU_ACTION_SET_CAMERA_OVERRIDE, enabled)
		godot?.runOnRenderThread {
			GameMenuUtils.setCameraOverride(enabled)
		}
	}

	override fun selectRuntimeNode(nodeType: GameMenuFragment.GameMenuListener.NodeType) {
		gameMenuState.putSerializable(GAME_MENU_ACTION_SET_NODE_TYPE, nodeType)
		godot?.runOnRenderThread {
			GameMenuUtils.setNodeType(nodeType.ordinal)
		}
	}

	override fun selectRuntimeNodeSelectMode(selectMode: GameMenuFragment.GameMenuListener.SelectMode) {
		gameMenuState.putSerializable(GAME_MENU_ACTION_SET_SELECT_MODE, selectMode)
		godot?.runOnRenderThread {
			GameMenuUtils.setSelectMode(selectMode.ordinal)
		}
	}

	override fun reset2DCamera() {
		godot?.runOnRenderThread {
			GameMenuUtils.resetCamera2DPosition()
		}
	}

	override fun reset3DCamera() {
		godot?.runOnRenderThread {
			GameMenuUtils.resetCamera3DPosition()
		}
	}

	override fun manipulateCamera(mode: GameMenuFragment.GameMenuListener.CameraMode) {
		gameMenuState.putSerializable(GAME_MENU_ACTION_SET_CAMERA_MANIPULATE_MODE, mode)
		godot?.runOnRenderThread {
			GameMenuUtils.setCameraManipulateMode(mode.ordinal)
		}
	}

	override fun muteAudio(enabled: Boolean) {
		gameMenuState.putBoolean(GAME_MENU_ACTION_SET_DEBUG_MUTE_AUDIO, enabled)
		godot?.runOnRenderThread {
			GameMenuUtils.setDebugMuteAudio(enabled)
		}
	}

	override fun resetTimeScale() {
		gameMenuState.putDouble(GAME_MENU_ACTION_SET_TIME_SCALE, 1.0)
		godot?.runOnRenderThread {
			GameMenuUtils.resetTimeScale()
		}
	}

	override fun setTimeScale(scale: Double) {
		gameMenuState.putDouble(GAME_MENU_ACTION_SET_TIME_SCALE, scale)
		godot?.runOnRenderThread {
			GameMenuUtils.setTimeScale(scale)
		}
	}

	override fun embedGameOnPlay(embedded: Boolean) {
		gameMenuState.putBoolean(GAME_MENU_ACTION_EMBED_GAME_ON_PLAY, embedded)
		godot?.runOnRenderThread {
			val gameEmbedMode = if (embedded) GameEmbedMode.ENABLED else GameEmbedMode.DISABLED
			GameMenuUtils.saveGameEmbedMode(gameEmbedMode)
		}
	}

	override fun isGameEmbeddingSupported() = !isNativeXRDevice(applicationContext)

	override fun getBuildProvider(): BuildProvider? {
		return gradleBuildProvider
	}
}
