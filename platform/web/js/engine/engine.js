/**
 * Forces the WebGL 2 Compatibility renderer, dropping earlier renderer arguments but keeping user args after `--`.
 * @ignore
 * @param {!Array<string>} args
 * @return {!Array<string>}
 */
function webgpuFallbackArgs(args) {
	const kept = [];
	for (let i = 0; i < args.length; i++) {
		if (args[i] === '--' || args[i] === '++') {
			kept.push.apply(kept, args.slice(i));
			break;
		}
		if (args[i] === '--rendering-driver' || args[i] === '--rendering-method') {
			i++;
		} else {
			kept.push(args[i]);
		}
	}
	return ['--rendering-driver', 'opengl3', '--rendering-method', 'gl_compatibility'].concat(kept);
}

/**
 * Projects exported for the Web expose the :js:class:`Engine` class to the JavaScript environment, that allows
 * fine control over the engine's start-up process.
 *
 * This API is built in an asynchronous manner and requires basic understanding
 * of `Promises <https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide/Using_promises>`__.
 *
 * @module Engine
 * @header Web export JavaScript reference
 */
const Engine = (function () {
	const webgpuUnavailableReason = ___GODOT_WEBGPU_UNAVAILABLE_REASON___;
	const doublePrecision = ___GODOT_DOUBLE_PRECISION___;
	const workerWebGPU = ___GODOT_THREADS_ENABLED && typeof Godot['prepareWorkerWebGPU'] === 'function';
	const preloader = new Preloader();

	let loadPromise = null;
	let loadPath = '';
	let initPromise = null;

	/**
	 * @classdesc The ``Engine`` class provides methods for loading and starting exported projects on the Web. For default export
	 * settings, this is already part of the exported HTML page. To understand practical use of the ``Engine`` class,
	 * see :ref:`Custom HTML page for Web export <doc_customizing_html5_shell>`.
	 *
	 * @description Create a new Engine instance with the given configuration.
	 *
	 * @global
	 * @constructor
	 * @param {?EngineConfig} initConfig The initial config for this instance.
	 */
	function Engine(initConfig) { // eslint-disable-line no-shadow
		this.config = new InternalConfig(initConfig);
		this.rtenv = null;
	}

	/**
	 * Load the engine from the specified base path.
	 *
	 * @export
	 * @param {string} basePath Base path of the engine to load.
	 * @param {number=} [size=0] The file size if known.
	 * @return {!Promise} A Promise that resolves once the engine is loaded.
	 *
	 * @function Engine.load
	 */
	Engine.load = function (basePath, size, compressedSuffix) {
		if (loadPromise == null) {
			loadPath = basePath;
			if (typeof performance !== 'undefined') {
				performance.mark('2dog:wasm-fetch');
			}
			loadPromise = preloader.loadPromise(`${loadPath}.wasm`, size, true, compressedSuffix || '');
			requestAnimationFrame(preloader.animateProgress);
		}
		return loadPromise;
	};

	/**
	 * Unload the engine to free memory.
	 *
	 * This method will be called automatically depending on the configuration. See :js:attr:`unloadAfterInit`.
	 *
	 * @export
	 * @function Engine.unload
	 */
	Engine.unload = function () {
		loadPromise = null;
	};

	function selectArgsDriver(config) {
		const args = config.args;
		for (let i = 0; i + 1 < args.length; i++) {
			if (args[i] === '--' || args[i] === '++') {
				break;
			}
			if (args[i] === '--rendering-driver') {
				config.renderingDriver = args[++i];
			}
		}
	}

	/**
	 * Safe Engine constructor, creates a new prototype for every new instance to avoid prototype pollution.
	 * @ignore
	 * @constructor
	 */
	function SafeEngine(initConfig) {
		let webgpuFallback = false;
		const proto = /** @lends Engine.prototype */ {
			/**
			 * Initialize the engine instance. Optionally, pass the base path to the engine to load it,
			 * if it hasn't been loaded yet. See :js:meth:`Engine.load`.
			 *
			 * @export
			 * @param {string=} basePath Base path of the engine to load.
			 * @return {!Promise} A Promise that resolves once the engine is loaded and initialized.
			 */
			init: function (basePath) {
				if (initPromise) {
					return initPromise;
				}
				selectArgsDriver(this.config);
				if (this.config.renderingDriver === 'webgpu' && webgpuUnavailableReason) {
					return Promise.reject(new Error(webgpuUnavailableReason));
				}
				if (loadPromise == null) {
					if (!basePath) {
						initPromise = Promise.reject(new Error('A base path must be provided when calling `init` and the engine is not loaded.'));
						return initPromise;
					}
					Engine.load(basePath, this.config.fileSizes[`${basePath}.wasm`], this.config.precompressedSuffix);
				}
				const me = this;
				function doInit(promise) {
					// Care! Promise chaining is bogus with old emscripten versions.
					// This caused a regression with the Mono build (which uses an older emscripten version).
					// Make sure to test that when refactoring.
					return new Promise(function (resolve, reject) {
						promise.then(function (response) {
							const cloned = new Response(response.clone().body, { 'headers': [['content-type', 'application/wasm']] });
							Godot(me.config.getModuleConfig(loadPath, cloned)).then(function (module) {
								if (typeof performance !== 'undefined') {
									performance.mark('2dog:runtime-created');
								}
								const paths = me.config.persistentPaths;
								module['initFS'](paths).then(function (err) {
									if (typeof performance !== 'undefined') {
										performance.mark('2dog:fs-ready');
									}
									me.rtenv = module;
									if (me.config.unloadAfterInit) {
										Engine.unload();
									}
									resolve();
								});
							});
						});
					});
				}
				preloader.setProgressFunc(this.config.onProgress);
				if (me.config.renderingDriver === 'webgpu' && !me.config.preinitializedWebGPUDevice && !workerWebGPU) {
					initPromise = Engine.requestWebGPUDevice().then(function (device) {
						me.config.preinitializedWebGPUDevice = device;
						return doInit(loadPromise);
					}, function (err) {
						console.warn('WebGPU device unavailable; falling back to WebGL 2 Compatibility.', err); // eslint-disable-line no-console
						webgpuFallback = true;
						me.config.renderingDriver = 'opengl3';
						return doInit(loadPromise);
					});
				} else {
					initPromise = doInit(loadPromise);
				}
				return initPromise;
			},

			/**
			 * Load a file so it is available in the instance's file system once it runs. Must be called **before** starting the
			 * instance.
			 *
			 * If not provided, the ``path`` is derived from the URL of the loaded file.
			 *
			 * @param {string|!ArrayBuffer} file The file to preload.
			 *
			 * If a ``string`` the file will be loaded from that path.
			 *
			 * If an ``ArrayBuffer`` or a view on one, the buffer will used as the content of the file.
			 *
			 * @export
			 * @param {string=} path Path by which the file will be accessible. Required, if ``file`` is not a string.
			 * @return {!Promise} A Promise that resolves once the file is loaded.
			 */
			preloadFile: function (file, path) {
				const size = typeof (file) == 'string' ? this.config.fileSizes[file] : 0;
				return preloader.preload(file, path, size, this.config.precompressedSuffix);
			},

			/**
			 * Start the engine instance using the given override configuration (if any).
			 * :js:meth:`startGame <Engine.prototype.startGame>` can be used in typical cases instead.
			 *
			 * This will initialize the instance if it is not initialized. For manual initialization, see :js:meth:`init <Engine.prototype.init>`.
			 * The engine must be loaded beforehand.
			 *
			 * Fails if a canvas cannot be found on the page, or not specified in the configuration.
			 *
			 * @export
			 * @param {?EngineConfig} override An optional configuration override.
			 * @return {!Promise} A Promise that resolves once the engine started.
			 */
			start: function (override) {
				this.config.update(override);
				const me = this;
				let releaseWorkerWebGPU;
				return me.init().then(async function () {
					if (!me.rtenv) {
						return Promise.reject(new Error('The engine must be initialized before it can be started'));
					}
					selectArgsDriver(me.config);
					// 2dog: the device must exist before the runtime is created, so a late override cannot add one.
					if (me.config.renderingDriver === 'webgpu' && !workerWebGPU && !webgpuFallback && !me.config.preinitializedWebGPUDevice) {
						return Promise.reject(new Error('WebGPU must be selected before init; set renderingDriver in the Engine constructor.'));
					}
					const config = me.config.getGodotConfig(function () {
						releaseWorkerWebGPU?.();
						me.rtenv = null;
					});
					if (workerWebGPU && me.config.renderingDriver === 'webgpu' && !me.config.preinitializedWebGPUDevice) {
						try {
							releaseWorkerWebGPU = await Godot['prepareWorkerWebGPU'](me.rtenv, config['canvas']);
						} catch (err) {
							if (me.rtenv['godotWebGPUSize']) {
								throw err;
							}
							console.warn('WebGPU device unavailable; falling back to WebGL 2 Compatibility.', err); // eslint-disable-line no-console
							me.config.renderingDriver = 'opengl3';
							// eslint-disable-next-line require-atomic-updates
							webgpuFallback = true;
						}
					}
					if (webgpuFallback) {
						// Apply after start overrides too (e.g. the separate init/preload/start path).
						me.config.args = webgpuFallbackArgs(me.config.args);
					}
					// Godot configuration.
					me.rtenv['initConfig'](config);

					// Preload GDExtension libraries.
					if (me.config.gdextensionLibs.length > 0 && !me.rtenv['loadDynamicLibrary']) {
						return Promise.reject(new Error('GDExtension libraries are not supported by this engine version. '
							+ 'Enable "Extensions Support" for your export preset and/or build your custom template with "dlink_enabled=yes".'));
					}
					return new Promise(function (resolve, reject) {
						for (const file of preloader.preloadedFiles) {
							me.rtenv['copyToFS'](file.path, file.buffer);
						}
						preloader.preloadedFiles.length = 0; // Clear memory

						// 2dog: support custom asynchronous callMain implementations.
						if (typeof performance !== 'undefined') {
							performance.mark('2dog:call-main');
						}
						Promise.resolve().then(function () {
							return me.rtenv['callMain'](me.config.args);
						}).then(function () {
							initPromise = null;
							me.installServiceWorker();
							resolve();
						}, function (err) {
							initPromise = null;
							reject(err);
						});
					});
				}).catch(function (err) {
					releaseWorkerWebGPU?.();
					throw err;
				});
			},

			/**
			 * Start the game instance using the given configuration override (if any).
			 *
			 * This will initialize the instance if it is not initialized. For manual initialization, see :js:meth:`init <Engine.prototype.init>`.
			 *
			 * This will load the engine if it is not loaded, and preload the main pck.
			 *
			 * This method expects the initial config (or the override) to have both the :js:attr:`executable` and :js:attr:`mainPack`
			 * properties set (normally done by the editor during export).
			 *
			 * @export
			 * @param {?EngineConfig} override An optional configuration override.
			 * @return {!Promise} A Promise that resolves once the game started.
			 */
			startGame: function (override) {
				this.config.update(override);
				// Add main-pack argument.
				const exe = this.config.executable;
				const pack = this.config.mainPack || `${exe}.pck`;
				this.config.args = ['--main-pack', pack].concat(this.config.args);
				// Start and init with execName as loadPath if not inited.
				const me = this;

				return Promise.all([
					me.init(exe),
					me.preloadFile(pack, pack),
				]).then(function () {
					return me.start.apply(me);
				});
			},

			/**
			 * Create a file at the specified ``path`` with the passed as ``buffer`` in the instance's file system.
			 *
			 * @export
			 * @param {string} path The location where the file will be created.
			 * @param {!ArrayBuffer} buffer The content of the file.
			 */
			copyToFS: function (path, buffer) {
				if (this.rtenv == null) {
					throw new Error('Engine must be inited before copying files');
				}
				this.rtenv['copyToFS'](path, buffer);
			},

			/**
			 * Request that the current instance quit.
			 *
			 * This is akin the user pressing the close button in the window manager, and will
			 * have no effect if the engine has crashed, or is stuck in a loop.
			 *
			 * @export
			 */
			requestQuit: function () {
				if (this.rtenv) {
					this.rtenv['request_quit']();
				}
			},

			/**
			 * Forcibly exit the current instance.
			 *
			 * This is akin to terminating the process on a regular OS, and *may* be able to terminate
			 * the engine and free resources even if the engine has crashed, or is stuck in a loop.
			 *
			 * @export
			 */
			forceQuit: function () {
				if (this.rtenv) {
					this.rtenv['force_quit']();
				}
			},

			/**
			 * Editor-Only.
			 *
			 * Adds a new EditorDebuggerSession connected via the given port.
			 *
			 * @export
			 * @param {!MessagePort} port The port used for the debugger session.
			 */
			addDebuggerSession: function (port) {
				if (this.rtenv) {
					this.rtenv['add_debugger_session'](port);
				}
			},

			/**
			 * Install the progressive-web app service worker.
			 *
			 * @export
			 * @return {!Promise} The service worker registration promise.
			 */
			installServiceWorker: function () {
				if (this.config.serviceWorker && 'serviceWorker' in navigator) {
					try {
						return navigator.serviceWorker.register(this.config.serviceWorker);
					} catch (e) {
						return Promise.reject(e);
					}
				}
				return Promise.resolve();
			},

			/**
			 * Get [JsExport] methods.
			 *
			 * @export
			 * @returns {Promise} The exports promise.
			 */
			getDotnetExports: function () {
				if (this.rtenv && this.rtenv['getGodotSharpExports']) {
					return this.rtenv['getGodotSharpExports']();
				}
				return Promise.resolve();
			},
		};

		Engine.prototype = proto;
		return new Engine(initConfig);
	}

	/**
	 * Request a WebGPU device from the browser. Returns a Promise that resolves
	 * to a ``GPUDevice``, or rejects if WebGPU is not available.
	 *
	 * This is called automatically by :js:meth:`startGame <Engine.prototype.startGame>`
	 * when ``renderingDriver`` is ``'webgpu'``.
	 *
	 * @param {Object=} adapterOptions Optional ``GPURequestAdapterOptions``.
	 * @param {Object=} deviceDescriptor Optional ``GPUDeviceDescriptor``.
	 * @returns {Promise<GPUDevice>} A promise resolving to the GPU device.
	 *
	 * @function Engine.requestWebGPUDevice
	 */
	Engine.requestWebGPUDevice = function (adapterOptions, deviceDescriptor) {
		if (webgpuUnavailableReason) {
			return Promise.reject(new Error(webgpuUnavailableReason));
		}
		return godotRequestWebGPUDevice(adapterOptions, deviceDescriptor, doublePrecision);
	};

	// Closure compiler exported static methods.
	SafeEngine['load'] = Engine.load;
	SafeEngine['unload'] = Engine.unload;
	SafeEngine['requestWebGPUDevice'] = Engine.requestWebGPUDevice;

	// Feature-detection utilities.
	SafeEngine['isWebGLAvailable'] = Features.isWebGLAvailable;
	SafeEngine['isFetchAvailable'] = Features.isFetchAvailable;
	SafeEngine['isSecureContext'] = Features.isSecureContext;
	SafeEngine['isCrossOriginIsolated'] = Features.isCrossOriginIsolated;
	SafeEngine['isSharedArrayBufferAvailable'] = Features.isSharedArrayBufferAvailable;
	SafeEngine['isAudioWorkletAvailable'] = Features.isAudioWorkletAvailable;
	SafeEngine['getMissingFeatures'] = Features.getMissingFeatures;

	// 2dog: this engine dispatches a '2dog:frame' event on the window for each of its first complete frames.
	SafeEngine['reportsFrames'] = true;

	return SafeEngine;
}());
if (typeof window !== 'undefined') {
	window['Engine'] = Engine;
}
