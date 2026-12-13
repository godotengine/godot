/**************************************************************************/
/*  library_godot_camera.js                                               */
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

/**
 * @typedef {{
 *   deviceId: string
 *   label: string
 * }} CameraInfo
 *
 * @typedef {{
 *   context: number
 *   operationGeneration: number
 *   frameCallback: Function
 *   eventCallback: Function
 *   video: HTMLVideoElement|null
 *   canvas: HTMLCanvasElement|null
 *   canvasContext: CanvasRenderingContext2D|null
 *   stream: MediaStream|null
 *   animationFrameId: number|null
 *   permissionListener: Function|null
 *   permissionStatus: PermissionStatus|null
 *   trackProcessor: MediaStreamTrackProcessor|null
 *   frameReader: ReadableStreamDefaultReader|null
 *   useWebCodecs: boolean
 * }} CameraResource
 */

const GodotCamera = {
	$GodotCamera__deps: ['$GodotRuntime', '$GodotConfig', '$GodotOS'],
	$GodotCamera__postset: 'GodotOS.atexit(function(resolve, reject) { GodotCamera.cleanup(); resolve(); });',
	$GodotCamera: {
		/**
		 * Map to manage resources for each camera.
		 * @type {Map<string, CameraResource>}
		 */
		cameras: new Map(),

		/**
		 * Serialize opens so a busy device can be retried without blocking stops.
		 * @type {Promise<void>}
		 */
		opQueue: Promise.resolve(),

		/**
		 * Cancellation generation for each context pointer (C++ CameraFeedWeb*).
		 * An operation captures the current generation when it starts and is
		 * canceled only when abort() advances that generation. Future operations
		 * using the same context are therefore not canceled by an earlier stop.
		 * @type {Map<number, number>}
		 */
		contextGenerations: new Map(),

		/**
		 * Pixel format codes passed to the C callback.
		 * Must match the values used in modules/camera/camera_web.cpp.
		 */
		FORMAT_CODE_RGBA: 0,
		FORMAT_CODE_NV12: 1,
		FORMAT_CODE_I420: 2,

		/**
		 * Builds the VideoFrame.copyTo options for a given source format.
		 * Preserves 4:2:0 YUV sources (NV12, I420, I420A) as planar data so the
		 * C++ side can feed them to set_ycbcr_images without a color conversion.
		 * Other formats fall through to RGBA and rely on the browser to convert.
		 * @param {string} srcFormat VideoFrame.format ('NV12', 'I420', 'I420A', 'RGBA', ...)
		 * @param {{x:number,y:number,width:number,height:number}} rect
		 * @returns {{totalSize:number,options:Object,formatCode:number}}
		 */
		getCopyToOptions: function (srcFormat, rect) {
			const width = rect.width;
			const height = rect.height;
			// Round chroma dimensions up for odd sizes.
			const chromaWidth = (width + 1) >> 1;
			const chromaHeight = (height + 1) >> 1;
			const ySize = width * height;
			const chromaSize = chromaWidth * chromaHeight;

			if (srcFormat === 'NV12') {
				// Chrome rejects an explicit YUV `format`; omit it to copy the
				// native NV12 planes (Y + interleaved Cb/Cr).
				const uvStride = chromaWidth * 2;
				return {
					totalSize: ySize + uvStride * chromaHeight,
					options: {
						rect: rect,
						layout: [
							{ offset: 0, stride: width },
							{ offset: ySize, stride: uvStride },
						],
					},
					formatCode: GodotCamera.FORMAT_CODE_NV12,
				};
			}

			if (srcFormat === 'I420' || srcFormat === 'I420A') {
				// Y + U/V planes. I420A's trailing alpha plane is included for
				// copyTo (one layout entry per plane) but ignored downstream.
				const layout = [
					{ offset: 0, stride: width },
					{ offset: ySize, stride: chromaWidth },
					{ offset: ySize + chromaSize, stride: chromaWidth },
				];
				let totalSize = ySize + chromaSize * 2;
				if (srcFormat === 'I420A') {
					layout.push({ offset: totalSize, stride: width });
					totalSize += ySize;
				}
				return {
					totalSize: totalSize,
					options: {
						rect: rect,
						layout: layout,
					},
					formatCode: GodotCamera.FORMAT_CODE_I420,
				};
			}

			return {
				totalSize: width * height * 4,
				options: {
					rect: rect,
					layout: [{ offset: 0, stride: width * 4 }],
					format: 'RGBA',
				},
				formatCode: GodotCamera.FORMAT_CODE_RGBA,
			};
		},

		/**
		 * Gets the visible pixel rectangle to copy from a VideoFrame.
		 * @param {VideoFrame} videoFrame
		 * @returns {{x:number,y:number,width:number,height:number}}
		 */
		getVisibleFrameRect: function (videoFrame) {
			const rect = videoFrame.visibleRect;
			if (rect) {
				return {
					x: rect.x,
					y: rect.y,
					width: rect.width,
					height: rect.height,
				};
			}
			return {
				x: 0,
				y: 0,
				width: videoFrame.displayWidth,
				height: videoFrame.displayHeight,
			};
		},

		/**
		 * Cached Wasm heap pointer for frame data copy.
		 * Avoids per-frame malloc/free overhead and fragmentation.
		 * @type {number}
		 */
		_cachedDataPtr: 0,

		/**
		 * Size of the cached Wasm heap buffer.
		 * @type {number}
		 */
		_cachedDataSize: 0,

		/**
		 * Copies pixel data into the cached Wasm heap buffer, reallocating if the size changed.
		 * @param {Uint8Array} p_data - Pixel data to copy.
		 */
		_heapCopyPixelData(p_data) {
			if (GodotCamera._cachedDataSize !== p_data.length) {
				if (GodotCamera._cachedDataPtr) {
					GodotRuntime.free(GodotCamera._cachedDataPtr);
				}
				GodotCamera._cachedDataPtr = GodotRuntime.malloc(p_data.length);
				GodotCamera._cachedDataSize = p_data.length;
			}
			GodotRuntime.heapCopy(HEAPU8, p_data, GodotCamera._cachedDataPtr);
		},

		/**
		 * Common native camera resolutions, grouped by aspect ratio, checked
		 * against active camera capabilities.
		 */
		commonResolutions: [
			// 16:9
			{ width: 640, height: 360 }, // nHD (16:9)
			{ width: 848, height: 480 }, // FWVGA (16:9)
			{ width: 1280, height: 720 }, // HD 720p (16:9)
			{ width: 1920, height: 1080 }, // Full HD 1080p (16:9)
			{ width: 3840, height: 2160 }, // 4K UHD 2160p (16:9)
			// 16:10
			{ width: 1280, height: 800 }, // WXGA (16:10)
			{ width: 1920, height: 1200 }, // WUXGA (16:10)
			// 4:3
			{ width: 320, height: 240 }, // QVGA (4:3)
			{ width: 640, height: 480 }, // VGA (4:3)
			{ width: 800, height: 600 }, // SVGA (4:3)
			{ width: 1280, height: 960 }, // 960p (4:3)
			{ width: 1600, height: 1200 }, // UXGA (4:3)
			{ width: 2048, height: 1536 }, // QXGA (4:3)
			// max size
			{ width: 99999, height: 99999 },
		],

		/**
		 * Gets supported formats based on active track capabilities.
		 * @param {Object} capabilities MediaTrackCapabilities object
		 * @returns {Array<{width:number,height:number,frameRate:number}>} Supported resolutions with frame rate
		 */
		getSupportedFormats: function (capabilities) {
			const widthRange = capabilities.width || {};
			const heightRange = capabilities.height || {};
			const frameRateRange = capabilities.frameRate || {};
			const maxWidth = widthRange.max || 0;
			const maxHeight = heightRange.max || 0;
			const minWidth = widthRange.min || 1;
			const minHeight = heightRange.min || 1;
			const maxFrameRate = Math.round(frameRateRange.max || 0);

			if (maxWidth <= 0 || maxHeight <= 0) {
				return [];
			}

			return GodotCamera.commonResolutions
				.filter((res) => res.width >= minWidth
					&& res.width <= maxWidth
					&& res.height >= minHeight
					&& res.height <= maxHeight)
				.map((res) => ({
					width: res.width,
					height: res.height,
					frameRate: maxFrameRate,
				}))
				.sort((a, b) => {
					const areaA = a.width * a.height;
					const areaB = b.width * b.height;
					if (areaA !== areaB) {
						return areaA - areaB;
					}
					return a.width - b.width;
				});
		},

		/**
		 * Checks if WebCodecs API is supported for camera capture.
		 * @returns {boolean} True if MediaStreamTrackProcessor and VideoFrame are available
		 */
		isWebCodecsSupported: function () {
			return 'MediaStreamTrackProcessor' in window && 'VideoFrame' in window;
		},

		/**
		 * Awaits a promise with a timeout.
		 * @param {Promise<*>} promise Promise to await
		 * @param {number} timeoutMs Timeout in milliseconds
		 * @param {string} timeoutMessage Error message on timeout
		 * @returns {Promise<*>}
		 */
		waitWithTimeout: function (promise, timeoutMs, timeoutMessage) {
			let timeoutId = null;
			const timeoutPromise = new Promise((_, reject) => {
				timeoutId = setTimeout(() => {
					reject(new Error(timeoutMessage));
				}, timeoutMs);
			});
			return Promise.race([promise, timeoutPromise]).finally(() => {
				if (timeoutId !== null) {
					clearTimeout(timeoutId);
				}
			});
		},

		/**
		 * Opens a camera stream with a timeout and stops late streams after timeout.
		 * @param {Object} constraints getUserMedia constraints
		 * @param {number} timeoutMs Timeout in milliseconds
		 * @param {string} timeoutMessage Error message on timeout
		 * @returns {Promise<MediaStream>}
		 */
		getUserMediaWithTimeout: function (constraints, timeoutMs, timeoutMessage) {
			const streamPromise = navigator.mediaDevices.getUserMedia(constraints);
			return GodotCamera.waitWithTimeout(streamPromise, timeoutMs, timeoutMessage).catch((error) => {
				streamPromise.then((stream) => {
					GodotCamera.stopStream(stream);
				}, () => {});
				throw error;
			});
		},

		/**
		 * Opens a camera with retry on transient "device busy" errors, used when
		 * switching cameras: opening one camera right after stopping another can
		 * fail while the previous device is still being released (Android).
		 *
		 * Rationale (from Gecko/libwebrtc), which dictates the error handling:
		 * - A failed open is bounded, not infinite. libwebrtc's CameraCapturer
		 *   retries the open MAX_OPEN_CAMERA_ATTEMPTS=3 times, OPEN_CAMERA_DELAY_MS
		 *   =500ms apart, each guarded by OPEN_CAMERA_TIMEOUT=10000ms, then reports
		 *   failure. Gecko surfaces that to JS as an AbortError ("Starting video
		 *   failed", MediaManager.cpp). Worst case is ~11s.
		 * - So timeoutMs must exceed ~11s: getUserMedia then rejects cleanly with
		 *   that AbortError. A shorter race timeout would fire first and leave the
		 *   underlying request pending on Gecko's single, serialized VideoCapture
		 *   thread; retrying then just queues a second open behind the first and
		 *   makes the contention worse.
		 * - Hence we retry only on cleanly-thrown busy errors (AbortError /
		 *   NotReadableError), never on the race timeout.
		 * @param {Object} constraints getUserMedia constraints
		 * @param {number} attempts Maximum number of attempts
		 * @param {number} timeoutMs Per-attempt timeout (must exceed ~11s; see above)
		 * @param {string} timeoutMessage Error message on timeout
		 * @param {Function} isActive Checks whether this startup still owns the device.
		 * @returns {Promise<MediaStream|null>}
		 */
		getUserMediaWithRetry: async function (constraints, attempts, timeoutMs, timeoutMessage, isActive) {
			let lastError = null;
			for (let i = 0; i < attempts; i++) {
				if (!isActive()) {
					return null;
				}
				try {
					// eslint-disable-next-line no-await-in-loop
					return await GodotCamera.getUserMediaWithTimeout(constraints, timeoutMs, timeoutMessage);
				} catch (error) {
					lastError = error;
					const name = error ? error.name : null;
					if ((name !== 'NotReadableError' && name !== 'AbortError') || i === attempts - 1) {
						throw error;
					}
					// Back off to give the previous camera time to finish releasing.
					// eslint-disable-next-line no-await-in-loop
					await new Promise((resolve) => {
						setTimeout(resolve, 300 * (i + 1));
					});
				}
			}
			throw lastError;
		},

		/**
		 * Serializes camera startup operations.
		 * @param {Function} fn Async function to run exclusively
		 * @returns {Promise<*>}
		 */
		runExclusive: function (fn) {
			if (!GodotCamera.opQueue || typeof GodotCamera.opQueue.then !== 'function') {
				GodotCamera.opQueue = Promise.resolve();
			}
			const next = GodotCamera.opQueue.then(() => fn());
			// Prevent a rejection from permanently blocking the queue.
			GodotCamera.opQueue = next.catch(() => {});
			return next;
		},

		/**
		 * Returns the current cancellation generation for a context.
		 * @param {number} context C++ CameraFeedWeb* context
		 * @returns {number} Current generation
		 */
		getContextGeneration: function (context) {
			return GodotCamera.contextGenerations.get(context) || 0;
		},

		/**
		 * Checks whether an operation was canceled after it started.
		 * @param {number} context C++ CameraFeedWeb* context
		 * @param {number} generation Generation captured at operation start
		 * @returns {boolean} True when the operation is stale
		 */
		isContextCanceled: function (context, generation) {
			return GodotCamera.getContextGeneration(context) !== generation;
		},

		/**
		 * Stops all tracks in a stream.
		 * @param {MediaStream|null} stream Stream to stop
		 * @returns {boolean} True if a stream was stopped
		 */
		stopStream: function (stream) {
			if (!stream) {
				return false;
			}
			stream.getTracks().forEach((track) => track.stop());
			return true;
		},

		/**
		 * Release tracks immediately, even if another camera is waiting for permission.
		 * @param {string|undefined} deviceId Device to stop, or undefined for all
		 */
		_stopInternal: function (deviceId) {
			const cameras = GodotCamera.cameras;
			if (deviceId && cameras.has(deviceId)) {
				const camera = cameras.get(deviceId);
				if (camera) {
					GodotCamera.cleanupCamera(camera);
				}
				cameras.delete(deviceId);
			} else if (!deviceId) {
				cameras.forEach((camera) => {
					if (camera) {
						GodotCamera.cleanupCamera(camera);
					}
				});
				cameras.clear();
			}
		},

		/**
		 * Cleanup all camera resources.
		 * @returns {void}
		 */
		cleanup: function () {
			GodotCamera.stopMonitoring();
			GodotCamera._stopInternal();

			// Free cached Wasm heap buffer.
			if (this._cachedDataPtr) {
				GodotRuntime.free(this._cachedDataPtr);
				this._cachedDataPtr = 0;
				this._cachedDataSize = 0;
			}
		},

		/**
		 * Sends a JSON result to the callback function.
		 * @param {Function} callback Callback function pointer
		 * @param {number} callbackPtr Context value to pass to callback
		 * @param {number} context Context value to pass to callback
		 * @param {Object} result Result object to stringify
		 * @returns {void}
		 */
		sendCamerasCallbackResult: function (callback, callbackPtr, context, result) {
			const jsonStr = JSON.stringify(result);
			const strPtr = GodotRuntime.allocString(jsonStr);
			try {
				callback(context, callbackPtr, strPtr);
			} finally {
				GodotRuntime.free(strPtr);
			}
		},

		// Keep these values in sync with GodotCameraEvent.
		EVENT_FORMATS: 0,
		EVENT_ERROR: 1,
		EVENT_PERMISSION_REVOKED: 2,
		EVENT_ENDED: 3,

		sendEvent: function (callback, context, event, payload) {
			const ptr = payload === null ? 0 : GodotRuntime.allocString(payload);
			try {
				callback(context, event, ptr);
			} finally {
				if (ptr) {
					GodotRuntime.free(ptr);
				}
			}
		},

		/**
		 * Converts facingMode string to numeric value.
		 * @param {MediaStream|null} stream Media stream to get facing mode from
		 * @returns {number} 0=unknown, 1=user/front, 2=environment/back
		 */
		getFacingMode: function (stream) {
			if (!stream) {
				return 0;
			}
			const [videoTrack] = stream.getVideoTracks();
			if (!videoTrack) {
				return 0;
			}
			const settings = videoTrack.getSettings();
			switch (settings.facingMode) {
			case 'user':
				return 1; // Front camera
			case 'environment':
				return 2; // Back camera
			default:
				return 0; // Unknown
			}
		},

		/**
		 * Gets the active format metadata from an active stream track.
		 * @param {MediaStreamTrack} videoTrack Active video track
		 * @param {number} facingMode Numeric facing mode
		 * @returns {{formats:Array<{width:number,height:number,frameRate:number}>,current:{width:number,height:number,frameRate:number,facingMode:number}}}
		 */
		getActiveFormats: function (videoTrack, facingMode) {
			const settings = videoTrack.getSettings ? videoTrack.getSettings() : {};
			const capabilities = videoTrack.getCapabilities ? videoTrack.getCapabilities() : {};
			const current = {
				width: settings.width || 0,
				height: settings.height || 0,
				frameRate: Math.round(settings.frameRate || 0),
				facingMode,
			};
			const formats = GodotCamera.getSupportedFormats(capabilities);
			const hasCurrentFormat = formats.some((format) => (format.width === current.width && format.height === current.height)
				|| (format.width === current.height && format.height === current.width));
			if (!hasCurrentFormat && current.width > 0 && current.height > 0) {
				formats.push({
					width: current.width,
					height: current.height,
					frameRate: current.frameRate,
				});
			}

			return {
				formats,
				current,
			};
		},

		/**
		 * Checks whether an async startup path still owns the active camera resource.
		 * @param {string} cameraId Camera identifier
		 * @param {CameraResource} camera Camera resource captured before awaiting
		 * @returns {boolean} True if the resource is still current
		 */
		isCurrentCamera: function (cameraId, camera) {
			return GodotCamera.cameras.get(cameraId) === camera;
		},

		/**
		 * Creates an empty camera resource.
		 * @returns {CameraResource} Camera resource
		 */
		createCameraResource: function (context, operationGeneration, frameCallback, eventCallback) {
			return {
				context,
				operationGeneration,
				frameCallback,
				eventCallback,
				video: null,
				canvas: null,
				canvasContext: null,
				stream: null,
				animationFrameId: null,
				permissionListener: null,
				permissionStatus: null,
				trackProcessor: null,
				frameReader: null,
				useWebCodecs: false,
				facingMode: 0,
			};
		},

		/**
		 * Creates the hidden video element used by the Canvas 2D fallback.
		 * @returns {HTMLVideoElement} Video element
		 */
		createVideoElement: function () {
			const video = document.createElement('video');
			video.style.display = 'none';
			video.autoplay = true;
			video.playsInline = true;
			video.muted = true;
			document.body.appendChild(video);
			return video;
		},

		/**
		 * Creates getUserMedia constraints for a camera request.
		 * @param {string|null} deviceId Camera device ID
		 * @param {number} width Desired width
		 * @param {number} height Desired height
		 * @returns {MediaStreamConstraints} Media constraints
		 */
		createConstraints: function (deviceId, width, height) {
			return {
				video: {
					deviceId: deviceId ? { exact: deviceId } : undefined,
					width: width > 0 ? { exact: width } : undefined,
					height: height > 0 ? { exact: height } : undefined,
					// Prefer a native sensor mode over a cropped/downscaled frame.
					resizeMode: { ideal: 'none' },
				},
			};
		},

		/**
		 * Discards a camera resource created by a failed or canceled start.
		 * @param {string} cameraId Camera identifier
		 * @param {CameraResource} camera Camera resource
		 */
		discardCamera: function (cameraId, camera) {
			GodotCamera.cleanupCamera(camera);
			if (GodotCamera.isCurrentCamera(cameraId, camera)) {
				GodotCamera.cameras.delete(cameraId);
			}
		},

		/**
		 * Opens a camera and starts frame capture for both regular activation and
		 * feed switching.
		 * @param {Object} request Camera start request
		 * @returns {Promise<CameraResource|null>} Camera resource, or null if canceled
		 */
		startCamera: async function (request) {
			const {
				context,
				operationGeneration,
				deviceId,
				width,
				height,
				separateYuv,
				frameCallback,
				eventCallback,
				timeoutMessage,
				playTimeoutMessage,
				attempts = 2,
			} = request;
			const cameraId = deviceId || 'default';
			const cameras = GodotCamera.cameras;
			let camera = cameras.get(cameraId);
			if (!camera) {
				camera = GodotCamera.createCameraResource(context, operationGeneration, frameCallback, eventCallback);
				cameras.set(cameraId, camera);
			}

			if (camera.stream) {
				return camera;
			}

			try {
				camera.video = GodotCamera.createVideoElement();
				const stream = await GodotCamera.getUserMediaWithRetry(
					GodotCamera.createConstraints(deviceId, width, height),
					attempts,
					12000,
					timeoutMessage,
					() => GodotCamera.isCaptureActive(cameraId, camera)
				);
				if (!stream || !GodotCamera.isCaptureActive(cameraId, camera)) {
					GodotCamera.stopStream(stream);
					GodotCamera.discardCamera(cameraId, camera);
					return null;
				}
				camera.stream = stream;

				const [videoTrack] = stream.getVideoTracks();
				videoTrack.addEventListener('ended', () => {
					GodotCamera.notifyEnded(cameraId, camera);
				});

				let permissionStatus;
				if (navigator.permissions && navigator.permissions.query) {
					try {
						permissionStatus = await navigator.permissions.query({ name: 'camera' });
					} catch (e) {
						// Camera permission queries are not supported by all browsers.
					}
				}

				if (!GodotCamera.isCaptureActive(cameraId, camera)) {
					GodotCamera.discardCamera(cameraId, camera);
					return null;
				}

				if (permissionStatus) {
					camera.permissionStatus = permissionStatus;
					camera.permissionListener = () => {
						if (permissionStatus.state === 'denied' && GodotCamera.isCaptureActive(cameraId, camera)) {
							GodotRuntime.print('Camera permission denied, stopping stream');
							GodotCamera.sendEvent(eventCallback, context, GodotCamera.EVENT_PERMISSION_REVOKED, null);
						}
					};
					permissionStatus.addEventListener('change', camera.permissionListener);
				}

				camera.video.srcObject = stream;
				await GodotCamera.waitWithTimeout(
					camera.video.play(),
					3000,
					playTimeoutMessage
				);
				if (GodotCamera.isContextCanceled(context, operationGeneration)
					|| !GodotCamera.isCurrentCamera(cameraId, camera)) {
					GodotCamera.discardCamera(cameraId, camera);
					return null;
				}

				camera.facingMode = GodotCamera.getFacingMode(stream);
				GodotCamera.sendEvent(
					eventCallback,
					context,
					GodotCamera.EVENT_FORMATS,
					JSON.stringify(GodotCamera.getActiveFormats(videoTrack, camera.facingMode))
				);

				if (GodotCamera.isWebCodecsSupported()) {
					camera.useWebCodecs = true;
					GodotCamera.setupWebCodecsCapture(camera, cameraId, separateYuv);
				} else {
					GodotCamera.setupCanvas2DCapture(camera, cameraId);
				}
				return camera;
			} catch (error) {
				GodotCamera.discardCamera(cameraId, camera);
				throw error;
			}
		},

		isCaptureActive: function (cameraId, camera) {
			return GodotCamera.isCurrentCamera(cameraId, camera)
				&& !GodotCamera.isContextCanceled(camera.context, camera.operationGeneration);
		},

		notifyEnded: function (cameraId, camera) {
			if (GodotCamera.isCaptureActive(cameraId, camera)) {
				GodotCamera.sendEvent(camera.eventCallback, camera.context, GodotCamera.EVENT_ENDED, null);
			}
		},

		deliverFrame: function (camera, pixels, width, height, formatCode) {
			GodotCamera._heapCopyPixelData(pixels);
			camera.frameCallback(
				camera.context, GodotCamera._cachedDataPtr, pixels.length,
				width, height, formatCode, camera.facingMode
			);
		},

		/**
		 * Sets up WebCodecs-based frame capture using MediaStreamTrackProcessor.
		 * @param {CameraResource} camera Camera resource
		 * @param {string} cameraId Camera identifier
		 * @param {number} separateYuv Prefer separate Y and CbCr planes
		 * @returns {void}
		 */
		setupWebCodecsCapture: function (camera, cameraId, separateYuv) {
			const [videoTrack] = camera.stream.getVideoTracks();

			camera.trackProcessor = new MediaStreamTrackProcessor({ track: videoTrack });
			camera.frameReader = camera.trackProcessor.readable.getReader();

			const processFrames = async () => {
				try {
					while (GodotCamera.isCaptureActive(cameraId, camera) && camera.useWebCodecs) {
						// eslint-disable-next-line no-await-in-loop
						const { done, value: videoFrame } = await camera.frameReader.read();
						if (done) {
							GodotCamera.notifyEnded(cameraId, camera);
							break;
						}

						try {
							if (!GodotCamera.isCaptureActive(cameraId, camera)) {
								break;
							}
							const frameRect = GodotCamera.getVisibleFrameRect(videoFrame);
							const copyTo = GodotCamera.getCopyToOptions(separateYuv ? videoFrame.format : 'RGBA', frameRect);
							const pixelBuffer = new Uint8Array(copyTo.totalSize);

							// eslint-disable-next-line no-await-in-loop
							await videoFrame.copyTo(pixelBuffer, copyTo.options);

							if (!GodotCamera.isCaptureActive(cameraId, camera)) {
								break;
							}
							GodotCamera.deliverFrame(camera, pixelBuffer, frameRect.width, frameRect.height, copyTo.formatCode);
						} finally {
							videoFrame.close();
						}
					}
				} catch (error) {
					if (GodotCamera.isCaptureActive(cameraId, camera)) {
						GodotRuntime.print('WebCodecs error, falling back to Canvas 2D:', error.message);
						// Clean up WebCodecs resources before fallback.
						if (camera.frameReader) {
							camera.frameReader.cancel().catch(() => {});
							camera.frameReader = null;
						}
						camera.trackProcessor = null;
						camera.useWebCodecs = false;

						GodotCamera.setupCanvas2DCapture(camera, cameraId);
					}
				}
			};

			processFrames();
		},

		/**
		 * Sets up Canvas 2D-based frame capture (fallback method).
		 * @param {CameraResource} camera Camera resource
		 * @param {string} cameraId Camera identifier
		 * @returns {void}
		 */
		setupCanvas2DCapture: function (camera, cameraId) {
			if (camera.animationFrameId) {
				cancelAnimationFrame(camera.animationFrameId);
			}

			const captureFrame = () => {
				if (!GodotCamera.isCaptureActive(cameraId, camera)) {
					return;
				}

				const { video, stream } = camera;

				if (!stream || !stream.active) {
					GodotCamera.notifyEnded(cameraId, camera);
					return;
				}

				if (video.readyState === video.HAVE_ENOUGH_DATA) {
					const _width = video.videoWidth;
					const _height = video.videoHeight;

					if (!camera.canvas) {
						camera.canvas = document.createElement('canvas');
						camera.canvas.style.display = 'none';
						document.body.appendChild(camera.canvas);
					}

					if (camera.canvas.width !== _width || camera.canvas.height !== _height) {
						camera.canvas.width = _width;
						camera.canvas.height = _height;
						camera.canvasContext = null;
					}

					if (!camera.canvasContext) {
						camera.canvasContext = camera.canvas.getContext('2d', { willReadFrequently: true });
					}

					try {
						camera.canvasContext.drawImage(video, 0, 0, _width, _height);
						const imageData = camera.canvasContext.getImageData(0, 0, _width, _height);
						const pixelData = imageData.data;

						GodotCamera.deliverFrame(camera, pixelData, _width, _height, GodotCamera.FORMAT_CODE_RGBA);
					} catch (error) {
						GodotCamera.sendEvent(camera.eventCallback, camera.context, GodotCamera.EVENT_ERROR, error.message || String(error));

						if (error.name === 'SecurityError' || error.name === 'NotAllowedError') {
							GodotRuntime.print('Security error, stopping stream:', error);
							GodotCamera.api.stop(cameraId);
						}
						return;
					}
				}

				camera.animationFrameId = requestAnimationFrame(captureFrame);
			};

			camera.animationFrameId = requestAnimationFrame(captureFrame);
		},

		/**
		 * Cleans up resources for a specific camera.
		 * @param {CameraResource} camera Camera resource to cleanup
		 * @returns {void}
		 */
		cleanupCamera: function (camera) {
			if (camera.frameReader) {
				camera.frameReader.cancel().catch(() => {});
				camera.frameReader = null;
			}
			if (camera.trackProcessor) {
				camera.trackProcessor = null;
			}

			if (camera.animationFrameId) {
				cancelAnimationFrame(camera.animationFrameId);
			}

			GodotCamera.stopStream(camera.stream);

			if (camera.video && camera.video.parentNode) {
				camera.video.pause();
				camera.video.srcObject = null;
				camera.video.load();
				camera.video.parentNode.removeChild(camera.video);
			}

			if (camera.canvas && camera.canvas instanceof HTMLCanvasElement && camera.canvas.parentNode) {
				camera.canvas.parentNode.removeChild(camera.canvas);
			}

			if (camera.permissionListener && camera.permissionStatus) {
				camera.permissionStatus.removeEventListener('change', camera.permissionListener);
				camera.permissionListener = null;
				camera.permissionStatus = null;
			}

			// Null out references to help GC.
			camera.animationFrameId = null;
			camera.canvasContext = null;
			camera.stream = null;
			camera.video = null;
			camera.canvas = null;
			camera.useWebCodecs = false;
		},

		monitor: null,
		permissionRequest: null,

		stopMonitoring: function () {
			if (GodotCamera.monitor) {
				navigator.mediaDevices?.removeEventListener('devicechange', GodotCamera.monitor);
				GodotCamera.monitor = null;
			}
		},

		api: {
			startMonitoring: function (context, callbackPtr1, callbackPtr2) {
				GodotCamera.stopMonitoring();
				const callback = GodotRuntime.get_func(callbackPtr2);
				const media = navigator.mediaDevices;
				let revision = 0;
				let needsPermission = true;
				let initialized = false;
				const refresh = async () => {
					const current = ++revision;
					let result;
					try {
						if (needsPermission) {
							// CameraTexture creation and an immediate reload can overlap.
							if (!GodotCamera.permissionRequest) {
								GodotCamera.permissionRequest = media.getUserMedia({ video: true, audio: false })
									.then((stream) => GodotCamera.stopStream(stream))
									.finally(() => {
										GodotCamera.permissionRequest = null;
									});
							}
							await GodotCamera.permissionRequest;
							if (!needsPermission || GodotCamera.monitor !== refresh || current !== revision) {
								return;
							}
							needsPermission = false;
						}

						const devices = await media.enumerateDevices();
						const cameras = devices.filter((device) => device.kind === 'videoinput' && device.deviceId)
							.map((device, index) => ({
								id: device.deviceId,
								label: device.label || `Camera ${index}`,
							}));
						result = { cameras };
					} catch (error) {
						if (GodotCamera.monitor !== refresh || current !== revision) {
							return;
						}
						// Keep listening if the first camera has yet to be plugged in.
						if (needsPermission && error.name !== 'NotFoundError') {
							media?.removeEventListener('devicechange', refresh);
						}
						if (initialized) {
							GodotRuntime.error('Cannot enumerate cameras:', error.message);
							return;
						}
						result = { error: error.message };
					}

					// The native context is valid only for the current monitoring session.
					if (GodotCamera.monitor === refresh && current === revision) {
						initialized = true;
						GodotCamera.sendCamerasCallbackResult(callback, callbackPtr1, context, result);
					}
				};

				GodotCamera.monitor = refresh;
				media?.addEventListener('devicechange', refresh);
				refresh();
			},

			/**
			 * Starts capturing pixel data from camera.
			 * Continuously calls callback with pixel data.
			 * @param {number} context Context value to pass to callback
			 * @param {string|null} deviceId Camera device ID
			 * @param {number} width Desired capture width
			 * @param {number} height Desired capture height
			 * @param {number} separateYuv Prefer separate Y and CbCr planes
			 * @param {number} frameCallbackPtr Pointer to frame callback function
			 * @param {number} eventCallbackPtr Pointer to event callback function
			 * @returns {Promise<void>}
			 */
			getPixelData: async function (context, deviceId, width, height, separateYuv, frameCallbackPtr, eventCallbackPtr) {
				const frameCallback = GodotRuntime.get_func(frameCallbackPtr);
				const eventCallback = GodotRuntime.get_func(eventCallbackPtr);
				const operationGeneration = GodotCamera.getContextGeneration(context);

				await GodotCamera.runExclusive(async () => {
					try {
						if (GodotCamera.isContextCanceled(context, operationGeneration)) {
							return;
						}
						await GodotCamera.startCamera({
							context,
							operationGeneration,
							deviceId,
							width,
							height,
							separateYuv,
							frameCallback,
							eventCallback,
							timeoutMessage: 'Camera start timed out while waiting for getUserMedia().',
							playTimeoutMessage: 'Camera start timed out while waiting for video.play().',
						});
					} catch (error) {
						if (GodotCamera.isContextCanceled(context, operationGeneration)) {
							return;
						}
						GodotCamera.sendEvent(eventCallback, context, GodotCamera.EVENT_ERROR, error.message || String(error));
					}
				}); // end runExclusive
			},

			/**
			 * Stops camera stream(s).
			 * @param {string|null} deviceId Device ID to stop, or null to stop all
			 * @returns {void}
			 */
			stop: function (deviceId) {
				GodotCamera._stopInternal(deviceId || undefined);
			},

			/**
			 * Cancels any in-flight open for the given context pointer.
			 * @param {number} context C++ CameraFeedWeb* context
			 */
			abort: function (context) {
				const generation = GodotCamera.getContextGeneration(context);
				GodotCamera.contextGenerations.set(context, generation + 1);
			},
		},
	},

	godot_js_camera_start_monitoring: function (context, callbackPtr1, callbackPtr2) {
		GodotCamera.api.startMonitoring(context, callbackPtr1, callbackPtr2);
	},

	godot_js_camera_stop_monitoring: function () {
		GodotCamera.stopMonitoring();
	},

	/**
	 * Native binding for getting pixel data from camera.
	 * @param {number} context Context value to pass to callback
	 * @param {number} deviceIdPtr Pointer to device ID string
	 * @param {number} width Desired capture width
	 * @param {number} height Desired capture height
	 * @param {number} separateYuv Prefer separate Y and CbCr planes
	 * @param {number} frameCallbackPtr Pointer to frame callback function
	 * @param {number} eventCallbackPtr Pointer to event callback function
	 * @returns {*}
	 */
	godot_js_camera_get_pixel_data: function (context, deviceIdPtr, width, height, separateYuv, frameCallbackPtr, eventCallbackPtr) {
		const deviceId = deviceIdPtr ? GodotRuntime.parseString(deviceIdPtr) : undefined;
		return GodotCamera.api.getPixelData(context, deviceId, width, height, separateYuv, frameCallbackPtr, eventCallbackPtr);
	},

	/**
	 * Native binding for stopping camera stream.
	 * @param {number} deviceIdPtr Pointer to device ID string
	 * @returns {void}
	 */
	godot_js_camera_stop_stream: function (deviceIdPtr) {
		const deviceId = deviceIdPtr ? GodotRuntime.parseString(deviceIdPtr) : undefined;
		GodotCamera.api.stop(deviceId);
	},

	/**
	 * Native binding for canceling an in-flight camera open.
	 * @param {number} context C++ CameraFeedWeb* context
	 */
	godot_js_camera_abort: function (context) {
		GodotCamera.api.abort(context);
	},
};

autoAddDeps(GodotCamera, '$GodotCamera');
mergeInto(LibraryManager.library, GodotCamera);
