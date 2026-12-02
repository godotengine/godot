const Preloader = /** @constructor */ function () { // eslint-disable-line no-unused-vars
	function getTrackedResponse(response, load_status, onBytes) {
		function onloadprogress(reader, controller) {
			return reader.read().then(function (result) {
				if (load_status.done) {
					return Promise.resolve();
				}
				if (result.value) {
					controller.enqueue(result.value);
					load_status.loaded += result.value.length;
					if (onBytes) {
						onBytes(result.value.length);
					}
				}
				if (!result.done) {
					return onloadprogress(reader, controller);
				}
				load_status.done = true;
				return Promise.resolve();
			});
		}
		const reader = response.body.getReader();
		return new Response(new ReadableStream({
			start: function (controller) {
				onloadprogress(reader, controller).then(function () {
					controller.close();
				}, function (err) {
					controller.error(err);
				});
			},
		}), { headers: response.headers });
	}

	function loadFetch(file, tracker, fileSize, raw, compressedSuffix, onBytes) {
		tracker[file] = {
			total: fileSize || 0,
			loaded: 0,
			done: false,
		};
		function consume(response) {
			const tr = getTrackedResponse(response, tracker[file], onBytes);
			if (raw) {
				return Promise.resolve(tr);
			}
			return tr.arrayBuffer();
		}
		function plain() {
			return fetch(file).then(function (response) {
				if (!response.ok) {
					return Promise.reject(new Error(`Failed loading file '${file}'`));
				}
				return consume(response);
			});
		}
		// 2dog: try precompressed siblings for hosts without HTTP compression; fall back to plain files.
		// 2dog: count inflated bytes to match fileSizes.
		if (compressedSuffix && typeof DecompressionStream !== 'undefined') {
			return fetch(file + compressedSuffix).then(function (response) {
				// 2dog: SPA hosts answer a missing sibling with index.html.
				if (!response.ok || !response.body || (response.headers.get('Content-Type') || '').toLowerCase().startsWith('text/html')) {
					return plain();
				}
				// 2dog: a host that sends Content-Encoding has the browser inflate the body already.
				if (response.headers.get('Content-Encoding')) {
					return consume(response);
				}
				const inflated = consume(new Response(response.body.pipeThrough(new DecompressionStream('gzip'))));
				// 2dog: buffered loads retry the plain file when the body does not inflate; streamed ones report the error.
				if (raw) {
					return inflated;
				}
				return inflated.catch(function () {
					tracker[file].loaded = 0;
					return plain();
				});
			}, plain);
		}
		return plain();
	}

	function retry(func, attempts = 1) {
		function onerror(err) {
			if (attempts <= 1) {
				return Promise.reject(err);
			}
			return new Promise(function (resolve, reject) {
				setTimeout(function () {
					retry(func, attempts - 1).then(resolve).catch(reject);
				}, 1000);
			});
		}
		return func().catch(onerror);
	}

	const DOWNLOAD_ATTEMPTS_MAX = 4;
	const loadingFiles = {};
	const lastProgress = { loaded: 0, total: 0 };
	let progressFunc = null;

	const animateProgress = function () {
		let loaded = 0;
		let total = 0;
		let totalIsValid = true;
		let progressIsFinal = true;

		Object.keys(loadingFiles).forEach(function (file) {
			const stat = loadingFiles[file];
			if (!stat.done) {
				progressIsFinal = false;
			}
			if (!totalIsValid || stat.total === 0) {
				totalIsValid = false;
				total = 0;
			} else {
				total += stat.total;
			}
			loaded += stat.loaded;
		});
		if (loaded !== lastProgress.loaded || total !== lastProgress.total) {
			lastProgress.loaded = loaded;
			lastProgress.total = total;
			if (typeof progressFunc === 'function') {
				progressFunc(loaded, total);
			}
		}
		if (!progressIsFinal) {
			requestAnimationFrame(animateProgress);
		}
	};

	this.animateProgress = animateProgress;

	this.setProgressFunc = function (callback) {
		progressFunc = callback;
	};

	// 2dog: onBytes receives the size of each (inflated) chunk as it arrives.
	this.loadPromise = function (file, fileSize, raw = false, compressedSuffix = '', onBytes = null) {
		return retry(loadFetch.bind(null, file, loadingFiles, fileSize, raw, compressedSuffix, onBytes), DOWNLOAD_ATTEMPTS_MAX);
	};

	this.preloadedFiles = [];
	this.preload = function (pathOrBuffer, destPath, fileSize, compressedSuffix = '') {
		let buffer = null;
		if (typeof pathOrBuffer === 'string') {
			const me = this;
			return this.loadPromise(pathOrBuffer, fileSize, false, compressedSuffix).then(function (buf) {
				me.preloadedFiles.push({
					path: destPath || pathOrBuffer,
					buffer: buf,
				});
				return Promise.resolve();
			});
		} else if (pathOrBuffer instanceof ArrayBuffer) {
			buffer = new Uint8Array(pathOrBuffer);
		} else if (ArrayBuffer.isView(pathOrBuffer)) {
			buffer = new Uint8Array(pathOrBuffer.buffer);
		}
		if (buffer) {
			this.preloadedFiles.push({
				path: destPath,
				buffer: pathOrBuffer,
			});
			return Promise.resolve();
		}
		return Promise.reject(new Error('Invalid object for preloading'));
	};
};
