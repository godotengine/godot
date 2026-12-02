import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';

const osSource = readFileSync(new URL('../js/libs/library_godot_os.js', import.meta.url), 'utf8');
const webxrSource = readFileSync(new URL('../../../modules/webxr/native/library_godot_webxr.js', import.meta.url), 'utf8');

function createHarness() {
	const library = {};
	const origRaf = () => {};
	let pauseCalls = 0;
	let resumeCalls = 0;
	let keepalive = 0;
	const timers = [];

	const loaderCtx = {
		autoAddDeps() {},
		mergeInto: Object.assign,
		LibraryManager: { library },
	};
	vm.runInNewContext(osSource, loaderCtx);
	vm.runInNewContext(webxrSource, loaderCtx);

	const mainLoop = {
		loop: {
			pause() {
				pauseCalls++;
			},
			resume() {
				resumeCalls++;
			},
		},
		raf: {
			requestAnimationFrame: origRaf,
		},
	};

	const context = vm.createContext({
		Module: {},
		GodotFS: { sync: () => Promise.resolve() },
		GodotWebXRMainLoop: mainLoop,
		runtimeKeepalivePush() {
			keepalive++;
		},
		runtimeKeepalivePop() {
			keepalive--;
		},
		window: {
			setTimeout(fn) {
				timers.push(fn);
			},
		},
		setTimeout(fn) {
			fn();
		},
	});
	const emit = (fn) => vm.runInContext(`(${fn})`, context);
	context.GodotOS = {};
	for (const [k, v] of Object.entries(library.$GodotOS)) {
		context.GodotOS[k] = typeof v === 'function' ? emit(v) : structuredClone(v);
	}
	context.GodotOS._fs_sync_promise = Promise.resolve();

	context.GodotWebXR = {};
	for (const [k, v] of Object.entries(library.$GodotWebXR)) {
		context.GodotWebXR[k] = typeof v === 'function' ? emit(v) : structuredClone(v);
	}
	vm.runInContext(library.$GodotWebXR__postset, context);

	const runFinishAsync = () => new Promise((resolve) => {
		context.GodotOS.finish_async(resolve);
	});

	return {
		GodotOS: context.GodotOS,
		GodotWebXR: context.GodotWebXR,
		uninitialize: emit(library.godot_webxr_uninitialize),
		mainLoop,
		origRaf,
		timers,
		runFinishAsync,
		counts: () => ({ pauseCalls, resumeCalls, keepalive }),
	};
}

test('WebXR exit hook skips reset when WebXR was never used', async () => {
	const h = createHarness();
	await h.runFinishAsync();
	assert.equal(h.mainLoop.raf.requestAnimationFrame, h.origRaf);
	assert.deepEqual(h.counts(), { pauseCalls: 0, resumeCalls: 0, keepalive: 0 });
	assert.equal(h.timers.length, 0);
});

test('WebXR exit hook persists across restarts and resets only when XR was used', async () => {
	const h = createHarness();

	// First lifetime: XR unused -> no reset, hook persists.
	await h.runFinishAsync();
	assert.equal(h.counts().pauseCalls, 0);

	// Second lifetime: XR initialized and session active -> exit ends session and restores rAF.
	let ended = 0;
	h.GodotWebXR.monkeyPatchRequestAnimationFrame(true);
	h.GodotWebXR.session = {
		end() {
			ended++;
			return Promise.resolve();
		},
	};
	assert.equal(h.mainLoop.raf.requestAnimationFrame, h.GodotWebXR.requestAnimationFrame);

	await h.runFinishAsync();
	assert.equal(ended, 1);
	assert.equal(h.GodotWebXR.session, null);
	assert.equal(h.GodotWebXR.orig_requestAnimationFrame, null);
	assert.equal(h.mainLoop.raf.requestAnimationFrame, h.origRaf);
	assert.equal(h.counts().pauseCalls, 1);
	assert.equal(h.timers.length, 1);
	h.timers.pop()();
	assert.equal(h.counts().resumeCalls, 1);
	assert.equal(h.counts().keepalive, 0);

	// Third lifetime: already uninitialized before exit -> exit does not reset again.
	h.GodotWebXR.monkeyPatchRequestAnimationFrame(true);
	h.uninitialize();
	assert.equal(h.counts().pauseCalls, 2);
	h.timers.pop()();
	await h.runFinishAsync();
	assert.equal(h.counts().pauseCalls, 2);
	assert.equal(h.timers.length, 0);
});

test('exit restores requestAnimationFrame after XR initialization without a session', async () => {
	const h = createHarness();
	h.GodotWebXR.monkeyPatchRequestAnimationFrame(true);
	assert.equal(h.mainLoop.raf.requestAnimationFrame, h.GodotWebXR.requestAnimationFrame);
	await h.runFinishAsync();
	assert.equal(h.mainLoop.raf.requestAnimationFrame, h.origRaf);
	assert.equal(h.GodotWebXR.orig_requestAnimationFrame, null);
});
