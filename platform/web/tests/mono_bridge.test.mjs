import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';
import { gzipSync } from 'node:zlib';

const read = (path) => readFileSync(new URL(path, import.meta.url), 'utf8');
const bridgeSource = read('../../../modules/mono/web/mono_bridge.js')
	.replace("await import('./_framework/dotnet.js')", 'await importDotnet()');
const engineSources = `${read('../js/engine/preloader.js')}\n${read('../js/engine/config.js')}`;

// Starts the bridge with the module config the engine builds, and returns the resource loader .NET receives.
async function bridgeResourceLoader(config, files, requested, module = {}) {
	const engine = vm.createContext({
		Response, ReadableStream, DecompressionStream, setTimeout, requestAnimationFrame() {},
		fetch(url) {
			requested.push(url);
			const [body, headers] = [files[url]].flat();
			return Promise.resolve(body ? new Response(body, { headers }) : new Response(null, { status: 404 }));
		},
	});
	vm.runInContext(engineSources, engine);
	const InternalConfig = vm.runInContext('InternalConfig', engine);
	const moduleConfig = new InternalConfig(config).getModuleConfig('game', null);

	let loader = null;
	const dotnet = {
		withModuleConfig() { return this; },
		withConfig() { return this; },
		withResourceLoader(fn) { loader = fn; return this; },
		download: () => Promise.resolve(),
		create: () => Promise.resolve({
			setModuleImports() {},
			getAssemblyExports: () => Promise.resolve({}),
			getConfig: () => ({ mainAssemblyName: 'Game' }),
			runMain() {},
			Module: module,
		}),
	};
	const bridge = vm.createContext({ Response, importDotnet: () => Promise.resolve({ dotnet }) });
	vm.runInContext(bridgeSource, bridge);
	await vm.runInContext('Godot', bridge)(moduleConfig);
	return loader;
}

const bytes = async (response) => [...new Uint8Array(await (await response).arrayBuffer())];

test('the bridge loads .NET binaries through the preloader: decoded, inflated, HTML fallback and progress', async () => {
	const requested = [];
	const progress = [];
	const load = await bridgeResourceLoader({ precompressedSuffix: '.gz', onDotnetProgress: (n) => progress.push(n) }, {
		'_framework/Decoded.wasm.gz': [Uint8Array.of(1, 2, 3), { 'Content-Encoding': 'gzip' }],
		'_framework/Data.dat.gz': gzipSync(Uint8Array.of(4, 5)),
		'_framework/Spa.wasm.gz': ['<html></html>', { 'Content-Type': 'Text/HTML; charset=utf-8' }],
		'_framework/Spa.wasm': Uint8Array.of(6, 7),
	}, requested);

	assert.deepEqual(await bytes(load('assembly', 'Decoded.wasm', '_framework/Decoded.wasm')), [1, 2, 3]);
	assert.deepEqual(await bytes(load('icu', 'Data.dat', '_framework/Data.dat')), [4, 5]);
	assert.deepEqual(await bytes(load('assembly', 'Spa.wasm', '_framework/Spa.wasm')), [6, 7]);
	assert.equal(load('js-module-runtime', 'dotnet.runtime.js', '_framework/dotnet.runtime.js'), null);
	assert.deepEqual(requested, ['_framework/Decoded.wasm.gz', '_framework/Data.dat.gz', '_framework/Spa.wasm.gz', '_framework/Spa.wasm']);
	assert.equal(progress.at(-1), 7);
});

test('without compression or progress the bridge leaves .NET binaries to the runtime', async () => {
	const requested = [];
	const load = await bridgeResourceLoader({}, {}, requested);
	assert.equal(load('assembly', 'App.wasm', '_framework/App.wasm'), null);
	assert.deepEqual(requested, []);
});

for (const succeeds of [true, false]) {
	test(`worker load ${succeeds ? 'replays queued messages in order' : 'drops queued messages on rejection'} and restores postMessage`, async () => {
		let finishLoad;
		const loaded = new Promise((resolve, reject) => { finishLoad = succeeds ? resolve : reject; });
		const module = { PThread: { loadWasmModuleToWorker: () => loaded } };
		await bridgeResourceLoader({}, {}, [], module);
		const sent = [];
		const nativePost = (...args) => sent.push(args);
		const worker = Object.create({ postMessage: nativePost });
		const finished = module.PThread.loadWasmModuleToWorker(worker);
		const transfer = [];
		worker.postMessage('first', transfer);
		worker.postMessage('second');
		assert.deepEqual(sent, []);
		if (succeeds) {
			finishLoad(7);
			assert.equal(await finished, 7);
			assert.deepEqual(sent, [['first', transfer], ['second']]);
		} else {
			finishLoad(new Error('worker load failed'));
			await assert.rejects(finished, /worker load failed/);
			assert.deepEqual(sent, []);
		}
		assert.equal(worker.postMessage, nativePost);
		assert.equal(Object.hasOwn(worker, 'postMessage'), false);
	});
}

test('only live worker runtimes receive pagehide', async () => {
	const window = new EventTarget();
	const bridge = vm.createContext({ window, crypto: { randomUUID }, MessageChannel });
	vm.runInContext(bridgeSource, bridge);
	const prepare = vm.runInContext('Godot.prepareWorkerWebGPU', bridge);
	async function startWorker() {
		const worker = new EventTarget();
		worker.info = { isDeputy: true };
		let destroys = 0;
		worker.postMessage = ({ godotWebGPU: handshake, godotWebGPUDestroy: destroy }) => {
			if (destroy) {
				destroys++;
				return;
			}
			handshake.onmessage = ({ data: offscreen }) => {
				offscreen.close();
				handshake.postMessage(true);
				handshake.close();
			};
			handshake.postMessage(true);
		};
		const channel = new MessageChannel();
		const module = { PThread: { pthreads: { 1: worker } } };
		const release = await prepare(module, { transferControlToOffscreen: () => channel.port2, setAttribute() {} });
		channel.port1.close();
		return { release, destroys: () => destroys };
	}

	const first = await startWorker();
	first.release();
	const second = await startWorker();
	window.dispatchEvent(new Event('pagehide'));
	window.dispatchEvent(new Event('pagehide'));
	assert.equal(first.destroys(), 0);
	assert.equal(second.destroys(), 1);
	second.release();
});
