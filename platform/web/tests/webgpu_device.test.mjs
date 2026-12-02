import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../js/engine/webgpu_device.js', import.meta.url), 'utf8');

function createHarness(adapter, { windowTarget = new EventTarget() } = {}) {
	const context = vm.createContext({
		console: { info() {}, error() {}, warn() {} },
		navigator: {
			gpu: {
				requestAdapter: () => Promise.resolve(adapter),
			},
		},
		window: windowTarget,
		GPUBufferUsage: { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, STORAGE: 128 },
		GPUMapMode: { READ: 1 },
	});
	vm.runInContext(source, context);
	return { requestDevice: context.godotRequestWebGPUDevice, windowTarget };
}

test('godotRequestWebGPUDevice does not mutate caller descriptor and preserves limit overrides', async () => {
	let receivedDescriptor = null;
	const device = {
		lost: new Promise(() => {}),
		addEventListener() {},
		destroy() {},
	};
	const adapter = {
		features: new Set(['depth32float-stencil8', 'float32-filterable']),
		limits: { maxStorageBuffersPerShaderStage: 16, maxBindGroups: 8 },
		requestDevice(desc) {
			receivedDescriptor = desc;
			return Promise.resolve(device);
		},
	};
	const { requestDevice } = createHarness(adapter);
	const callerDescriptor = {
		label: 'custom',
		requiredFeatures: ['depth32float-stencil8'],
		requiredLimits: { maxBindGroups: 4 },
	};
	const snapshot = structuredClone(callerDescriptor);

	assert.equal(await requestDevice(undefined, callerDescriptor, false), device);
	assert.deepEqual(callerDescriptor, snapshot);
	assert.equal(receivedDescriptor.label, 'custom');
	assert.deepEqual([...receivedDescriptor.requiredFeatures].sort(), ['depth32float-stencil8', 'float32-filterable']);
	assert.equal(receivedDescriptor.requiredLimits.maxStorageBuffersPerShaderStage, 16);
	assert.equal(receivedDescriptor.requiredLimits.maxBindGroups, 4);
});

test('godotRequestWebGPUDevice ignores undefined caller limits while applying defined overrides', async () => {
	let receivedDescriptor = null;
	const device = {
		lost: new Promise(() => {}),
		addEventListener() {},
		destroy() {},
	};
	const adapter = {
		features: new Set(),
		limits: {
			maxStorageBuffersPerShaderStage: 16,
			maxBindGroups: 8,
			maxTextureDimension2D: 8192,
		},
		requestDevice(desc) {
			receivedDescriptor = desc;
			return Promise.resolve(device);
		},
	};
	const { requestDevice } = createHarness(adapter);
	await requestDevice(undefined, {
		requiredLimits: {
			maxStorageBuffersPerShaderStage: undefined,
			maxBindGroups: 4,
		},
	}, false);

	assert.equal(receivedDescriptor.requiredLimits.maxStorageBuffersPerShaderStage, 16);
	assert.equal(receivedDescriptor.requiredLimits.maxBindGroups, 4);
	assert.equal(receivedDescriptor.requiredLimits.maxTextureDimension2D, 8192);
});

test('godotRequestWebGPUDevice removes pagehide listener on device loss and on self-test failure', async () => {
	let resolveLost;
	let destroys = 0;
	const listeners = new Set();
	const windowTarget = {
		addEventListener(type, fn) {
			if (type === 'pagehide') {
				listeners.add(fn);
			}
		},
		removeEventListener(type, fn) {
			if (type === 'pagehide') {
				listeners.delete(fn);
			}
		},
	};
	const device = {
		lost: new Promise((resolve) => {
			resolveLost = resolve;
		}),
		addEventListener() {},
		destroy() {
			destroys++;
		},
	};
	const adapter = {
		features: new Set(),
		limits: {},
		requestDevice: () => Promise.resolve(device),
	};

	const { requestDevice } = createHarness(adapter, { windowTarget });
	await requestDevice(undefined, undefined, false);
	assert.equal(listeners.size, 1);

	resolveLost({ reason: 'destroyed', message: '' });
	await new Promise((resolve) => setTimeout(resolve, 0));
	assert.equal(listeners.size, 0);

	// Failing double-precision self-test removes the pagehide listener before destroying the device.
	let listenersDuringSelfTest = 0;
	let listenersAtDestroy = -1;
	const failingDevice = {
		lost: new Promise(() => {}),
		addEventListener() {},
		destroy() {
			listenersAtDestroy = listeners.size;
			destroys++;
		},
		createBuffer() {
			listenersDuringSelfTest = listeners.size;
			throw new Error('self-test boom');
		},
	};
	const failingAdapter = {
		features: new Set(),
		limits: {},
		requestDevice: () => Promise.resolve(failingDevice),
	};
	const h2 = createHarness(failingAdapter, { windowTarget });
	await assert.rejects(h2.requestDevice(undefined, undefined, true), /self-test boom/);
	assert.equal(listenersDuringSelfTest, 1);
	assert.equal(listenersAtDestroy, 0);
	assert.equal(listeners.size, 0);
	assert.equal(destroys, 1);
});

function computeDevice({ mapAsync, getMappedRange, destroy }) {
	const commands = [];
	return {
		lost: new Promise(() => {}),
		addEventListener() {},
		destroy,
		queue: {
			writeBuffer() {},
			submit() { commands.push('submit'); },
		},
		createBuffer: () => ({
			mapAsync() {
				assert.deepEqual(commands, ['dispatch', 'copy', 'submit']);
				return mapAsync();
			},
			getMappedRange, destroy() {}, unmap() {},
		}),
		createShaderModule: () => ({}),
		createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
		createBindGroup: () => ({}),
		createCommandEncoder: () => ({
			beginComputePass: () => ({
				setPipeline() {},
				setBindGroup() {},
				dispatchWorkgroups(count) { assert.equal(count, 1); commands.push('dispatch'); },
				end() {},
			}),
			copyBufferToBuffer() { commands.push('copy'); },
			finish: () => ({}),
		}),
	};
}

test('double-precision readback returns the checked device and rejects a folded result', async () => {
	for (const passes of [true, false]) {
		let destroys = 0;
		const device = computeDevice({
			mapAsync: () => Promise.resolve(),
			getMappedRange: () => Float32Array.of(0, 0, 0, 0, 0, 1e7, passes ? 0.5578125 : 0).buffer,
			destroy() { destroys++; },
		});
		const { requestDevice, windowTarget } = createHarness({ features: new Set(), limits: {}, requestDevice: () => Promise.resolve(device) });
		const result = requestDevice(undefined, undefined, true);
		if (passes) {
			assert.equal(await result, device);
			assert.equal(destroys, 0);
		} else {
			await assert.rejects(result, /failed the double-precision self-test/);
		}
		windowTarget.dispatchEvent(new Event('pagehide'));
		assert.equal(destroys, 1);
	}
});

test('godotRequestWebGPUDevice destroys device if pagehide fires during pending double-precision self-test', async () => {
	const listeners = new Map();
	const windowTarget = {
		addEventListener(type, fn, opts) {
			if (type === 'pagehide') {
				listeners.set(fn, Boolean(opts && opts.once));
			}
		},
		removeEventListener(type, fn) {
			if (type === 'pagehide') {
				listeners.delete(fn);
			}
		},
		dispatchPageHide() {
			for (const [fn, once] of [...listeners.entries()]) {
				if (once) {
					listeners.delete(fn);
				}
				fn();
			}
		},
	};
	let mapStarted;
	const mapReady = new Promise((resolve) => {
		mapStarted = resolve;
	});
	let rejectMapAsync;
	let destroys = 0;
	const device = computeDevice({
		mapAsync() {
			mapStarted();
			return new Promise((_, reject) => { rejectMapAsync = reject; });
		},
		destroy() { destroys++; },
	});
	const adapter = {
		features: new Set(),
		limits: {},
		requestDevice: () => Promise.resolve(device),
	};

	const { requestDevice } = createHarness(adapter, { windowTarget });
	const pending = requestDevice(undefined, undefined, true);
	await mapReady;
	assert.equal(listeners.size, 1);
	assert.equal(destroys, 0);

	windowTarget.dispatchPageHide();
	assert.equal(destroys, 1);
	assert.equal(listeners.size, 0);

	rejectMapAsync(new Error('Device destroyed'));
	await assert.rejects(pending, /Device destroyed/);
	assert.equal(listeners.size, 0);
});
