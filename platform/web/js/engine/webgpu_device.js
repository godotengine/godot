// Two-sum as in scene_forward_*.glsl with DOUBLE_PRECISION_OPAQUE; keep in sync with the native check in
// rendering_device_driver_webgpu.cpp. Inputs are read at runtime so no compiler can fold them as constants.
const GODOT_DOUBLE_PRECISION_TEST_WGSL = `
@group(0) @binding(0) var<storage, read_write> data: array<f32, 7>;
fn opaque(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) | bitcast<u32>(data[4])); }
fn quick_two_sum(a: f32, b: f32, p: ptr<function, f32>) -> f32 { let s = opaque(a + b); *p = b - opaque(s - a); return s; }
fn two_sum(a: f32, b: f32, p: ptr<function, f32>) -> f32 {
	let s = opaque(a + b);
	let v = opaque(s - a);
	*p = opaque(a - opaque(s - v)) + opaque(b - v);
	return s;
}
@compute @workgroup_size(1) fn main() {
	var se: f32;
	var te: f32;
	var p: f32;
	var s = two_sum(data[0], data[2], &se);
	let t = two_sum(data[1], data[3], &te);
	se += t;
	s = quick_two_sum(s, se, &se);
	se += te;
	data[5] = quick_two_sum(s, se, &p);
	data[6] = p;
}`;
const GODOT_DOUBLE_PRECISION_TEST_INPUT = [1e7, 0.25, 0.3, 0.0078125, 0];
const GODOT_DOUBLE_PRECISION_TEST_ERROR = 'WebGPU on this adapter failed the double-precision self-test (its shader '
	+ 'compiler drops two-sum error terms). Use another rendering driver or a single-precision runtime.';

function godotCheckDoublePrecision(device) {
	const input = new Float32Array(GODOT_DOUBLE_PRECISION_TEST_INPUT.concat([0, 0]));
	const storage = device.createBuffer({ size: input.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
	const readback = device.createBuffer({ size: input.byteLength, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
	device.queue.writeBuffer(storage, 0, input);
	const pipeline = device.createComputePipeline({
		layout: 'auto',
		compute: { module: device.createShaderModule({ code: GODOT_DOUBLE_PRECISION_TEST_WGSL }), entryPoint: 'main' },
	});
	const encoder = device.createCommandEncoder();
	const pass = encoder.beginComputePass();
	pass.setPipeline(pipeline);
	pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: storage } }] }));
	pass.dispatchWorkgroups(1);
	pass.end();
	encoder.copyBufferToBuffer(storage, 0, readback, 0, input.byteLength);
	device.queue.submit([encoder.finish()]);
	return readback.mapAsync(GPUMapMode.READ).then(function () {
		const output = new Float32Array(readback.getMappedRange());
		// A folded compiler drops the 0.3 that does not fit next to 1e7; a working one keeps the sum to ~1e-9.
		const error = output[5] + output[6] - (input[0] + input[1] + input[2] + input[3]);
		readback.unmap();
		readback.destroy();
		storage.destroy();
		if (!(Math.abs(error) < 1e-3)) {
			throw new Error(GODOT_DOUBLE_PRECISION_TEST_ERROR);
		}
	});
}

function godotRequestWebGPUDevice(adapterOptions, deviceDescriptor, doublePrecision) { // eslint-disable-line no-unused-vars
	if (typeof navigator === 'undefined' || !navigator.gpu) {
		return Promise.reject(new Error(
			'WebGPU is not supported in this browser.\n'
			+ 'Try using a recent version of Chrome, Edge, or Firefox.'
		));
	}
	return navigator.gpu.requestAdapter(adapterOptions || {
		powerPreference: 'high-performance',
	}).then(function (adapter) {
		if (!adapter) {
			return Promise.reject(new Error(
				'WebGPU adapter not found. Your GPU may not support WebGPU.'
			));
		}
		const desc = Object.assign({}, deviceDescriptor);
		// Keep in sync with the native list in rendering_context_driver_webgpu_native.cpp.
		// Without the compression features, compressed textures are decompressed to RGBA8 on the CPU.
		const optionalFeatures = [
			'depth32float-stencil8',
			'float32-filterable',
			'float32-blendable',
			'texture-formats-tier1',
			'texture-formats-tier2',
			'rg11b10ufloat-renderable',
			'clip-distances',
			'dual-source-blending',
			'indirect-first-instance',
			'texture-compression-bc',
			'texture-compression-etc2',
			'texture-compression-astc',
		];
		const callerFeatures = Array.from(desc.requiredFeatures || []);
		desc.requiredFeatures = callerFeatures.concat(
			optionalFeatures.filter((feature) => adapter.features.has(feature) && !callerFeatures.includes(feature))
		);
		// Like the native backend, request every limit the adapter supports, preserving caller overrides.
		const limits = {};
		for (const key in adapter.limits) {
			if (adapter.limits[key] !== undefined) {
				limits[key] = adapter.limits[key];
			}
		}
		if (desc.requiredLimits) {
			for (const key of Object.keys(desc.requiredLimits)) {
				if (desc.requiredLimits[key] !== undefined) {
					limits[key] = desc.requiredLimits[key];
				}
			}
		}
		desc.requiredLimits = limits;
		return adapter.requestDevice(desc).then(function (device) {
			const adapterInfo = adapter.info || {};
			device['godotAdapterInfo'] = adapterInfo;
			const parts = [adapterInfo.vendor, adapterInfo.architecture, adapterInfo.device, adapterInfo.description].filter(Boolean);
			if (adapter.isFallbackAdapter || adapterInfo.isFallbackAdapter) {
				parts.push('fallback');
			}
			console.info(`[Godot] WebGPU adapter: ${parts.length ? parts.join(' / ') : 'unknown'}`); // eslint-disable-line no-console
			const hasWindowEvents = typeof window !== 'undefined' && typeof window.addEventListener === 'function';
			const onPageHide = function () {
				if (typeof device.destroy === 'function') {
					device.destroy();
				}
			};
			const removePageHide = function () {
				if (hasWindowEvents && typeof window.removeEventListener === 'function') {
					window.removeEventListener('pagehide', onPageHide);
				}
			};
			// Monitor device loss (non-blocking — just log) and drop the pagehide listener.
			device.lost.then(function (info) {
				removePageHide();
				const reason = info.reason || 'unknown';
				const msg = info.message || '';
				console.error(`[Godot] WebGPU device lost (reason: ${reason}): ${msg}`); // eslint-disable-line no-console
			});
			device.addEventListener('uncapturederror', function (event) {
				// Include the full error message — `event.error` alone only
				// serializes to the constructor name ("GPUValidationError"),
				// hiding the detail. `.message` contains the Dawn error text.
				const err = event.error;
				const kind = (err && err.constructor && err.constructor.name) || 'UnknownError';
				const msg = (err && err.message) ? err.message : String(err);
				console.error(`[Godot] WebGPU uncaptured error: ${kind}: ${msg}`); // eslint-disable-line no-console
			});
			if (hasWindowEvents) {
				window.addEventListener('pagehide', onPageHide, { once: true });
			}
			if (!doublePrecision) {
				return device;
			}
			return Promise.resolve().then(function () {
				return godotCheckDoublePrecision(device);
			}).then(function () {
				return device;
			}, function (err) {
				removePageHide();
				device.destroy();
				throw err;
			});
		});
	});
}
