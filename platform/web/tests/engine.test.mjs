import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../js/engine/engine.js', import.meta.url), 'utf8');

const context = vm.createContext({
	___GODOT_WEBGPU_UNAVAILABLE_REASON___: '', ___GODOT_DOUBLE_PRECISION___: false, ___GODOT_THREADS_ENABLED: false,
	Godot: {}, Preloader: class {}, Features: {}, InternalConfig: class {},
});
vm.runInContext(`${source}\nthis.webgpuFallbackArgs = webgpuFallbackArgs;`, context);
const fallback = (args) => [...context.webgpuFallbackArgs(args)];
const GL = ['--rendering-driver', 'opengl3', '--rendering-method', 'gl_compatibility'];

test('webgpu fallback prepends the compatibility renderer', () => {
	assert.deepEqual(fallback([]), GL);
	assert.deepEqual(fallback(['--main-pack', 'a.pck']), [...GL, '--main-pack', 'a.pck']);
});

test('webgpu fallback replaces earlier renderer arguments with their values', () => {
	assert.deepEqual(
		fallback(['--rendering-driver', 'webgpu', '--rendering-method', 'forward_plus', '--verbose']),
		[...GL, '--verbose'],
	);
});

test('webgpu fallback keeps user arguments after a separator untouched', () => {
	assert.deepEqual(
		fallback(['--rendering-driver', 'webgpu', '--', '--rendering-driver', 'x']),
		[...GL, '--', '--rendering-driver', 'x'],
	);
	assert.deepEqual(fallback(['++', '--rendering-method', 'y']), [...GL, '++', '--rendering-method', 'y']);
});
