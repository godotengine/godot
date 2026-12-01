import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../../../modules/webxr/native/library_godot_webxr.js', import.meta.url), 'utf8');
const postset = /\$GodotWebXR__postset: '(.*)',/.exec(source)[1];

function exitHook(orig) {
	const hooks = [];
	let resets = 0;
	const context = vm.createContext({
		GodotOS: { atexit: (cb, persistent) => hooks.push({ cb, persistent }) },
		GodotWebXR: { orig_requestAnimationFrame: orig, reset: () => resets++ },
	});
	vm.runInContext(postset, context);
	assert.equal(hooks.length, 1);
	hooks[0].cb(() => {}, () => {});
	return { persistent: hooks[0].persistent, resets };
}

test('the exit hook is persistent and resets only after XR was used', () => {
	assert.deepEqual(exitHook(null), { persistent: true, resets: 0 });
	assert.deepEqual(exitHook(() => {}), { persistent: true, resets: 1 });
});
