import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';

// Loads the .NET web setjmp runtime as Emscripten would, over a small heap.
function setjmpRuntime() {
	const context = { HEAPU32: new Uint32Array(16), addToLibrary(lib) { context.lib = lib; } };
	vm.runInNewContext(readFileSync(new URL('../../../modules/mono/web/setjmp_stub.js', import.meta.url), 'utf8'), context);
	return context.lib;
}

test('a longjmp reaches only the frame whose setjmp filled the buffer', () => {
	const { __wasm_setjmp: setjmp, __wasm_setjmp_test: setjmpTest } = setjmpRuntime();
	const [outerEnv, innerEnv, outerFrame, innerFrame] = [0, 32, 1000, 2000];
	setjmp(outerEnv, 1, outerFrame);
	setjmp(innerEnv, 2, innerFrame);
	// A longjmp to the outer buffer unwinds through the inner frame, which must rethrow it.
	assert.equal(setjmpTest(outerEnv, innerFrame), 0);
	assert.equal(setjmpTest(outerEnv, outerFrame), 1);
	assert.equal(setjmpTest(innerEnv, innerFrame), 2);
});
