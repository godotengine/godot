import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../js/libs/library_godot_dylink.js', import.meta.url), 'utf8');

const leb = (n) => (n < 0x80 ? [n] : [(n & 0x7f) | 0x80, ...leb(n >> 7)]);
const str = (s) => [s.length, ...Buffer.from(s)];
const section = (id, body) => [id, body.length, ...body];

// A side module exporting `f() -> value` (42 by default), with a dylink.0 section built from the given subsections.
function sideModule({ needed = [], exports = [], dylink = true, mem = [0, 0, 0, 0], value = 42 } = {}) {
	const sub = (type, body) => [type, body.length, ...body];
	const meta = [...sub(1, mem)];
	if (needed.length) {
		meta.push(...sub(2, [needed.length, ...needed.flatMap(str)]));
	}
	if (exports.length) {
		meta.push(...sub(3, [exports.length, ...exports.flatMap(([name, flags]) => [...str(name), ...leb(flags)])]));
	}
	return Uint8Array.from([
		0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
		...(dylink ? section(0, [...str('dylink.0'), ...meta]) : []),
		...section(1, [1, 0x60, 0, 1, 0x7f]),
		...section(3, [1, 0]),
		...section(7, [1, ...str('f'), 0, 0]),
		...section(10, [1, 4, 0, 0x41, value, 0x0b]),
	]);
}

function runtime(malloc = () => 1024) {
	const library = {};
	const logged = [];
	const grown = [];
	const functions = [];
	const context = vm.createContext({
		addToLibrary: (lib) => Object.assign(library, lib),
		autoAddDeps() {},
		wasmExports: {}, wasmImports: {}, Module: {}, functionsInTableMap: null,
		UTF8ToString: (s) => s, stringToNewUTF8: (s) => s,
		UTF8ArrayToString: (bytes, at, len) => Buffer.from(bytes.subarray(at, at + len)).toString(),
		addFunction: (fn) => 100 + functions.push(fn) - 1,
		updateTableMap() {}, alignMemory: (p) => p, zeroMemory() {}, _malloc: malloc,
		err: (msg) => logged.push(msg),
		wasmTable: { length: 65, get: () => null, set() {}, grow(n) { grown.push(n); this.length += n; } },
		wasmMemory: new WebAssembly.Memory({ initial: 1 }),
	});
	context.HEAPU8 = vm.runInContext('new Uint8Array(4096)', context);
	vm.runInContext(source, context);
	context.GodotDylink = library.$GodotDylink;
	const put = (bytes) => context.HEAPU8.set(bytes, 0);
	return {
		library, logged, grown, functions,
		open(name, bytes) {
			put(bytes);
			return library.godot_js_dylink_open(name, 0, bytes.length);
		},
		threadLoad(index, name, bytes, layout) {
			put(bytes);
			return library.godot_js_dylink_thread_load(index, name, 0, bytes.length, layout);
		},
		error: () => library.godot_js_dylink_error(),
	};
}

test('open loads a side module and hands out increasing handles', () => {
	const rt = runtime();
	assert.equal(rt.open('a.wasm', sideModule()), 1);
	assert.equal(rt.open('b.wasm', sideModule()), 2);
});

test('open of an already open library shares it until every opener has closed it', () => {
	const rt = runtime();
	const bytes = sideModule();
	const handle = rt.open('a.wasm', bytes);
	assert.equal(rt.open('a.wasm', bytes), handle);
	rt.library.godot_js_dylink_close(handle);
	assert.notEqual(rt.library.godot_js_dylink_symbol(handle, 'f'), 0);
	rt.library.godot_js_dylink_close(handle);
	assert.equal(rt.library.godot_js_dylink_symbol(handle, 'f'), 0);
	assert.match(rt.error(), /invalid library handle/);
	assert.notEqual(rt.open('a.wasm', bytes), handle);
});

test('close ignores the main module handle and unknown handles', () => {
	const rt = runtime();
	rt.library.godot_js_dylink_close(0);
	rt.library.godot_js_dylink_close(7);
	assert.equal(rt.open('a.wasm', sideModule()), 1);
});

test('symbol returns a function pointer for functions and reports missing symbols', () => {
	const rt = runtime();
	const handle = rt.open('a.wasm', sideModule());
	assert.equal(rt.library.godot_js_dylink_symbol(handle, 'f'), 100);
	assert.equal(rt.functions[0](), 42);
	assert.equal(rt.library.godot_js_dylink_symbol(handle, 'g'), 0);
	assert.equal(rt.error(), "symbol 'g' not found in 'a.wasm'");
});

test('open fails with an error message for a module without dylink.0', () => {
	const rt = runtime();
	assert.equal(rt.open('a.wasm', sideModule({ dylink: false })), 0);
	assert.match(rt.error(), /not a side module/);
});

test('open fails for thread-local exports', () => {
	const rt = runtime();
	assert.equal(rt.open('a.wasm', sideModule({ exports: [['f', 0x100]] })), 0);
	assert.match(rt.error(), /thread-local/);
});

test('open resolves needed libraries only when they are loaded', () => {
	const rt = runtime();
	const dependent = sideModule({ needed: ['base.wasm'] });
	assert.equal(rt.open('app.wasm', dependent), 0);
	assert.match(rt.error(), /needs 'base.wasm', which is not loaded/);
	assert.equal(rt.open('base.wasm', sideModule()), 1);
	assert.equal(rt.open('app.wasm', dependent), 2);
});

test('thread load creates a library at its index and reuses it on the same worker', () => {
	const rt = runtime();
	const bytes = sideModule();
	const layout = JSON.parse(rt.threadLoad(0, 'a.wasm', bytes, null));
	const lib = rt.library.$GodotDylink.libs[1];
	assert.equal(layout.memoryBase, 0);
	assert.ok(layout.tableBase >= 1);
	assert.equal(rt.threadLoad(0, 'a.wasm', bytes, JSON.stringify(layout)), JSON.stringify(layout));
	assert.equal(rt.library.$GodotDylink.libs[1], lib);
	assert.deepEqual(rt.logged, []);
});

test('thread load reports a failure on a later thread and leaves the error for the first loader', () => {
	const rt = runtime();
	const bad = sideModule({ dylink: false });
	assert.equal(rt.threadLoad(0, 'a.wasm', bad, null), 0);
	assert.match(rt.error(), /not a side module/);
	assert.equal(rt.threadLoad(0, 'a.wasm', bad, '{"memoryBase":0,"tableBase":1,"tableSize":0,"tableEnd":64}'), 0);
	assert.match(rt.logged[0], /failed to load on this thread/);
});

// A side module whose export `g()` calls an imported `f()`, which must come from a NEEDED library.
function importer(needed) {
	const sub = (type, body) => [type, body.length, ...body];
	return Uint8Array.from([
		0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
		...section(0, [...str('dylink.0'), ...sub(1, [0, 0, 0, 0]), ...sub(2, [needed.length, ...needed.flatMap(str)])]),
		...section(1, [1, 0x60, 0, 1, 0x7f]),
		...section(2, [1, ...str('env'), ...str('f'), 0, 0]),
		...section(3, [1, 0]),
		...section(7, [1, ...str('g'), 0, 1]),
		...section(10, [1, 4, 0, 0x10, 0, 0x0b]),
	]);
}

test('libraries are told apart by full path and still satisfy needs by file name', () => {
	const rt = runtime();
	assert.equal(rt.open('res://a/base.wasm', sideModule({ value: 1 })), 1);
	assert.equal(rt.open('res://b/base.wasm', sideModule({ value: 2 })), 2);
	assert.equal(rt.open('res://a/base.wasm', sideModule({ value: 1 })), 1);
	const call = (handle, sym) => rt.functions[rt.library.godot_js_dylink_symbol(handle, sym) - 100]();
	assert.deepEqual([call(1, 'f'), call(2, 'f')], [1, 2]);
	// The dependent's own directory decides between same-named libraries, whatever their load order.
	assert.equal(rt.open('res://b/app.wasm', importer(['base.wasm'])), 3);
	assert.equal(call(3, 'g'), 2);
	assert.equal(rt.open('res://a/app.wasm', importer(['base.wasm'])), 4);
	assert.equal(call(4, 'g'), 1);
});

test('a needed file name matching libraries in other directories is rejected as ambiguous', () => {
	const rt = runtime();
	rt.open('res://a/base.wasm', sideModule({ value: 1 }));
	rt.open('res://b/base.wasm', sideModule({ value: 2 }));
	assert.equal(rt.open('res://app.wasm', importer(['base.wasm'])), 0);
	assert.match(rt.error(), /needs 'base.wasm', which is ambiguous: res:\/\/a\/base.wasm, res:\/\/b\/base.wasm/);
	assert.equal(rt.open('res://c/app.wasm', importer(['res://b/base.wasm'])), 3);
});

test('a needed file name with a single match in another directory still resolves', () => {
	const rt = runtime();
	rt.open('res://lib/base.wasm', sideModule({ value: 7 }));
	assert.equal(rt.open('res://app.wasm', importer(['base.wasm'])), 2);
	assert.equal(rt.functions[rt.library.godot_js_dylink_symbol(2, 'g') - 100](), 7);
});

test('open pads the function table to the module table alignment', () => {
	const rt = runtime();
	assert.equal(rt.open('a.wasm', sideModule({ mem: [0, 0, 2, 3] })), 1);
	assert.deepEqual(rt.grown, [9]);
});

test('$GodotDylink__deps includes UTF8ToString and conditional Emscripten library symbols', () => {
	const loadLib = (systemSyms) => {
		const library = {};
		vm.runInNewContext(source, {
			autoAddDeps() {},
			addToLibrary(obj) {
				Object.assign(library, obj);
			},
			LibraryManager: { library: { ...systemSyms } },
		});
		return library.$GodotDylink__deps;
	};

	const stDeps = loadLib({ $wasmMemory: 'memory' });
	assert.ok(stDeps.includes('$UTF8ToString'));
	assert.ok(stDeps.includes('$wasmMemory'));
	assert.ok(!stDeps.includes('$PThread'));

	const mtDeps = loadLib({ $PThread: {}, $wasmMemory: 'memory', $wasmExports: {}, $wasmImports: {} });
	assert.ok(mtDeps.includes('$PThread'));
	assert.ok(mtDeps.includes('$wasmMemory'));
	assert.ok(mtDeps.includes('$wasmExports'));
	assert.ok(mtDeps.includes('$wasmImports'));
});

test('thread loads align each shared library and reuse the published bases on another worker', () => {
	const addresses = [1024, 2048];
	const loader = runtime(() => addresses.shift());
	const worker = runtime(() => assert.fail('worker allocated shared module data again'));
	const bytes = sideModule({ mem: [8, 0, 1, 3] });
	const names = ['a.wasm', 'b.wasm'];
	const layouts = names.map((name, i) => loader.threadLoad(i, name, bytes, null));
	assert.deepEqual(layouts.map((s) => JSON.parse(s).tableBase), [8, 16]);
	// Reverse the order so a worker allocating its own table slots would choose different bases.
	for (const i of [1, 0]) {
		assert.ok(worker.threadLoad(i, names[i], bytes, layouts[i]), worker.error());
		const actual = worker.library.$GodotDylink.libs[i + 1].layout;
		const published = JSON.parse(layouts[i]);
		assert.equal(actual.memoryBase, published.memoryBase);
		assert.equal(actual.tableBase, published.tableBase);
	}
});
