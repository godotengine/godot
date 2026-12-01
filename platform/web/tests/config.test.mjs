import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../js/engine/config.js', import.meta.url), 'utf8');

function locateFile(loadPath, path) {
	const context = vm.createContext({});
	vm.runInContext(`${source}\nthis.config = new InternalConfig({});`, context);
	return context.config.getModuleConfig(loadPath, null).locateFile(path);
}

test('dotnet framework files resolve under the engine directory', () => {
	assert.equal(locateFile('app/web/game', 'dotnet.js'), 'app/web/_framework/dotnet.js');
	assert.equal(locateFile('/app/game', 'dotnet.js'), '/app/_framework/dotnet.js');
});

test('dotnet framework files stay relative when the engine has no directory', () => {
	assert.equal(locateFile('game', 'dotnet.runtime.js'), '_framework/dotnet.runtime.js');
	assert.equal(locateFile('/game', 'dotnet.runtime.js'), '/_framework/dotnet.runtime.js');
});

test('dotnet.native.wasm is the engine wasm', () => {
	assert.equal(locateFile('app/game', 'dotnet.native.wasm'), 'app/game.wasm');
});
