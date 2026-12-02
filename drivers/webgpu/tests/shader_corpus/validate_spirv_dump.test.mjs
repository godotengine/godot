// Runs validate_spirv_dump.mjs on dumps named like GODOT_DUMP_SPIRV output; needs bin/tint_convert_cli.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { copyFileSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

const here = fileURLToPath(new URL('.', import.meta.url));
const fixture = join(here, 'fixtures', 'basic_fragment.spv');

// Copies a converting fixture under each dump name and runs the validator against the committed baseline.
function validate(names) {
	const dir = mkdtempSync(join(tmpdir(), 'spirv-dump-'));
	try {
		for (const name of names) {
			copyFileSync(fixture, join(dir, name));
		}
		return spawnSync(process.execPath, [join(here, 'validate_spirv_dump.mjs'), dir], { encoding: 'utf8' });
	} finally {
		rmSync(dir, { recursive: true, force: true });
	}
}

test('dumps of shaders outside the baseline pass', () => {
	const result = validate(['CopyShaderRD_3.0a1b2c3d.Fragment.spv']);
	assert.equal(result.status, 0, result.stdout + result.stderr);
});

test('a baselined shader whose dumps all convert is reported as XPASS', () => {
	const [expected] = JSON.parse(readFileSync(join(here, 'expected_failures.json'), 'utf8')).expected_failures;
	const match = /^(.+):(\d+)\.(\w+)\.spv$/.exec(expected);
	const stage = { vert: 'Vertex', frag: 'Fragment', tesc: 'TesselationControl', tese: 'TesselationEvaluation', comp: 'Compute' }[match[3]];
	const result = validate([`${match[1]}_${match[2]}.deadbeef.${stage}.spv`, `${match[1]}_${match[2]}.cafe.${stage}.spv`]);
	assert.equal(result.status, 1);
	assert.match(result.stdout, new RegExp(`XPASS \\(1 expected failures now convert\\):\\s+- ${expected.replace(/[.:]/g, '\\$&')}`));
});
