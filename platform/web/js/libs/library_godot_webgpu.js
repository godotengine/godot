/**************************************************************************/
/*  library_godot_webgpu.js                                               */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/

const GodotWebGPU = {
	$GodotWebGPU__deps: ['$GodotRuntime'],
	$GodotWebGPU: {},

	// Wraps the GPUDevice engine.js created (Module.preinitializedWebGPUDevice) in a
	// WGPUDevice handle owned by `p_instance`, or returns 0 when there is none.
	godot_webgpu_import_device__deps: ['$WebGPU'],
	godot_webgpu_import_device__sig: 'pp',
	godot_webgpu_import_device: function (p_instance) {
		const device = Module['preinitializedWebGPUDevice'];
		if (!device) {
			return 0;
		}
		return WebGPU.importJsDevice(device, p_instance);
	},

	// Publishes `globalThis.godotWebGPUShaderStats` on the main thread for diagnostics.
	godot_webgpu_shader_stats_publish__proxy: 'async',
	godot_webgpu_shader_stats_publish__sig: 'viiiiipdiddddd',
	godot_webgpu_shader_stats_publish: function (p_baked, p_precompiled, p_cached, p_translated, p_specialized, p_names,
		p_container_create_ms, p_container_create_calls, p_container_stage_loop_ms,
		p_containers, p_spirv_bytes, p_wgsl_bytes, p_footer_parse_ms) {
		const names = GodotRuntime.parseString(p_names);
		GodotRuntime.free(p_names);
		globalThis['godotWebGPUShaderStats'] = {
			'baked': p_baked,
			'precompiled': p_precompiled,
			'cached': p_cached,
			'translated': p_translated,
			'specialized': p_specialized,
			'translatedShaders': names.length ? names.split('\n') : [],
			'containerCreateMs': p_container_create_ms,
			'containerCreateCalls': p_container_create_calls,
			'containerStageLoopMs': p_container_stage_loop_ms,
			'containersParsed': p_containers,
			'spirvBytes': p_spirv_bytes,
			'wgslBytes': p_wgsl_bytes,
			'footerParseMs': p_footer_parse_ms,
		};
	},
};

autoAddDeps(GodotWebGPU, '$GodotWebGPU');
mergeInto(LibraryManager.library, GodotWebGPU);
