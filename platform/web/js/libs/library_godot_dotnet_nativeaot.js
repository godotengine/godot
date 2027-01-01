/**************************************************************************/
/*  library_godot_dotnet_nativeaot.js                                     */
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

/**
 * Emscripten JS PAL bindings required by .NET NativeAOT (browser-wasm)
 * when statically linked into Godot's WebAssembly binary without dotnet.js.
 */
const GodotDotNetNativeAot = {
	$GodotDotNetNativeAot: {
		timerHandle: 0,
	},

	SystemJS_RandomBytes__sig: 'ipi',
	SystemJS_RandomBytes: function (bufferPtr, bufferLength) {
		const start = bufferPtr >>> 0;
		const view = HEAPU8.subarray(start, start + bufferLength);
		for (let offset = 0; offset < bufferLength; offset += 65536) {
			const chunkLength = Math.min(bufferLength - offset, 65536);
			globalThis.crypto.getRandomValues(view.subarray(offset, offset + chunkLength));
		}
		return 0;
	},

	SystemJS_ScheduleBackgroundJob__deps: ['SystemJS_ExecuteBackgroundJobCallback'],
	SystemJS_ScheduleBackgroundJob: function () {
		globalThis.setTimeout(function () {
			_SystemJS_ExecuteBackgroundJobCallback();
		}, 0);
	},

	SystemJS_ScheduleFinalization__deps: ['SystemJS_ExecuteFinalizationCallback'],
	SystemJS_ScheduleFinalization: function () {
		globalThis.setTimeout(function () {
			_SystemJS_ExecuteFinalizationCallback();
		}, 0);
	},

	SystemJS_ScheduleTimer__deps: ['$GodotDotNetNativeAot', 'SystemJS_ExecuteTimerCallback'],
	SystemJS_ScheduleTimer: function (shortestDueTimeMs) {
		if (GodotDotNetNativeAot.timerHandle) {
			globalThis.clearTimeout(GodotDotNetNativeAot.timerHandle);
			GodotDotNetNativeAot.timerHandle = 0;
		}
		GodotDotNetNativeAot.timerHandle = globalThis.setTimeout(function () {
			GodotDotNetNativeAot.timerHandle = 0;
			_SystemJS_ExecuteTimerCallback();
		}, shortestDueTimeMs);
	},

	SystemJS_ScheduleDiagnosticServer: function (_timeoutMs) {
		// Diagnostic server is not supported in browser-wasm NativeAOT builds.
	},

	SystemJS_GetMethodName: function () {
		return 0;
	},

	__coreclr_wasm_rtlrestorecontext_tag: null,
};

mergeInto(LibraryManager.library, GodotDotNetNativeAot);
