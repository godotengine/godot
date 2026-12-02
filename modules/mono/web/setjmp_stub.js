// 2dog: implement Emscripten 6's Wasm SjLj helpers for .NET 10's older Emscripten 3.1.56 linker,
// matching struct jmp_buf_impl { void *func_invocation_id; uint32_t label; } on wasm32.
const SetJmpStub = {
	__wasm_setjmp__sig: 'vpip',
	__wasm_setjmp: function (env, label, func_invocation_id) {
		HEAPU32[env >>> 2] = func_invocation_id >>> 0;
		HEAPU32[(env + 4) >>> 2] = label >>> 0;
	},

	__wasm_setjmp_test__sig: 'ipp',
	__wasm_setjmp_test: function (env, func_invocation_id) {
		return HEAPU32[env >>> 2] === (func_invocation_id >>> 0) ? HEAPU32[(env + 4) >>> 2] : 0;
	},
};

addToLibrary(SetJmpStub);
