// SPDX-License-Identifier: MIT
// 2dog: this file is part of https://2dog.dev

#include "display_server_web.h"
#include "godot_js.h"
#include "gpu_frame_pacing.h"
#include "os_web.h"

#include "core/core_globals.h"
#include "core/profiling/profiling.h"

#include "core/config/engine.h"
#include "core/extension/godot_instance.h"
#include "core/extension/libgodot.h"
#include "core/io/resource_loader.h"
#include "core/os/os.h"
#include "core/string/print_string.h"
#include "core/variant/variant.h"
#include "main/main.h"
#include "servers/rendering/rendering_server_globals.h"

#include <emscripten/emscripten.h>

#include <cstdlib>

static OS_Web *os = nullptr;

static GodotInstance *instance = nullptr;
static GpuFramePacing pacing;
static uint64_t last_frame_usec = 0;
#ifndef PROXY_TO_PTHREAD_ENABLED
uint64_t target_ticks = 0;
#endif

static void print_web_header() {
	char *emscripten_version_char = godot_js_emscripten_get_version();
	String emscripten_version = vformat("Emscripten %s", emscripten_version_char);
	// 2dog: this value is allocated outside Godot's memory API.
	free(emscripten_version_char);

	String thread_support = OS::get_singleton()->has_feature("threads")
			? "multi-threaded"
			: "single-threaded";
	String extensions_support = OS::get_singleton()->has_feature("web_extensions")
			? "GDExtension support"
			: "no GDExtension support";

	Vector<String> build_configuration = { emscripten_version, thread_support, extensions_support };
	print_line(vformat("Build configuration: %s.", String(", ").join(build_configuration)));
}

GDExtensionObjectPtr libgodot_create_godot_instance(int p_argc, char *p_argv[], GDExtensionInitializationFunction p_init_func) {
	ERR_FAIL_COND_V_MSG(instance != nullptr, nullptr, "Only one Godot instance may be created at a time.");
	ERR_FAIL_COND_V_MSG(p_argc < 1 || p_argv == nullptr || p_argv[0] == nullptr, nullptr, "libgodot_create_godot_instance needs at least the program name in argv.");

	godot_init_profiler();

	// 2dog: retain process metadata across restarts; each engine lifetime needs a fresh canvas.
	CoreGlobals::global_init_func_libgodot = p_init_func;
	CoreGlobals::engine_reinit_enabled = true;
	CoreGlobals::libgodot_host_instance = true;
	pacing = GpuFramePacing();
	last_frame_usec = 0;
#ifndef PROXY_TO_PTHREAD_ENABLED
	target_ticks = 0;
#endif

	os = new OS_Web();

	if (Main::setup(p_argv[0], p_argc - 1, &p_argv[1], false) == OK) {
		instance = memnew(GodotInstance);
		if (instance->initialize()) {
			print_web_header();

			// 2dog: embedded web hosts may provide resources outside the project pack.
			ResourceLoader::set_abort_on_missing_resources(false);

			return static_cast<GDExtensionObjectPtr>(instance);
		}
		memdelete(instance);
		instance = nullptr;
		Main::cleanup();
	}

	delete os;
	os = nullptr;
	CoreGlobals::global_init_func_libgodot = nullptr;
	CoreGlobals::libgodot_host_instance = false;
	godot_cleanup_profiler();
	return nullptr;
}

void libgodot_destroy_godot_instance(GDExtensionObjectPtr p_godot_instance) {
	ERR_FAIL_COND_MSG(instance == nullptr || instance != static_cast<GodotInstance *>(p_godot_instance),
			"libgodot_destroy_godot_instance needs the instance returned by libgodot_create_godot_instance.");

	instance->stop();
	memdelete(instance);
	instance = nullptr;
	Main::cleanup();
	delete os;
	os = nullptr;
	CoreGlobals::global_init_func_libgodot = nullptr;
	CoreGlobals::libgodot_host_instance = false;
	godot_cleanup_profiler();
#ifndef PROXY_TO_PTHREAD_ENABLED
	target_ticks = 0;
#endif
}

static GDExtensionBool web_iteration(double p_delta_seconds) {
	ERR_FAIL_NULL_V(instance, true);
	ERR_FAIL_NULL_V(os, true);
	ERR_FAIL_NULL_V(DisplayServerWeb::get_singleton(), true);
	[[maybe_unused]] const bool automatic = p_delta_seconds < 0.0;
#ifndef PROXY_TO_PTHREAD_ENABLED
	uint64_t current_ticks = os->get_ticks_usec();
#endif

	bool force_draw = DisplayServerWeb::get_singleton()->check_size_force_redraw();
	if (force_draw) {
		Main::force_redraw();
#ifndef PROXY_TO_PTHREAD_ENABLED
	} else if (automatic && current_ticks < target_ticks) {
		return false;
#endif
	}

#ifndef PROXY_TO_PTHREAD_ENABLED
	int max_fps = Engine::get_singleton()->get_max_fps();
	if (automatic && max_fps > 0) {
		if (current_ticks - target_ticks > 1000000) {
			// 2dog: reset accumulated delay after focus loss.
			target_ticks = current_ticks;
		}
		target_ticks += (uint64_t)(1000000 / max_fps);
	}
#endif

	if (!pacing.begin_frame(automatic)) {
		return false;
	}

	const uint64_t iter_start = is_print_verbose_enabled() ? os->get_ticks_usec() : 0;
	const uint64_t phys_before = is_print_verbose_enabled() ? Engine::get_singleton()->get_physics_frames() : 0;
	const bool exit = os->main_loop_iterate(p_delta_seconds);

	if (is_print_verbose_enabled()) {
		const uint64_t iter_end = os->get_ticks_usec();
		if (pacing.complete_frames >= GpuFramePacing::BOOT_FRAMES && last_frame_usec > 0) {
			const uint64_t wall_usec = iter_end - last_frame_usec;
			const uint64_t cpu_usec = iter_end - iter_start;
			const uint64_t phys_steps = Engine::get_singleton()->get_physics_frames() - phys_before;
			const uint64_t pipe_skips = RSG::pipeline_skipped_draws - pacing.skipped_draws;
			if (wall_usec >= 40000 || cpu_usec >= 25000 || pipe_skips > 0) {
				const Main::FrameTimings &t = Main::last_frame_timings;
				print_line(vformat("WebGPU: slow frame #%d: wall=%.1fms cpu=%.1fms (phys=%d: script=%.1fms jolt=%.1fms, proc=%.1fms, render=%.1fms, tail=%.1fms) gpu_waits=%d pipe_skips=%d",
						(int)Engine::get_singleton()->get_process_frames(), wall_usec / 1000.0, cpu_usec / 1000.0,
						(int)phys_steps, t.phys_script_usec / 1000.0, t.phys_jolt_usec / 1000.0,
						t.process_usec / 1000.0, t.render_usec / 1000.0, t.tail_usec / 1000.0,
						(int)pacing.gpu_queue_skips, (int)pipe_skips));
			}
		}
		last_frame_usec = iter_end;
		pacing.gpu_queue_skips = 0;
	}

	// 2dog: the page's loading screen stays over the first complete frames, which still stall on shader compilation.
	if (pacing.end_frame()) {
		MAIN_THREAD_ASYNC_EM_ASM({ dispatchEvent(new CustomEvent('2dog:frame', { detail : $0 })); }, pacing.complete_frames);
	}
	return exit;
}

extern "C" LIBGODOT_API GDExtensionBool libgodot_web_iteration() {
	return web_iteration(-1.0);
}

extern "C" LIBGODOT_API GDExtensionBool libgodot_web_iteration_with_delta(double p_delta_seconds) {
	ERR_FAIL_COND_V_MSG(!Math::is_finite(p_delta_seconds) || p_delta_seconds < 0.0, false, "Iteration delta must be finite and nonnegative.");
	return web_iteration(p_delta_seconds);
}
