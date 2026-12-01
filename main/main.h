/**************************************************************************/
/*  main.h                                                                */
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

#pragma once

#include "core/os/thread.h"
#include "core/typedefs.h"

template <typename T>
class Vector;

class Main {
	enum CLIOptionAvailability {
		CLI_OPTION_AVAILABILITY_EDITOR,
		CLI_OPTION_AVAILABILITY_TEMPLATE_DEBUG,
		CLI_OPTION_AVAILABILITY_TEMPLATE_RELEASE,
		CLI_OPTION_AVAILABILITY_TEMPLATE_UNSAFE,
		CLI_OPTION_AVAILABILITY_HIDDEN,
	};

	static void print_header(bool p_rich);
	static void print_help_copyright(const char *p_notice);
	static void print_help_title(const char *p_title);
	static void print_help_option(const char *p_option, const char *p_description, CLIOptionAvailability p_availability = CLI_OPTION_AVAILABILITY_TEMPLATE_RELEASE);
	static String format_help_option(const char *p_option);
	static void print_help(const char *p_binary);
	static void cleanup_setup_phase();
	static void cleanup_servers_phase();
	static uint64_t last_ticks;
	static uint32_t hide_print_fps_attempts;
	static uint32_t frames;
	static uint32_t frame;
	static bool force_redraw_requested;
	static int iterating;

public:
	static bool is_cmdline_tool();
#ifdef TOOLS_ENABLED
	enum CLIScope {
		CLI_SCOPE_TOOL, // Editor and project manager.
		CLI_SCOPE_PROJECT,
	};
	static const Vector<String> &get_forwardable_cli_arguments(CLIScope p_scope);
#endif

	static int test_entrypoint(int argc, char *argv[], bool &tests_need_run);
	static Error setup(const char *execpath, int argc, char *argv[], bool p_second_phase = true);
	static Error setup2(bool p_show_boot_logo = true); // The thread calling setup2() will effectively become the main thread.
	static String get_locale_override();
	static void setup_boot_logo();
	static Error test_setup();
	static void test_cleanup();
	static int start();

	static bool iteration(double p_delta_seconds = -1.0);
	static void force_redraw();

	struct FrameTimings {
		uint64_t phys_script_usec = 0;
		uint64_t phys_jolt_usec = 0;
		uint64_t process_usec = 0;
		uint64_t render_usec = 0;
		uint64_t tail_usec = 0;
	};
	static FrameTimings last_frame_timings;

	static bool is_iterating();

	static void cleanup(bool p_force = false);
};

// 2dog: WebGPU frame pacing shared by both web entry points. begin_frame() returns false when an automatic frame
// should be skipped; end_frame() returns true when a complete frame was counted during boot.
struct GpuFramePacing {
	static constexpr uint32_t BOOT_FRAMES = 8;

	bool waiting_for_pipelines = false;
	uint32_t gpu_queue_skips = 0;
	uint32_t complete_frames = 0;
	uint64_t skipped_draws = 0;

	bool begin_frame(bool p_automatic);
	bool end_frame();
};

// Test main override is for the testing behavior.
#define TEST_MAIN_OVERRIDE \
	bool run_test = false; \
	int return_code = Main::test_entrypoint(argc, argv, run_test); \
	if (run_test) { \
		godot_cleanup_profiler(); \
		return return_code; \
	}

#define TEST_MAIN_PARAM_OVERRIDE(argc, argv) \
	bool run_test = false; \
	int return_code = Main::test_entrypoint(argc, argv, run_test); \
	if (run_test) { \
		godot_cleanup_profiler(); \
		return return_code; \
	}
