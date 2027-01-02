/**************************************************************************/
/*  main_ios.mm                                                           */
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

#import "os_ios.h"

#include "core/profiling/profiling.h"
#import "drivers/apple_embedded/godot_app_delegate_apple_embedded.h"
#import "drivers/apple_embedded/main_utilities.h"
#include "main/main.h"

#import <UIKit/UIKit.h>

#include <cstdio>
#include <unistd.h>
#include <csignal>
#include <execinfo.h>
#include <cstdlib>
#include <cstring>

static OS_IOS *os = nullptr;


static void nrg_signal_handler(int sig) {
	fprintf(stderr, "NRG: SIGNAL %d\n", sig);
	void *frames[64];
	int n = backtrace(frames, 64);
	backtrace_symbols_fd(frames, n, STDERR_FILENO);
	fflush(stderr);
	_exit(128 + sig);
}
static void nrg_exception_handler(NSException *e) {
	fprintf(stderr, "NRG: NSException %s: %s\n", [[e name] UTF8String], [[e reason] UTF8String]);
	for (NSString *line in [e callStackSymbols]) {
		fprintf(stderr, "NRG:   %s\n", [line UTF8String]);
	}
	fflush(stderr);
}

int apple_embedded_main(int argc, char **argv) {
	// NRG Engine: capture stdout/stderr to Documents/nrg-engine.log so
	// launch failures can be diagnosed from the Files app.
	{
		NSArray *paths = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES);
		NSString *log_path = [paths.firstObject stringByAppendingPathComponent:@"nrg-engine.log"];
		FILE *log_file = fopen([log_path UTF8String], "a");
		if (log_file) {
			dup2(fileno(log_file), STDOUT_FILENO);
			dup2(fileno(log_file), STDERR_FILENO);
			setvbuf(stdout, nullptr, _IOLBF, 0);
			setvbuf(stderr, nullptr, _IOLBF, 0);
			fprintf(stderr, "NRG Engine: apple_embedded_main start\n");
			// NRG Engine: ensure Documents/Projects exists so the
			// Project Manager can create projects there.
			NSString *projects_dir = [paths.firstObject stringByAppendingPathComponent:@"Projects"];
			[[NSFileManager defaultManager] createDirectoryAtPath:projects_dir withIntermediateDirectories:YES attributes:nil error:nil];
			fprintf(stderr, "NRG: projects dir %s\n", [projects_dir UTF8String]);
			atexit([]() { fprintf(stderr, "NRG: atexit called\n"); fflush(stderr); });
			signal(SIGSEGV, nrg_signal_handler);
			signal(SIGABRT, nrg_signal_handler);
			signal(SIGBUS, nrg_signal_handler);
			signal(SIGILL, nrg_signal_handler);
			NSSetUncaughtExceptionHandler(nrg_exception_handler);
			fflush(stderr);
		}
	}
#if defined(VULKAN_ENABLED)
	//MoltenVK - enable full component swizzling support
	setenv("MVK_CONFIG_FULL_IMAGE_VIEW_SWIZZLE", "1", 1);
#endif

	fprintf(stderr, "NRG: before change_to_launch_dir\n");
	change_to_launch_dir(argv);
	fprintf(stderr, "NRG: after change_to_launch_dir\n");

	os = new OS_IOS();
	fprintf(stderr, "NRG: OS_IOS created\n");

	// We must override main when testing is enabled
	TEST_MAIN_OVERRIDE

	char *fargv[64];
	argc = process_args(argc, argv, fargv);
	fprintf(stderr, "NRG: process_args argc=%d\n", argc);
	for (int i = 0; i < argc; i++) { fprintf(stderr, "NRG: arg[%d]=%s\n", i, fargv[i]); }

	godot_init_profiler();

	{
		NSString *nrg_project = [[NSUserDefaults standardUserDefaults] stringForKey:@"nrg_open_project"];
		if (nrg_project.length > 0 && [[NSFileManager defaultManager] fileExistsAtPath:[nrg_project stringByAppendingPathComponent:@"project.godot"]]) {
			static char nrg_editor_arg[] = "--editor";
			static char nrg_path_arg[] = "--path";
			static char nrg_project_buf[1024];
			strncpy(nrg_project_buf, [nrg_project UTF8String], sizeof(nrg_project_buf) - 1);
			fargv[1] = nrg_editor_arg;
			fargv[2] = nrg_path_arg;
			fargv[3] = nrg_project_buf;
			argc = 4;
		}
	}
	fprintf(stderr, "NRG: before Main::setup\n");
	Error err = Main::setup(fargv[0], argc - 1, &fargv[1], false);
	fprintf(stderr, "NRG: Main::setup err=%d\n", (int)err);

	if (err != OK) {
		if (err == ERR_HELP) { // Returned by --help and --version, so success.
			return EXIT_SUCCESS;
		}
		return EXIT_FAILURE;
	}

	os->initialize_modules();
	fprintf(stderr, "NRG: modules initialized\n");

	return os->get_exit_code();
}

void apple_embedded_finish() {
	Main::cleanup();
	godot_cleanup_profiler();
	delete os;
}

// NRG Engine: tear the current Godot instance down and set it up again
// in the same process with new arguments (Project Manager <-> Editor,
// Play, restart). Returns false if setup fails; the caller then keeps
// the app alive on a dead view rather than crashing, and the user can
// force-quit. The OS object and the UIKit view/layer persist.
bool apple_embedded_relaunch(const List<String> &p_args) {
	// Capture before cleanup() clears it.
	String exec_path = OS::get_singleton()->get_executable_path();
	Main::cleanup();

	// Build a C argv: argv[0] is the executable path placeholder.
	if (exec_path.is_empty()) {
		exec_path = "NRG Engine";
	}
	Vector<CharString> storage;
	storage.push_back(exec_path.utf8());
	for (const String &arg : p_args) {
		storage.push_back(arg.utf8());
	}
	Vector<char *> argv;
	for (int i = 0; i < storage.size(); i++) {
		argv.push_back((char *)storage[i].get_data());
	}
	argv.push_back(nullptr);

	Error err = Main::setup(argv[0], storage.size() - 1, argv.ptrw() + 1, false);
	if (err != OK) {
		ERR_PRINT("NRG Engine: relaunch setup failed.");
		return false;
	}
	os->initialize_modules();
	Main::setup2();
	os->start();
	return true;
}
