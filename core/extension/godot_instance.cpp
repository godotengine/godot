/**************************************************************************/
/*  godot_instance.cpp                                                    */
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

#include "godot_instance.h"

#include "core/core_globals.h"
#include "core/error/error_macros.h"
#include "core/extension/gdextension_manager.h"
#include "core/extension/libgodot.h"
#include "core/object/class_db.h"
#include "core/os/main_loop.h"
#include "core/os/os.h"
#include "core/profiling/profiling.h"
#include "core/templates/vector.h"
#include "main/main.h"
#include "servers/display/display_server.h"

void GodotInstance::_bind_methods() {
	ClassDB::bind_method(D_METHOD("start"), &GodotInstance::start);
	ClassDB::bind_method(D_METHOD("is_started"), &GodotInstance::is_started);
	ClassDB::bind_method(D_METHOD("iteration"), &GodotInstance::iteration);
	ClassDB::bind_method(D_METHOD("iteration_with_delta", "delta_seconds"), &GodotInstance::iteration_with_delta);
	ClassDB::bind_method(D_METHOD("focus_in"), &GodotInstance::focus_in);
	ClassDB::bind_method(D_METHOD("focus_out"), &GodotInstance::focus_out);
	ClassDB::bind_method(D_METHOD("pause"), &GodotInstance::pause);
	ClassDB::bind_method(D_METHOD("resume"), &GodotInstance::resume);
}

GodotInstance::GodotInstance() {
}

GodotInstance::~GodotInstance() {
}

bool GodotInstance::initialize() {
	if (CoreGlobals::global_load_status_libgodot == GDExtensionManager::LoadStatus::LOAD_STATUS_OK) {
		print_verbose("Godot Instance: embedded extension loaded successfully.");
		return true;
	}
	print_verbose("Godot Instance: embedded extension failed to load.");
	return false;
}

bool GodotInstance::start() {
	print_verbose("GodotInstance::start()");
	ERR_FAIL_COND_V_MSG(start_attempted, false, "GodotInstance may only be started once.");
	start_attempted = true;

	Error err = Main::setup2();
	if (err != OK) {
		return false;
	}
	started = Main::start() == EXIT_SUCCESS;
	if (started) {
		if (OS::get_singleton()->get_main_loop()) {
			OS::get_singleton()->get_main_loop()->initialize();
		}
		// 2dog: register hidden windows as additional outputs so display servers keep presenting.
		if (OS::get_singleton()->is_hidden_window() && DisplayServer::get_singleton()) {
			DisplayServer::get_singleton()->register_additional_output(this);
		}
	}
	return started;
}

bool GodotInstance::is_started() {
	return started;
}

bool GodotInstance::iteration() {
	return _iteration(-1.0);
}

bool GodotInstance::iteration_with_delta(double p_delta_seconds) {
	ERR_FAIL_COND_V_MSG(!Math::is_finite(p_delta_seconds) || p_delta_seconds < 0.0, false, "Iteration delta must be finite and nonnegative.");
	return _iteration(p_delta_seconds);
}

bool GodotInstance::_iteration(double p_delta_seconds) {
	ERR_FAIL_COND_V_MSG(!started, true, "GodotInstance must be started before iteration.");

	DisplayServer::get_singleton()->process_events();
	return Main::iteration(p_delta_seconds);
}

void GodotInstance::stop() {
	print_verbose("GodotInstance::stop()");
	if (started) {
		// 2dog: paired with the --hidden-window registration in start().
		if (OS::get_singleton()->is_hidden_window() && DisplayServer::get_singleton()) {
			DisplayServer::get_singleton()->unregister_additional_output(this);
		}
		if (OS::get_singleton()->get_main_loop()) {
			OS::get_singleton()->get_main_loop()->finalize();
		}
	}
	started = false;
}

void GodotInstance::focus_out() {
	print_verbose("GodotInstance::focus_out()");
	if (started) {
		if (OS::get_singleton()->get_main_loop()) {
			OS::get_singleton()->get_main_loop()->notification(MainLoop::NOTIFICATION_APPLICATION_FOCUS_OUT);
		}
	}
}

void GodotInstance::focus_in() {
	print_verbose("GodotInstance::focus_in()");
	if (started) {
		if (OS::get_singleton()->get_main_loop()) {
			OS::get_singleton()->get_main_loop()->notification(MainLoop::NOTIFICATION_APPLICATION_FOCUS_IN);
		}
	}
}

void GodotInstance::pause() {
	print_verbose("GodotInstance::pause()");
	if (started) {
		if (OS::get_singleton()->get_main_loop()) {
			OS::get_singleton()->get_main_loop()->notification(MainLoop::NOTIFICATION_APPLICATION_PAUSED);
		}
	}
}

void GodotInstance::resume() {
	print_verbose("GodotInstance::resume()");
	if (started) {
		if (OS::get_singleton()->get_main_loop()) {
			OS::get_singleton()->get_main_loop()->notification(MainLoop::NOTIFICATION_APPLICATION_RESUMED);
		}
	}
}

#ifdef LIBGODOT_ENABLED

// 2dog: the error callback lives here because GodotInstance is always linked; a standalone object is dropped.
static libgodot_error_callback error_callback = nullptr;
static void *error_callback_userdata = nullptr;

static void forward_error(void *, const char *p_function, const char *p_file, int p_line, const char *p_error, const char *p_message, bool p_editor_notify, ErrorHandlerType p_type) {
	error_callback(error_callback_userdata, p_function, p_file, p_line, p_error, p_message, p_editor_notify, (int)p_type);
}

static ErrorHandlerList error_handler = { forward_error, nullptr, nullptr };

void libgodot_set_error_callback(libgodot_error_callback p_callback, void *p_userdata) {
	// 2dog: handlers run under the same global lock, so none is in flight once this returns.
	remove_error_handler(&error_handler);
	error_callback = p_callback;
	error_callback_userdata = p_userdata;
	if (p_callback) {
		add_error_handler(&error_handler);
	}
}

#if defined(WINDOWS_ENABLED) || defined(LINUXBSD_ENABLED) || defined(MACOS_ENABLED)

static OS *embedded_os = nullptr;
static GodotInstance *embedded_instance = nullptr;

// 2dog: keep ClassDB valid for later engine instances; never load a previous host's extension.
static void set_embedded_globals(GDExtensionInitializationFunction p_init_func, bool p_host_instance) {
	CoreGlobals::global_init_func_libgodot = p_init_func;
	CoreGlobals::engine_reinit_enabled = true;
	CoreGlobals::libgodot_host_instance = p_host_instance;
}

GDExtensionObjectPtr libgodot_desktop_create(int p_argc, char *p_argv[], GDExtensionInitializationFunction p_init_func, LibGodotCreateOS p_create_os) {
	ERR_FAIL_COND_V_MSG(embedded_instance != nullptr, nullptr, "Only one Godot Instance may be created at a time.");
	ERR_FAIL_COND_V_MSG(p_argc < 1 || p_argv == nullptr || p_argv[0] == nullptr, nullptr, "libgodot_create_godot_instance needs at least the program name in argv.");

	godot_init_profiler();
	set_embedded_globals(p_init_func, true);

	embedded_os = p_create_os(p_argc, p_argv);

	if (Main::setup(p_argv[0], p_argc - 1, p_argc > 1 ? &p_argv[1] : nullptr, false) == OK) {
		embedded_instance = memnew(GodotInstance);
		if (embedded_instance->initialize()) {
			return (GDExtensionObjectPtr)embedded_instance;
		}
		memdelete(embedded_instance);
		embedded_instance = nullptr;
		Main::cleanup();
	}

	delete embedded_os;
	embedded_os = nullptr;
	set_embedded_globals(nullptr, false);
	godot_cleanup_profiler();
	return nullptr;
}

void libgodot_desktop_destroy(GDExtensionObjectPtr p_godot_instance) {
	ERR_FAIL_COND_MSG(embedded_instance == nullptr || embedded_instance != (GodotInstance *)p_godot_instance,
			"libgodot_destroy_godot_instance needs the instance returned by libgodot_create_godot_instance.");

	embedded_instance->stop();
	memdelete(embedded_instance);
	embedded_instance = nullptr;
	Main::cleanup();
	delete embedded_os;
	embedded_os = nullptr;
	set_embedded_globals(nullptr, false);
	godot_cleanup_profiler();
}

#ifdef TOOLS_ENABLED
static bool _valid_extra_args(int p_argc, const char *p_argv[]) {
	if (p_argc < 0 || (p_argc > 0 && p_argv == nullptr)) {
		return false;
	}
	for (int i = 0; i < p_argc; i++) {
		if (p_argv[i] == nullptr) {
			return false;
		}
	}
	return true;
}
#endif

int libgodot_desktop_import_project(const char *p_project_path, int p_extra_argc, const char *p_extra_argv[], LibGodotRunTask p_run) {
#ifndef TOOLS_ENABLED
	return -1;
#else
	ERR_FAIL_NULL_V(p_project_path, EXIT_FAILURE);
	ERR_FAIL_COND_V_MSG(embedded_instance != nullptr || embedded_os != nullptr, EXIT_FAILURE,
			"libgodot_import_project cannot run while a Godot instance exists in this process.");
	ERR_FAIL_COND_V(!_valid_extra_args(p_extra_argc, p_extra_argv), EXIT_FAILURE);

	set_embedded_globals(nullptr, false);

	Vector<char *> argv = { const_cast<char *>("--headless"), const_cast<char *>("--import"), const_cast<char *>("--path"), const_cast<char *>(p_project_path) };
	for (int i = 0; i < p_extra_argc; i++) {
		argv.push_back(const_cast<char *>(p_extra_argv[i]));
	}
	return p_run(argv.size(), argv.ptrw());
#endif
}

int libgodot_desktop_export_pack(const char *p_project_path, const char *p_preset, const char *p_output_path, int p_extra_argc, const char *p_extra_argv[], LibGodotRunTask p_run) {
#ifndef TOOLS_ENABLED
	return -1;
#else
	ERR_FAIL_NULL_V(p_project_path, EXIT_FAILURE);
	ERR_FAIL_NULL_V(p_preset, EXIT_FAILURE);
	ERR_FAIL_NULL_V(p_output_path, EXIT_FAILURE);
	ERR_FAIL_COND_V_MSG(embedded_instance != nullptr || embedded_os != nullptr, EXIT_FAILURE,
			"libgodot_export_pack cannot run while a Godot instance exists in this process.");
	ERR_FAIL_COND_V(!_valid_extra_args(p_extra_argc, p_extra_argv), EXIT_FAILURE);

	set_embedded_globals(nullptr, false);

	// 2dog: an explicit --rendering-driver in the extra arguments keeps a window-less rendering device for the
	// shader baker.
	Vector<char *> argv = { const_cast<char *>("--headless"), const_cast<char *>("--export-pack"), const_cast<char *>(p_preset),
		const_cast<char *>(p_output_path), const_cast<char *>("--path"), const_cast<char *>(p_project_path) };
	for (int i = 0; i < p_extra_argc; i++) {
		argv.push_back(const_cast<char *>(p_extra_argv[i]));
	}
	// 2dog: the single writer of the host pack flag; EditorExport::is_host_pack() and GodotTools' ExportPlugin read it.
	argv.push_back(const_cast<char *>("++"));
	argv.push_back(const_cast<char *>("--2dog-host-pack"));
	return p_run(argv.size(), argv.ptrw());
#endif
}

#else // Web, iOS and Android have no in-process editor.

int libgodot_import_project(const char *, int, const char *[]) {
	return -1;
}

int libgodot_export_pack(const char *, const char *, const char *, int, const char *[]) {
	return -1;
}

#endif

#endif // LIBGODOT_ENABLED
