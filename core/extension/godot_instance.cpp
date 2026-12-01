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
#include "core/extension/gdextension_manager.h"
#include "core/object/class_db.h"
#include "core/os/main_loop.h"
#include "core/os/os.h"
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
