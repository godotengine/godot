/**************************************************************************/
/*  libgodot_windows.cpp                                                  */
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

#include "os_windows.h"

#include "core/extension/godot_instance.h"
#include "core/extension/libgodot.h"
#include "main/main.h"

static int run_task(int p_argc, char *p_argv[]) {
	OS_Windows task_os(GetModuleHandle(nullptr));

	// 2dog: run the editor lifecycle in-process.
	Error err = Main::setup("libgodot", p_argc, p_argv);
	if (err != OK) {
		return (err == ERR_HELP) ? EXIT_SUCCESS : EXIT_FAILURE;
	}

	if (Main::start() == EXIT_SUCCESS) {
		task_os.run();
	} else {
		task_os.set_exit_code(EXIT_FAILURE);
	}
	Main::cleanup();

	return task_os.get_exit_code();
}

GDExtensionObjectPtr libgodot_create_godot_instance(int p_argc, char *p_argv[], GDExtensionInitializationFunction p_init_func) {
	return libgodot_desktop_create(p_argc, p_argv, p_init_func, [](int, char *[]) -> OS * { return new OS_Windows(GetModuleHandle(nullptr)); });
}

void libgodot_destroy_godot_instance(GDExtensionObjectPtr p_godot_instance) {
	libgodot_desktop_destroy(p_godot_instance);
}

int libgodot_import_project(const char *p_project_path, int p_extra_argc, const char *p_extra_argv[]) {
	return libgodot_desktop_import_project(p_project_path, p_extra_argc, p_extra_argv, run_task);
}

int libgodot_export_pack(const char *p_project_path, const char *p_preset, const char *p_output_path, int p_extra_argc, const char *p_extra_argv[]) {
	return libgodot_desktop_export_pack(p_project_path, p_preset, p_output_path, p_extra_argc, p_extra_argv, run_task);
}
