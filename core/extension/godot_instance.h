/**************************************************************************/
/*  godot_instance.h                                                      */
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

#include "core/extension/gdextension_interface.gen.h"
#include "core/object/object.h"

class GodotInstance : public Object {
	GDCLASS(GodotInstance, Object);

	bool started = false;
	bool start_attempted = false;
	bool _iteration(double p_delta_seconds);

protected:
	static void _bind_methods();

public:
	GodotInstance();
	~GodotInstance();

	bool initialize();

	bool start();
	bool is_started();
	bool iteration();
	bool iteration_with_delta(double p_delta_seconds);
	void stop();

	void focus_out();
	void focus_in();
	void pause();
	void resume();
};

#if defined(LIBGODOT_ENABLED) && (defined(WINDOWS_ENABLED) || defined(LINUXBSD_ENABLED) || defined(MACOS_ENABLED))
class OS;

// 2dog: shared bodies of the desktop libgodot entry points; each platform only supplies how to create its OS
// and how to run one headless editor task.
typedef OS *(*LibGodotCreateOS)(int p_argc, char *p_argv[]);
typedef int (*LibGodotRunTask)(int p_argc, char *p_argv[]);

GDExtensionObjectPtr libgodot_desktop_create(int p_argc, char *p_argv[], GDExtensionInitializationFunction p_init_func, LibGodotCreateOS p_create_os);
void libgodot_desktop_destroy(GDExtensionObjectPtr p_godot_instance);
int libgodot_desktop_import_project(const char *p_project_path, int p_extra_argc, const char *p_extra_argv[], LibGodotRunTask p_run);
int libgodot_desktop_export_pack(const char *p_project_path, const char *p_preset, const char *p_output_path, int p_extra_argc, const char *p_extra_argv[], LibGodotRunTask p_run);
#endif
