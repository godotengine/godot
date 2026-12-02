/**************************************************************************/
/*  host.c                                                                */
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

// C host for Linux shared-library lifecycle, project discovery and editor task tests.
#include "core/extension/gdextension_interface.gen.h"
#include "core/extension/libgodot.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { EVENT_PROJECT_SETTINGS = 1,
	EVENT_WORLD_INIT,
	EVENT_FRAME };

typedef struct {
	uint64_t d[8]; // Large enough for a Variant, String or StringName in any precision.
} Opaque;

static int failures = 0;
#define CHECK(m_cond) \
	do { \
		if (!(m_cond)) { \
			fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #m_cond); \
			failures++; \
		} \
	} while (0)

static GDExtensionInterfaceVariantCall variant_call;
static GDExtensionInterfaceVariantDestroy variant_destroy;
static GDExtensionInterfaceGetVariantFromTypeConstructor get_variant_from_type;
static GDExtensionInterfaceGetVariantToTypeConstructor get_variant_to_type;
static GDExtensionInterfaceVariantGetPtrDestructor get_ptr_destructor;
static GDExtensionInterfaceStringNewWithLatin1Chars string_new;
static GDExtensionInterfaceStringNameNewWithLatin1Chars string_name_new;
static GDExtensionInterfaceGlobalGetSingleton global_get_singleton;
static GDExtensionInterfaceRegisterLibgodotCallbacks register_libgodot_callbacks;
static GDExtensionInterfaceRegisterMainLoopCallbacks register_main_loop_callbacks;

static GDExtensionInterfaceStringToUtf8Chars string_to_utf8;
static bool load_settings_from_disk;
static int init_calls[2];
static int events[8];
static int event_count;
static int64_t seen_answer;
static int error_count;
static int bad_delta_error_count;

static void add_event(int p_event) {
	if (event_count < 8) {
		events[event_count++] = p_event;
	}
}

static void destroy_typed(GDExtensionVariantType p_type, void *p_value) {
	get_ptr_destructor(p_type)(p_value);
}

// Calls a method by name through the Variant API, which needs no method hashes. r_result may be NULL.
static void call_method(GDExtensionObjectPtr p_object, const char *p_method, Opaque *p_args, int p_argc, Opaque *r_result) {
	Opaque self, name, result;
	GDExtensionConstVariantPtr args[2] = { NULL, NULL };
	GDExtensionCallError error;
	for (int i = 0; i < p_argc; i++) {
		args[i] = &p_args[i];
	}
	get_variant_from_type(GDEXTENSION_VARIANT_TYPE_OBJECT)(&self, &p_object);
	string_name_new(&name, p_method, 0);
	variant_call(&self, &name, args, p_argc, &result, &error);
	CHECK(error.error == GDEXTENSION_CALL_OK);
	destroy_typed(GDEXTENSION_VARIANT_TYPE_STRING_NAME, &name);
	variant_destroy(&self);
	if (r_result) {
		*r_result = result;
	} else {
		variant_destroy(&result);
	}
}

static void make_string_variant(Opaque *r_variant, const char *p_text) {
	Opaque text;
	string_new(&text, p_text);
	get_variant_from_type(GDEXTENSION_VARIANT_TYPE_STRING)(r_variant, &text);
	destroy_typed(GDEXTENSION_VARIANT_TYPE_STRING, &text);
}

static GDExtensionObjectPtr get_project_settings(void) {
	Opaque name;
	string_name_new(&name, "ProjectSettings", 0);
	GDExtensionObjectPtr settings = global_get_singleton(&name);
	destroy_typed(GDEXTENSION_VARIANT_TYPE_STRING_NAME, &name);
	return settings;
}

static GDExtensionBool on_project_settings(void) {
	add_event(EVENT_PROJECT_SETTINGS);
	if (load_settings_from_disk) {
		return 0; // Load this project from disk.
	}

	Opaque args[2];
	int64_t answer = 42;
	make_string_variant(&args[0], "libgodot_host/answer");
	get_variant_from_type(GDEXTENSION_VARIANT_TYPE_INT)(&args[1], &answer);
	call_method(get_project_settings(), "set_setting", args, 2, NULL);
	variant_destroy(&args[0]);
	variant_destroy(&args[1]);
	return 1; // Handled: the fixture has no project.godot.
}

static void on_world_init(void) {
	add_event(EVENT_WORLD_INIT);

	Opaque args[1], result;
	make_string_variant(&args[0], "libgodot_host/answer");
	call_method(get_project_settings(), "get_setting", args, 1, &result);
	get_variant_to_type(GDEXTENSION_VARIANT_TYPE_INT)(&seen_answer, &result);
	variant_destroy(&args[0]);
	variant_destroy(&result);
}

static unsigned frame_count;

static void on_frame(void) {
	frame_count++;
	if (event_count > 0 && events[event_count - 1] == EVENT_WORLD_INIT) {
		add_event(EVENT_FRAME); // Only the first frame matters for ordering.
	}
}

static void on_level(void *p_userdata, GDExtensionInitializationLevel p_level) {
	(void)p_userdata;
	(void)p_level;
}

static GDExtensionBool init_common(int p_index, GDExtensionInterfaceGetProcAddress p_get_proc_address, GDExtensionClassLibraryPtr p_library, GDExtensionInitialization *r_initialization) {
	init_calls[p_index]++;
#define LOAD(m_var, m_name) m_var = (__typeof__(m_var))p_get_proc_address(m_name)
	LOAD(variant_call, "variant_call");
	LOAD(variant_destroy, "variant_destroy");
	LOAD(get_variant_from_type, "get_variant_from_type_constructor");
	LOAD(get_variant_to_type, "get_variant_to_type_constructor");
	LOAD(get_ptr_destructor, "variant_get_ptr_destructor");
	LOAD(string_new, "string_new_with_latin1_chars");
	LOAD(string_to_utf8, "string_to_utf8_chars");
	LOAD(string_name_new, "string_name_new_with_latin1_chars");
	LOAD(global_get_singleton, "global_get_singleton");
	LOAD(register_libgodot_callbacks, "register_libgodot_callbacks");
	LOAD(register_main_loop_callbacks, "register_main_loop_callbacks");
#undef LOAD

	GDExtensionLibGodotCallbacks libgodot_callbacks = { on_project_settings, on_world_init };
	register_libgodot_callbacks(p_library, &libgodot_callbacks);
	GDExtensionMainLoopCallbacks loop_callbacks = { NULL, NULL, on_frame };
	register_main_loop_callbacks(p_library, &loop_callbacks);

	r_initialization->minimum_initialization_level = GDEXTENSION_INITIALIZATION_CORE;
	r_initialization->userdata = NULL;
	r_initialization->initialize = on_level;
	r_initialization->deinitialize = on_level;
	return 1;
}

static GDExtensionBool init_a(GDExtensionInterfaceGetProcAddress p_get_proc_address, GDExtensionClassLibraryPtr p_library, GDExtensionInitialization *r_initialization) {
	return init_common(0, p_get_proc_address, p_library, r_initialization);
}

static GDExtensionBool init_b(GDExtensionInterfaceGetProcAddress p_get_proc_address, GDExtensionClassLibraryPtr p_library, GDExtensionInitialization *r_initialization) {
	return init_common(1, p_get_proc_address, p_library, r_initialization);
}

static void on_error(void *p_userdata, const char *p_function, const char *p_file, int p_line, const char *p_error, const char *p_message, bool p_editor_notify, int p_type) {
	(void)p_userdata;
	(void)p_function;
	(void)p_file;
	(void)p_line;
	(void)p_editor_notify;
	(void)p_type;
	error_count++;
	if ((p_error && strstr(p_error, "delta")) || (p_message && strstr(p_message, "delta"))) {
		bad_delta_error_count++;
	}
}

static bool call_bool(GDExtensionObjectPtr p_object, const char *p_method, Opaque *p_args, int p_argc) {
	Opaque result;
	bool value = false;
	call_method(p_object, p_method, p_args, p_argc, &result);
	get_variant_to_type(GDEXTENSION_VARIANT_TYPE_BOOL)(&value, &result);
	variant_destroy(&result);
	return value;
}

// One create, start, iterate, destroy cycle. Checks callback order and the overridden setting.
static void run_session(char *p_argv[], int p_argc, GDExtensionInitializationFunction p_init) {
	event_count = 0;
	seen_answer = 0;

	GDExtensionObjectPtr instance = libgodot_create_godot_instance(p_argc, p_argv, p_init);
	CHECK(instance != NULL);
	if (!instance) {
		return;
	}
	CHECK(event_count == 1 && events[0] == EVENT_PROJECT_SETTINGS);

	CHECK(call_bool(instance, "start", NULL, 0));
	CHECK(event_count == 2 && events[1] == EVENT_WORLD_INIT);
	CHECK(seen_answer == 42);

	CHECK(!call_bool(instance, "iteration", NULL, 0));
	CHECK(event_count == 3 && events[2] == EVENT_FRAME);

	// A bad delta is logged and ignored: it must not report a quit request.
	const int errors_before = error_count;
	const int bad_deltas_before = bad_delta_error_count;
	const unsigned frames_before = frame_count;
	const double bad_deltas[] = { -1.0, NAN, INFINITY };
	for (int i = 0; i < 3; i++) {
		double value = bad_deltas[i];
		Opaque delta;
		get_variant_from_type(GDEXTENSION_VARIANT_TYPE_FLOAT)(&delta, &value);
		CHECK(!call_bool(instance, "iteration_with_delta", &delta, 1));
		variant_destroy(&delta);
		CHECK(frame_count == frames_before);
	}
	CHECK(error_count >= errors_before + 3);
	CHECK(bad_delta_error_count >= bad_deltas_before + 3);
	CHECK(!call_bool(instance, "iteration", NULL, 0));
	CHECK(frame_count > frames_before);

	// A pointer that is not the live instance is reported and leaves the instance running.
	const int errors_before_bogus = error_count;
	libgodot_destroy_godot_instance((GDExtensionObjectPtr)&errors_before);
	CHECK(error_count > errors_before_bogus);
	CHECK(!call_bool(instance, "iteration", NULL, 0));

	libgodot_destroy_godot_instance(instance);
}

static int check_project_path(char *p_path, char *p_expected, int p_task_error) {
	load_settings_from_disk = true;
	char *args[] = { "libgodot_host", "--headless", "--audio-driver", "Dummy", "--path", p_path };
	GDExtensionObjectPtr instance = libgodot_create_godot_instance(6, args, init_b);
	CHECK(instance != NULL);
	if (!instance) {
		return 1;
	}
	Opaque arg, result, path;
	make_string_variant(&arg, "res://project.godot");
	call_method(get_project_settings(), "globalize_path", &arg, 1, &result);
	get_variant_to_type(GDEXTENSION_VARIANT_TYPE_STRING)(&path, &result);
	char actual[PATH_MAX] = { 0 };
	CHECK(string_to_utf8(&path, actual, sizeof(actual) - 1) < sizeof(actual));
	CHECK(strcmp(actual, p_expected) == 0);
	destroy_typed(GDEXTENSION_VARIANT_TYPE_STRING, &path);
	variant_destroy(&arg);
	variant_destroy(&result);

	CHECK(libgodot_export_pack(p_path, "Web", "out.pck", 0, NULL) == p_task_error);
	CHECK(libgodot_import_project(p_path, 0, NULL) == p_task_error);
	libgodot_destroy_godot_instance(instance);
	return failures != 0;
}

static int check_export(char *p_project, char *p_output, int p_task_error) {
	const char *invalid[] = { "--audio-driver", NULL };
	CHECK(libgodot_export_pack(NULL, "Web", p_output, 0, NULL) == p_task_error);
	CHECK(libgodot_export_pack(p_project, NULL, p_output, 0, NULL) == p_task_error);
	CHECK(libgodot_export_pack(p_project, "Web", NULL, 0, NULL) == p_task_error);
	CHECK(libgodot_export_pack(p_project, "Web", p_output, -1, NULL) == p_task_error);
	CHECK(libgodot_export_pack(p_project, "Web", p_output, 1, NULL) == p_task_error);
	CHECK(libgodot_export_pack(p_project, "Web", p_output, 2, invalid) == p_task_error);
	CHECK(libgodot_import_project(NULL, 0, NULL) == p_task_error);
	CHECK(libgodot_import_project(p_project, -1, NULL) == p_task_error);
	CHECK(libgodot_import_project(p_project, 1, NULL) == p_task_error);
	CHECK(libgodot_import_project(p_project, 2, invalid) == p_task_error);

	const char *args[] = { "--audio-driver", "Dummy", "--libgodot-test-argument" };
	const int expected = p_task_error == -1 ? -1 : 0;
	CHECK(libgodot_import_project(p_project, 2, args) == expected);
	CHECK(libgodot_export_pack(p_project, "Web", p_output, 3, args) == expected);
	return failures != 0;
}

int main(int p_argc, char **p_argv) {
	if (p_argc == 5) {
		const int task_error = strcmp(p_argv[4], "editor") == 0 ? EXIT_FAILURE : -1;
		if (strcmp(p_argv[1], "--project-path") == 0) {
			return check_project_path(p_argv[2], p_argv[3], task_error);
		}
		if (strcmp(p_argv[1], "--export") == 0) {
			return check_export(p_argv[2], p_argv[3], task_error);
		}
	}
	CHECK(p_argc == 1);
	char fixture[] = "/tmp/libgodot_host_XXXXXX"; // Stays empty: there is no project.godot.
	CHECK(mkdtemp(fixture) != NULL);
	char *argv[] = { "libgodot_host", "--headless", "--audio-driver", "Dummy", "--path", fixture };
	const int argc = (int)(sizeof(argv) / sizeof(argv[0]));

	libgodot_set_error_callback(on_error, NULL);

	// Invalid arguments fail without touching the engine.
	CHECK(libgodot_create_godot_instance(0, argv, init_a) == NULL);
	CHECK(libgodot_create_godot_instance(1, NULL, init_a) == NULL);

	// A failed setup (--path without a value) must leave the process able to create an instance.
	char *bad_argv[] = { "libgodot_host", "--headless", "--path" };
	CHECK(libgodot_create_godot_instance(3, bad_argv, init_a) == NULL);

	run_session(argv, argc, init_b);
	CHECK(init_calls[1] == 1);

	// Create twice in one process.
	run_session(argv, argc, init_b);
	CHECK(init_calls[1] == 2);

	libgodot_set_error_callback(NULL, NULL);
	rmdir(fixture);
	if (failures) {
		fprintf(stderr, "%d check(s) failed\n", failures);
		return 1;
	}
	printf("libgodot host: all checks passed\n");
	return 0;
}
