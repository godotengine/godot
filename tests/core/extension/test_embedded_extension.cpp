/**************************************************************************/
/*  test_embedded_extension.cpp                                           */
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

#include "tests/test_macros.h"

TEST_FORCE_LINK(test_embedded_extension)

#include "core/core_globals.h"
#include "core/extension/gdextension_library_loader.h"
#include "core/extension/gdextension_manager.h"
#include "core/io/dir_access.h"
#include "core/io/file_access.h"
#include "core/os/os.h"

namespace TestEmbeddedExtension {

static int initialize_calls = 0;
static int deinitialize_calls = 0;
static GDExtensionBool project_settings_callback() {
	return true;
}
static void world_init_callback() {}

static void level_initialize(void *, GDExtensionInitializationLevel) {
	initialize_calls++;
}

static void level_deinitialize(void *, GDExtensionInitializationLevel) {
	deinitialize_calls++;
}

static GDExtensionBool test_init(GDExtensionInterfaceGetProcAddress p_get_proc_address, GDExtensionClassLibraryPtr p_library, GDExtensionInitialization *r_initialization) {
	GDExtensionInterfaceRegisterLibgodotCallbacks register_callbacks = (GDExtensionInterfaceRegisterLibgodotCallbacks)p_get_proc_address("register_libgodot_callbacks");
	if (register_callbacks == nullptr) {
		return false;
	}
	const GDExtensionLibGodotCallbacks callbacks = { project_settings_callback, world_init_callback };
	register_callbacks(p_library, &callbacks);

	r_initialization->minimum_initialization_level = GDEXTENSION_INITIALIZATION_CORE;
	r_initialization->userdata = nullptr;
	r_initialization->initialize = level_initialize;
	r_initialization->deinitialize = level_deinitialize;
	return true;
}

TEST_CASE("[GDExtension] Embedded extension registers libgodot callbacks") {
	GDExtensionManager *manager = GDExtensionManager::get_singleton();
	REQUIRE(manager != nullptr);
	REQUIRE_FALSE(manager->is_extension_loaded("libgodot://main"));

	const GDExtensionInitializationFunction saved_init = CoreGlobals::global_init_func_libgodot;
	const int32_t saved_status = CoreGlobals::global_load_status_libgodot;
	initialize_calls = 0;
	deinitialize_calls = 0;

	CoreGlobals::global_init_func_libgodot = test_init;
	manager->load_embedded_extension();
	CHECK(CoreGlobals::global_load_status_libgodot == GDExtensionManager::LOAD_STATUS_OK);
	CHECK(CoreGlobals::global_project_settings_function != nullptr);
	CHECK(CoreGlobals::global_world_init_function != nullptr);
	CHECK(manager->is_extension_loaded("libgodot://main"));

	CHECK(manager->unload_extension("libgodot://main") == GDExtensionManager::LOAD_STATUS_OK);
	// Loading after startup initializes once per level the engine already reached (tests reach EDITOR with tools).
#ifdef TOOLS_ENABLED
	CHECK(initialize_calls == GDEXTENSION_INITIALIZATION_EDITOR + 1);
#else
	CHECK(initialize_calls == GDEXTENSION_INITIALIZATION_SCENE + 1);
#endif
	CHECK(deinitialize_calls == initialize_calls);

	CoreGlobals::global_init_func_libgodot = nullptr;
	manager->load_embedded_extension();
	CHECK(CoreGlobals::global_load_status_libgodot == GDExtensionManager::LOAD_STATUS_FAILED);
	CHECK(CoreGlobals::global_project_settings_function == nullptr);
	CHECK(CoreGlobals::global_world_init_function == nullptr);

	CoreGlobals::global_init_func_libgodot = saved_init;
	CoreGlobals::global_load_status_libgodot = saved_status;
}

TEST_CASE("[GDExtension] Resolve project and host dependencies before loading") {
	Error err;
	Ref<DirAccess> fixture = DirAccess::create_temp("gdextension_paths", false, &err);
	REQUIRE(err == OK);
	REQUIRE(fixture.is_valid());
	REQUIRE(fixture->make_dir("host") == OK);
	const String project = fixture->get_current_dir();
	const String host = project.path_join("host");
	const String config_path = project.path_join("test.gdextension");
	{
		Ref<FileAccess> config = FileAccess::open(config_path, FileAccess::WRITE);
		REQUIRE(config.is_valid());
		const String tag = OS::get_singleton()->get_identifier();
		config->store_string(vformat("[configuration]\nentry_symbol=\"init\"\ncompatibility_minimum=\"4.1\"\n"
									 "[libraries]\n%s=\"extension\"\n"
									 "[dependencies]\n%s={\"local\": \"\", \"bundled\": \"\", \"missing\": \"\"}\n",
				tag, tag));
	}
	for (const String &path : { project.path_join("local"), host.path_join("local"), host.path_join("bundled"), host.path_join("extension") }) {
		REQUIRE(FileAccess::open(path, FileAccess::WRITE).is_valid());
	}

	Ref<GDExtensionLibraryLoader> loader;
	loader.instantiate();
	REQUIRE(loader->parse_gdextension_file(config_path) == OK);
	String library;
	Vector<String> dependencies;
	loader->get_library_paths(host, library, dependencies);
	CHECK(library == host.path_join("extension"));
	REQUIRE(dependencies.size() == 3);
	CHECK(dependencies.has(project.path_join("local")));
	CHECK(dependencies.has(host.path_join("bundled")));
	CHECK(dependencies.has(project.path_join("missing")));
	CHECK_FALSE(FileAccess::exists(project.path_join("missing")));

	loader->get_library_paths(String(), library, dependencies);
	CHECK(library == project.path_join("extension"));
	CHECK(dependencies.has(project.path_join("bundled")));
}

} // namespace TestEmbeddedExtension
