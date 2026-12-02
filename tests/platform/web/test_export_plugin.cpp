/**************************************************************************/
/*  test_export_plugin.cpp                                                */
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

TEST_FORCE_LINK(test_export_plugin)

#ifdef TOOLS_ENABLED

#include "core/config/engine.h"
#include "core/io/dir_access.h"
#include "core/io/file_access.h"
#include "editor/export/editor_export.h"
#include "editor/export/editor_export_plugin.h"
#include "editor/file_system/editor_paths.h"
#include "scene/main/scene_tree.h"
#include "scene/main/window.h"
#include "tests/test_utils.h"

#include "modules/modules_enabled.gen.h"
#include "platform/web/export/export_plugin.h"

namespace TestWebExportPlugin {

TEST_CASE("[Editor][Web] Template zip entry paths are checked against zip-slip") {
	CHECK(EditorExportPlatformWeb::is_safe_template_path("godot.js"));
	CHECK(EditorExportPlatformWeb::is_safe_template_path("libgodot/godot.wasm"));
	CHECK(EditorExportPlatformWeb::is_safe_template_path("dir/..name/a..b"));

	CHECK_FALSE(EditorExportPlatformWeb::is_safe_template_path(""));
	CHECK_FALSE(EditorExportPlatformWeb::is_safe_template_path("C:/godot.js"));
	CHECK_FALSE(EditorExportPlatformWeb::is_safe_template_path("/etc/passwd"));
	CHECK_FALSE(EditorExportPlatformWeb::is_safe_template_path("..\\evil.js"));
	CHECK_FALSE(EditorExportPlatformWeb::is_safe_template_path("a\\b.js"));
	CHECK_FALSE(EditorExportPlatformWeb::is_safe_template_path("../evil.js"));
	CHECK_FALSE(EditorExportPlatformWeb::is_safe_template_path("a/../../evil.js"));
	CHECK_FALSE(EditorExportPlatformWeb::is_safe_template_path("a/.."));
	CHECK_FALSE(EditorExportPlatformWeb::is_safe_template_path(".."));
}

class DotNetFeatureStubPlugin : public EditorExportPlugin {
public:
	bool provides_dotnet = true;

	String get_name() const override { return "DotNetFeatureStub"; }
	PackedStringArray _get_export_features(const Ref<EditorExportPlatform> &p_platform, bool p_debug) const override {
		REQUIRE(get_export_preset().is_valid());
		CHECK(get_export_preset()->get_platform() == p_platform);
		return provides_dotnet ? PackedStringArray({ "dotnet" }) : PackedStringArray();
	}
};

class WebExportProbe : public EditorExportPlatformWeb {
public:
	using EditorExportPlatformWeb::_rejects_csharp_pack;
};

struct ExportPluginFixture {
	EditorExport *owner = EditorExport::get_singleton();
	bool created = !owner;
	const bool was_host_instance = CoreGlobals::libgodot_host_instance;
	Ref<DotNetFeatureStubPlugin> plugin;

	ExportPluginFixture() {
		if (created) {
			owner = memnew(EditorExport);
		}
		plugin.instantiate();
		owner->add_export_plugin(plugin);
	}

	~ExportPluginFixture() {
		CoreGlobals::libgodot_host_instance = was_host_instance;
		owner->remove_export_plugin(plugin);
		if (created) {
			memdelete(owner);
		}
	}
};

TEST_CASE("[WebExport] Ordinary C# pack and patch exports require a host") {
	CHECK_FALSE(EditorExport::is_host_pack());
	ExportPluginFixture fixture;
	Ref<WebExportProbe> web_platform;
	web_platform.instantiate();
	Ref<EditorExportPreset> preset = web_platform->create_preset();

	CHECK(web_platform->export_pack(preset, true, "unused.pck") == ERR_UNAVAILABLE);
	CHECK(web_platform->export_zip(preset, true, "unused.zip") == ERR_UNAVAILABLE);
	CHECK(web_platform->export_pack_patch(preset, true, "unused.pck") == ERR_UNAVAILABLE);
	CHECK(web_platform->export_zip_patch(preset, true, "unused.zip") == ERR_UNAVAILABLE);

	CoreGlobals::libgodot_host_instance = true;
	CHECK_FALSE(web_platform->_rejects_csharp_pack(preset, true));
}

struct ExportProjectPaths {
	String previous_project = TestProjectSettingsInternalsAccessor::resource_path();
	String previous_cache = Engine::get_singleton()->get_shader_cache_path();

	explicit ExportProjectPaths(const String &p_project) {
		TestProjectSettingsInternalsAccessor::resource_path() = p_project;
		EditorPaths::create();
	}

	~ExportProjectPaths() {
		EditorPaths::free();
		TestProjectSettingsInternalsAccessor::resource_path() = previous_project;
		Engine::get_singleton()->set_shader_cache_path(previous_cache);
	}
};

TEST_CASE("[SceneTree][WebExport] Web export configuration checks the project's .NET feature for GDExtensions") {
	Error err;
	Ref<DirAccess> project = DirAccess::create_temp("web_export", false, &err);
	REQUIRE(err == OK);
	REQUIRE(project.is_valid());
	ExportProjectPaths paths(project->get_current_dir());
	ExportPluginFixture fixture;
	if (fixture.created) {
		SceneTree::get_singleton()->get_root()->add_child(fixture.owner);
	}
	Ref<EditorExportPlatformWeb> platform;
	platform.instantiate();
	Ref<EditorExportPreset> preset = platform->create_preset();
	const String template_path = project->get_current_dir().path_join("web.zip");
	REQUIRE(FileAccess::open(template_path, FileAccess::WRITE).is_valid());
	preset->set("custom_template/debug", template_path);
	preset->set("variant/extensions_support", true);
	const String unsupported = TTR("Exporting C#/.NET with GDExtensions is currently not supported.");
	String message;
	bool missing_templates = true;

	fixture.plugin->provides_dotnet = false;
	CHECK(platform->has_valid_export_configuration(preset, message, missing_templates, true));
	CHECK_FALSE(missing_templates);
	CHECK_FALSE(message.contains(unsupported));
	CHECK_FALSE(message.contains(TTR("Exporting to Web when using C#/.NET is experimental.")));

#ifdef MODULE_MONO_ENABLED
	fixture.plugin->provides_dotnet = true;
	CoreGlobals::libgodot_host_instance = true;
	message = String();
	CHECK_FALSE(platform->has_valid_export_configuration(preset, message, missing_templates, true));
	CHECK(message.strip_edges() == unsupported);
#endif
}

} // namespace TestWebExportPlugin

#endif // TOOLS_ENABLED
