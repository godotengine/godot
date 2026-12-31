/**************************************************************************/
/*  shader_baker_export_plugin.cpp                                        */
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

#include "shader_baker_export_plugin.h"

#include "core/config/engine.h"
#include "core/config/project_settings.h"
#include "core/io/dir_access.h"
#include "core/string/string_builder.h"
#include "core/version.h"
#include "editor/editor_node.h"
#include "scene/3d/label_3d.h"
#include "scene/3d/sprite_3d.h"
#include "servers/rendering/renderer_rd/renderer_scene_render_rd.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/rendering_shader_container.h"

// Ensure that AlphaCut is the same between the two classes so we can share the code to detect transparency.
static_assert(ENUM_MEMBERS_EQUAL(SpriteBase3D::ALPHA_CUT_DISABLED, Label3D::ALPHA_CUT_DISABLED));
static_assert(ENUM_MEMBERS_EQUAL(SpriteBase3D::ALPHA_CUT_DISCARD, Label3D::ALPHA_CUT_DISCARD));
static_assert(ENUM_MEMBERS_EQUAL(SpriteBase3D::ALPHA_CUT_OPAQUE_PREPASS, Label3D::ALPHA_CUT_OPAQUE_PREPASS));
static_assert(ENUM_MEMBERS_EQUAL(SpriteBase3D::ALPHA_CUT_HASH, Label3D::ALPHA_CUT_HASH));
static_assert(ENUM_MEMBERS_EQUAL(SpriteBase3D::ALPHA_CUT_MAX, Label3D::ALPHA_CUT_MAX));

String ShaderBakerExportPlugin::get_name() const {
	return "ShaderBaker";
}

bool ShaderBakerExportPlugin::_is_active(const Vector<String> &p_features) const {
	// Shader baker should only work when a RendererRD driver is active, as the embedded shaders won't be found otherwise.
	return RendererSceneRenderRD::get_singleton() != nullptr && RendererRD::MaterialStorage::get_singleton() != nullptr && p_features.has("shader_baker");
}

bool ShaderBakerExportPlugin::_initialize_container_format(const Ref<EditorExportPlatform> &p_platform, const Ref<EditorExportPreset> &p_preset) {
	shader_container_driver = p_preset->get_project_setting("rendering/rendering_device/driver");
	ERR_FAIL_COND_V_MSG(shader_container_driver.is_empty(), false, "Invalid `rendering/rendering_device/driver` setting, disabling shader baking.");

	for (Ref<ShaderBakerExportPluginPlatform> platform : platforms) {
		if (platform->matches_driver(shader_container_driver)) {
			shader_container_format = platform->create_shader_container_format(p_platform, p_preset);
			ERR_FAIL_NULL_V_MSG(shader_container_format, false, "Unable to create shader container format for the export platform.");
			return true;
		}
	}

	return false;
}

void ShaderBakerExportPlugin::_cleanup_container_format() {
	if (shader_container_format != nullptr) {
		memdelete(shader_container_format);
		shader_container_format = nullptr;
	}
}

bool ShaderBakerExportPlugin::_initialize_cache_directory() {
	shader_cache_export_path = get_export_base_path().path_join("shader_baker").path_join(shader_cache_platform_name).path_join(shader_container_driver);

	if (!DirAccess::dir_exists_absolute(shader_cache_export_path)) {
		Error err = DirAccess::make_dir_recursive_absolute(shader_cache_export_path);
		ERR_FAIL_COND_V_MSG(err != OK, false, "Can't create shader cache folder for exporting.");
	}

	return true;
}

static constexpr const char *SHADER_RESOURCE_INDEX_HEADER = "GODOT_SHADER_RESOURCE_INDEX_V1";

bool ShaderBakerExportPlugin::_ensure_cache_ready() {
	if (!cache_dir_initialized) {
		if (get_export_base_path().is_empty() || !_initialize_cache_directory()) {
			return false;
		}
		cache_dir_initialized = true;
		_load_resource_shader_index();
		for (const Pair<ShaderRD *, RID> &pair : pending_embedded_shaders) {
			if (pair.first != nullptr && pair.first->version_is_valid(pair.second)) {
				_customize_shader_version(pair.first, pair.second);
			}
		}
		pending_embedded_shaders.clear();
	}
	return true;
}

void ShaderBakerExportPlugin::_load_resource_shader_index() {
	resource_shader_index.clear();
	resource_shader_index_loaded = false;
	if (get_export_base_path().is_empty()) {
		return;
	}
	String index_path = get_export_base_path().path_join("shader_resource_index");
	if (!FileAccess::exists(index_path)) {
		return;
	}
	Ref<FileAccess> f = FileAccess::open(index_path, FileAccess::READ);
	if (f.is_null()) {
		return;
	}
	String header = f->get_line().strip_edges();
	if (header != SHADER_RESOURCE_INDEX_HEADER) {
		return;
	}
	const String driver_suffix = "." + shader_container_driver + ".cache";
	while (!f->eof_reached()) {
		String line = f->get_line();
		if (line.is_empty()) {
			continue;
		}
		Vector<String> fields = line.split("\t");
		if (fields.size() != 3) {
			continue;
		}
		const String &res_path = fields[0];
		const String &dep_md5 = fields[1].strip_edges();
		if (res_path.is_empty() || dep_md5.is_empty()) {
			continue;
		}
		ResourceShaderEntry entry;
		entry.dep_md5 = dep_md5;
		const String keys_csv = fields[2].strip_edges();
		if (!keys_csv.is_empty()) {
			entry.group_keys = keys_csv.split(",", false);
			entry.driver_cache_paths.resize(entry.group_keys.size());
			for (int i = 0; i < entry.group_keys.size(); i++) {
				entry.driver_cache_paths.write[i] = entry.group_keys[i] + driver_suffix;
			}
		}
		resource_shader_index[res_path] = entry;
	}
	resource_shader_index_loaded = true;
}

void ShaderBakerExportPlugin::_save_resource_shader_index() const {
	if (get_export_base_path().is_empty()) {
		return;
	}
	String index_path = get_export_base_path().path_join("shader_resource_index");
	String tmp_path = index_path + ".tmp";
	Ref<FileAccess> f = FileAccess::open(tmp_path, FileAccess::WRITE);
	if (f.is_null()) {
		ERR_PRINT("ShaderBaker: failed to open shader_resource_index for writing: " + tmp_path);
		return;
	}
	Vector<String> sorted_keys;
	sorted_keys.reserve(resource_shader_index.size());
	for (const KeyValue<String, ResourceShaderEntry> &E : resource_shader_index) {
		if (E.key.contains_char('\t') || E.key.contains_char('\n')) {
			continue;
		}
		if (!active_resource_paths.has(E.key) && !FileAccess::exists(E.key)) {
			continue;
		}
		sorted_keys.push_back(E.key);
	}
	sorted_keys.sort();

	f->store_line(SHADER_RESOURCE_INDEX_HEADER);
	for (int i = 0; i < sorted_keys.size(); i++) {
		const String &res_path = sorted_keys[i];
		const ResourceShaderEntry &entry = resource_shader_index[res_path];
		StringBuilder sb;
		sb.append(res_path);
		sb.append("\t");
		sb.append(entry.dep_md5);
		sb.append("\t");
		for (int j = 0; j < entry.group_keys.size(); j++) {
			if (j > 0) {
				sb.append(",");
			}
			sb.append(entry.group_keys[j]);
		}
		f->store_line(sb.as_string());
	}
	f->flush();
	f.unref();

	String abs_tmp = ProjectSettings::get_singleton()->globalize_path(tmp_path);
	String abs_dst = ProjectSettings::get_singleton()->globalize_path(index_path);
	if (FileAccess::exists(abs_dst)) {
		DirAccess::remove_absolute(abs_dst);
	}
	Error err = DirAccess::rename_absolute(abs_tmp, abs_dst);
	if (err != OK) {
		ERR_PRINT("ShaderBaker: failed to commit shader_resource_index: " + abs_dst);
	}
}

bool ShaderBakerExportPlugin::_try_load_valid_cached_group(ShaderRD *p_shader, int p_group, const String &p_cache_path, PackedByteArray &r_bytes) const {
	if (shader_cache_export_path.is_empty() || p_cache_path.is_empty()) {
		return false;
	}
	String full_path = shader_cache_export_path.path_join(p_cache_path);
	if (!FileAccess::exists(full_path)) {
		return false;
	}
	PackedByteArray bytes = FileAccess::get_file_as_bytes(full_path);
	if (bytes.size() < 12) {
		return false;
	}
	const uint8_t *ptr = bytes.ptr();
	if (memcmp(ptr, "GDSC", 4) != 0) {
		return false;
	}
	uint32_t file_version = 0;
	memcpy(&file_version, ptr + 4, sizeof(uint32_t));
	if (file_version != 4) {
		return false;
	}
	const LocalVector<int> &group_variants = p_shader->get_group_to_variants(p_group);
	uint32_t variant_count = 0;
	memcpy(&variant_count, ptr + 8, sizeof(uint32_t));
	if (variant_count != group_variants.size()) {
		return false;
	}
	int64_t offset = 12;
	for (uint32_t k = 0; k < variant_count; k++) {
		if (offset + 4 > bytes.size()) {
			return false;
		}
		uint32_t variant_size = 0;
		memcpy(&variant_size, ptr + offset, sizeof(uint32_t));
		offset += 4;
		if (offset + int64_t(variant_size) > bytes.size()) {
			return false;
		}
		int variant_id = group_variants[k];
		if (p_shader->is_variant_enabled(variant_id) && variant_size == 0) {
			return false;
		}
		offset += int64_t(variant_size);
	}
	if (offset != bytes.size()) {
		return false;
	}
	r_bytes = bytes;
	return true;
}

bool ShaderBakerExportPlugin::_try_load_valid_cached_group_without_shader(const String &p_cache_path, PackedByteArray &r_bytes) const {
	if (shader_cache_export_path.is_empty() || p_cache_path.is_empty()) {
		return false;
	}
	String full_path = shader_cache_export_path.path_join(p_cache_path);
	if (!FileAccess::exists(full_path)) {
		return false;
	}
	PackedByteArray bytes = FileAccess::get_file_as_bytes(full_path);
	if (bytes.size() < 16) {
		return false;
	}
	const uint8_t *ptr = bytes.ptr();
	if (memcmp(ptr, "GDSC", 4) != 0) {
		return false;
	}
	uint32_t file_version = 0;
	memcpy(&file_version, ptr + 4, sizeof(uint32_t));
	if (file_version != 4) {
		return false;
	}
	uint32_t variant_count = 0;
	memcpy(&variant_count, ptr + 8, sizeof(uint32_t));
	if (variant_count == 0) {
		return false;
	}
	int64_t offset = 12;
	bool has_non_empty_variant = false;
	for (uint32_t k = 0; k < variant_count; k++) {
		if (offset + 4 > bytes.size()) {
			return false;
		}
		uint32_t variant_size = 0;
		memcpy(&variant_size, ptr + offset, sizeof(uint32_t));
		offset += 4;
		if (offset + int64_t(variant_size) > bytes.size()) {
			return false;
		}
		if (variant_size > 0) {
			has_non_empty_variant = true;
		}
		offset += int64_t(variant_size);
	}
	if (!has_non_empty_variant || offset != bytes.size()) {
		return false;
	}
	r_bytes = bytes;
	return true;
}

bool ShaderBakerExportPlugin::try_reuse_cached_resource(const String &p_path, const String &p_dep_md5) {
	if (!_ensure_cache_ready()) {
		return false;
	}
	const ResourceShaderEntry *entry = resource_shader_index.getptr(p_path);
	if (entry == nullptr || entry->dep_md5 != p_dep_md5) {
		return false;
	}

	const int group_count = entry->driver_cache_paths.size();
	if (group_count == 0) {
		active_resource_paths.insert(p_path);
		resources_reused++;
		return true;
	}

	bool any_unprocessed = false;
	for (int i = 0; i < group_count; i++) {
		const String &rel_cache_path = entry->driver_cache_paths[i];
		if (processed_group_cache_set.has(rel_cache_path)) {
			continue;
		}
		if (invalid_group_cache_set.has(rel_cache_path)) {
			return false;
		}
		any_unprocessed = true;
	}

	if (any_unprocessed) {
		LocalVector<Pair<String, PackedByteArray>> newly_loaded_groups;
		for (int i = 0; i < group_count; i++) {
			const String &rel_cache_path = entry->driver_cache_paths[i];
			if (processed_group_cache_set.has(rel_cache_path)) {
				continue;
			}
			bool already_staged = false;
			for (uint32_t j = 0; j < newly_loaded_groups.size(); j++) {
				if (newly_loaded_groups[j].first == rel_cache_path) {
					already_staged = true;
					break;
				}
			}
			if (already_staged) {
				continue;
			}
			PackedByteArray cached_bytes;
			if (!_try_load_valid_cached_group_without_shader(rel_cache_path, cached_bytes)) {
				invalid_group_cache_set.insert(rel_cache_path);
				return false;
			}
			newly_loaded_groups.push_back(Pair<String, PackedByteArray>(rel_cache_path, cached_bytes));
		}

		for (uint32_t i = 0; i < newly_loaded_groups.size(); i++) {
			shader_paths_processed.insert(newly_loaded_groups[i].first);
			processed_group_cache_set.insert(newly_loaded_groups[i].first);
			ShaderGroupItem cached_item;
			cached_item.cache_path = newly_loaded_groups[i].first;
			cached_item.cached_file_bytes = newly_loaded_groups[i].second;
			shader_group_items.push_back(cached_item);
			groups_reused++;
		}
	}

	active_resource_paths.insert(p_path);
	resources_reused++;
	return true;
}

void ShaderBakerExportPlugin::begin_customize_resource_path(const String &p_path) {
	_ensure_cache_ready();
	recording_resource_shaders = true;
	current_resource_group_keys.clear();
}

void ShaderBakerExportPlugin::end_customize_resource_path(const String &p_path, const String &p_dep_md5, bool p_commit) {
	if (p_commit && !p_path.is_empty() && !p_dep_md5.is_empty()) {
		ResourceShaderEntry entry;
		entry.dep_md5 = p_dep_md5;
		const String driver_suffix = "." + shader_container_driver + ".cache";
		for (const String &group_key : current_resource_group_keys) {
			entry.group_keys.push_back(group_key);
			entry.driver_cache_paths.push_back(group_key + driver_suffix);
		}
		resource_shader_index[p_path] = entry;
		active_resource_paths.insert(p_path);
		resources_inspected++;
	}
	recording_resource_shaders = false;
	current_resource_group_keys.clear();
}

bool ShaderBakerExportPlugin::_begin_customize_resources(const Ref<EditorExportPlatform> &p_platform, const Vector<String> &p_features) {
	if (!_is_active(p_features)) {
		return false;
	}

	if (!_initialize_container_format(p_platform, get_export_preset())) {
		return false;
	}

	if (Engine::get_singleton()->is_generate_spirv_debug_info_enabled()) {
		WARN_PRINT("Shader baker can't generate a compatible shader when run with --generate-spirv-debug-info. Restart the editor without this argument if you want to bake shaders.");
		_cleanup_container_format();
		return false;
	}

	shader_cache_platform_name = p_platform->get_os_name();
	shader_cache_renderer_name = RendererSceneRenderRD::get_singleton()->get_name();
	shader_cache_export_path = String();
	pending_embedded_shaders.clear();
	cache_dir_initialized = false;
	resource_shader_index_loaded = false;
	recording_resource_shaders = false;
	current_resource_group_keys.clear();
	resource_shader_index.clear();
	active_resource_paths.clear();
	resources_reused = 0;
	resources_inspected = 0;
	groups_reused = 0;
	groups_compiled = 0;
	shader_paths_processed.clear();
	processed_group_cache_set.clear();
	invalid_group_cache_set.clear();
	shader_work_results.clear();
	shader_group_items.clear();
	tasks_processed = 0;
	tasks_total = 0;
	tasks_cancelled = false;

	StringBuilder to_hash;
	to_hash.append("[GodotVersionNumber]");
	to_hash.append(GODOT_VERSION_NUMBER);
	to_hash.append("[GodotVersionHash]");
	to_hash.append(GODOT_VERSION_HASH);
	to_hash.append("[Renderer]");
	to_hash.append(shader_cache_renderer_name);
	customization_configuration_hash = to_hash.as_string().hash64();

	BitField<RenderingShaderLibrary::FeatureBits> renderer_features = {};
#ifndef XR_DISABLED
	bool xr_enabled = GLOBAL_GET("xr/shaders/enabled");
	renderer_features.set_flag(RenderingShaderLibrary::FEATURE_ADVANCED_BIT);
	if (xr_enabled) {
		renderer_features.set_flag(RenderingShaderLibrary::FEATURE_MULTIVIEW_BIT);
	}
#endif // XR_DISABLED

	int vrs_mode = GLOBAL_GET("rendering/vrs/mode");
	if (vrs_mode != 0) {
		renderer_features.set_flag(RenderingShaderLibrary::FEATURE_VRS_BIT);
	}

	// iOS always has FP16 support, so we can skip the FP32 variants on that platform for smaller exports.
	renderer_features.set_flag(RenderingShaderLibrary::FEATURE_FP16_BIT);
	if (!p_features.has("ios")) {
		renderer_features.set_flag(RenderingShaderLibrary::FEATURE_FP32_BIT);
	}

	RendererSceneRenderRD::get_singleton()->enable_features(renderer_features);

	// Defer embedded shader baking until EditorExportPlatform sets export_base_path so disk cache hits work.
	ShaderRD::shaders_embedded_set_lock();
	const ShaderRD::ShaderVersionPairSet &pair_set = ShaderRD::shaders_embedded_set_get();
	for (Pair<ShaderRD *, RID> pair : pair_set) {
		pending_embedded_shaders.push_back(pair);
	}

	ShaderRD::shaders_embedded_set_unlock();

	// Include all shaders created by embedded materials.
	RendererRD::MaterialStorage *material_storage = RendererRD::MaterialStorage::get_singleton();
	material_storage->shader_embedded_set_lock();
	const HashSet<RID> &rid_set = material_storage->shader_embedded_set_get();
	for (RID rid : rid_set) {
		RendererRD::MaterialStorage::ShaderData *shader_data = material_storage->shader_get_data(rid);
		if (shader_data != nullptr) {
			Pair<ShaderRD *, RID> shader_version_pair = shader_data->get_native_shader_and_version();
			if (shader_version_pair.first != nullptr) {
				pending_embedded_shaders.push_back(shader_version_pair);
			}
		}
	}

	material_storage->shader_embedded_set_unlock();

	return true;
}

bool ShaderBakerExportPlugin::_begin_customize_scenes(const Ref<EditorExportPlatform> &p_platform, const Vector<String> &p_features) {
	if (!_is_active(p_features)) {
		return false;
	}

	if (shader_container_format == nullptr) {
		// Resource customization failed to initialize.
		return false;
	}

	return true;
}

void ShaderBakerExportPlugin::_end_customize_resources() {
	if (!_ensure_cache_ready()) {
		pending_embedded_shaders.clear();
		_cleanup_container_format();
		return;
	}

	// Run a progress bar that waits for all shader baking tasks to finish.
	if (tasks_total > 0) {
		bool progress_active = true;
		EditorProgress editor_progress("baking_shaders", TTR("Baking shaders"), tasks_total);
		editor_progress.step("Baking...", 0);
		while (progress_active) {
			uint32_t tasks_for_progress = 0;
			{
				MutexLock lock(tasks_mutex);
				if (tasks_processed >= tasks_total) {
					progress_active = false;
				} else {
					tasks_condition.wait(lock);
					tasks_for_progress = tasks_processed;
				}
			}

			if (progress_active && editor_progress.step("Baking...", tasks_for_progress)) {
				// User skipped the shader baker, we just don't pack the shaders in the project.
				tasks_cancelled = true;
				progress_active = false;
			}
		}
	}

	shader_group_items.sort();

	String shader_cache_user_dir = ShaderRD::get_shader_cache_user_dir();
	for (const ShaderGroupItem &group_item : shader_group_items) {
		if (!group_item.cached_file_bytes.is_empty()) {
			if (!tasks_cancelled) {
				add_file(shader_cache_user_dir.path_join(group_item.cache_path), group_item.cached_file_bytes, false);
			}
			continue;
		}

		// Wait for all shader compilation tasks of the group to be finished.
		for (WorkerThreadPool::TaskID task_id : group_item.variant_tasks) {
			WorkerThreadPool::get_singleton()->wait_for_task_completion(task_id);
		}

		if (!tasks_cancelled) {
			WorkResult work_result;
			{
				MutexLock lock(shader_work_results_mutex);
				work_result = shader_work_results[group_item.cache_path];
			}

			PackedByteArray cache_file_bytes = ShaderRD::save_shader_cache_bytes(group_item.variants, work_result.variant_data);
			add_file(shader_cache_user_dir.path_join(group_item.cache_path), cache_file_bytes, false);

			String cache_file_path = shader_cache_export_path.path_join(group_item.cache_path);
			if (!DirAccess::exists(cache_file_path)) {
				DirAccess::make_dir_recursive_absolute(cache_file_path.get_base_dir());
			}

			Ref<FileAccess> cache_file_access = FileAccess::open(cache_file_path, FileAccess::WRITE);
			if (cache_file_access.is_valid()) {
				cache_file_access->store_buffer(cache_file_bytes);
			}
		}
	}

	print_verbose(vformat("ShaderBaker (%s/%s): reused %d cached resources (%d inspected), reused %d cached shader groups, compiled %d groups (%d variants).", shader_cache_platform_name, shader_container_driver, resources_reused, resources_inspected, groups_reused, groups_compiled, tasks_total));

	if (!tasks_cancelled) {
		_save_resource_shader_index();

		String file_cache_path = shader_cache_export_path.path_join("file_cache");
		Ref<FileAccess> cache_list_access = FileAccess::open(file_cache_path, FileAccess::WRITE);
		if (cache_list_access.is_valid()) {
			for (const String &shader_path : shader_paths_processed) {
				cache_list_access->store_line(shader_path);
			}
			cache_list_access->close();
		}
	}

	pending_embedded_shaders.clear();
	cache_dir_initialized = false;
	resource_shader_index_loaded = false;
	recording_resource_shaders = false;
	current_resource_group_keys.clear();
	resource_shader_index.clear();
	active_resource_paths.clear();
	resources_reused = 0;
	resources_inspected = 0;
	groups_reused = 0;
	groups_compiled = 0;
	shader_paths_processed.clear();
	processed_group_cache_set.clear();
	invalid_group_cache_set.clear();
	shader_work_results.clear();
	shader_group_items.clear();

	_cleanup_container_format();
}

Ref<Resource> ShaderBakerExportPlugin::_customize_resource(const Ref<Resource> &p_resource, const String &p_path) {
	_ensure_cache_ready();
	RendererRD::MaterialStorage *singleton = RendererRD::MaterialStorage::get_singleton();
	DEV_ASSERT(singleton != nullptr);

	Ref<Material> material = p_resource;
	if (material.is_valid()) {
		RID material_rid = material->get_rid();
		if (material_rid.is_valid()) {
			RendererRD::MaterialStorage::ShaderData *shader_data = singleton->material_get_shader_data(material_rid);
			if (shader_data != nullptr) {
				Pair<ShaderRD *, RID> shader_version_pair = shader_data->get_native_shader_and_version();
				if (shader_version_pair.first != nullptr) {
					_customize_shader_version(shader_version_pair.first, shader_version_pair.second);
				}
			}
		}
	}

	return Ref<Resource>();
}

Node *ShaderBakerExportPlugin::_customize_scene(Node *p_root, const String &p_path) {
	_ensure_cache_ready();
	LocalVector<Node *> nodes_to_visit;
	nodes_to_visit.push_back(p_root);
	while (!nodes_to_visit.is_empty()) {
		// Visit all nodes recursively in the scene to find the Label3Ds and Sprite3Ds.
		Node *node = nodes_to_visit[nodes_to_visit.size() - 1];
		nodes_to_visit.remove_at(nodes_to_visit.size() - 1);

		Label3D *label_3d = Object::cast_to<Label3D>(node);
		Sprite3D *sprite_3d = Object::cast_to<Sprite3D>(node);
		if (label_3d != nullptr || sprite_3d != nullptr) {
			// Create materials for Label3D and Sprite3D, which are normally generated at runtime on demand.
			HashMap<StringName, Variant> properties;

			// These must match the defaults set by Sprite3D/Label3D.
			properties["transparent"] = true; // Label3D doesn't have this property, but it is always true anyway.
			properties["shaded"] = false;
			properties["double_sided"] = true;
			properties["no_depth_test"] = false;
			properties["fixed_size"] = false;
			properties["billboard"] = StandardMaterial3D::BILLBOARD_DISABLED;
			properties["texture_filter"] = StandardMaterial3D::TEXTURE_FILTER_LINEAR_WITH_MIPMAPS;
			properties["alpha_antialiasing_mode"] = StandardMaterial3D::ALPHA_ANTIALIASING_OFF;
			properties["alpha_cut"] = SpriteBase3D::ALPHA_CUT_DISABLED;

			List<PropertyInfo> property_list;
			node->get_property_list(&property_list);
			for (const PropertyInfo &info : property_list) {
				bool valid = false;
				Variant property = node->get(info.name, &valid);
				if (valid) {
					properties[info.name] = property;
				}
			}

			// This must follow the logic in Sprite3D::draw_texture_rect().
			BaseMaterial3D::Transparency mat_transparency = BaseMaterial3D::Transparency::TRANSPARENCY_DISABLED;
			if (properties["transparent"]) {
				SpriteBase3D::AlphaCutMode acm = SpriteBase3D::AlphaCutMode(int(properties["alpha_cut"]));
				if (acm == SpriteBase3D::ALPHA_CUT_DISCARD) {
					mat_transparency = BaseMaterial3D::Transparency::TRANSPARENCY_ALPHA_SCISSOR;
				} else if (acm == SpriteBase3D::ALPHA_CUT_OPAQUE_PREPASS) {
					mat_transparency = BaseMaterial3D::Transparency::TRANSPARENCY_ALPHA_DEPTH_PRE_PASS;
				} else if (acm == SpriteBase3D::ALPHA_CUT_HASH) {
					mat_transparency = BaseMaterial3D::Transparency::TRANSPARENCY_ALPHA_HASH;
				} else {
					mat_transparency = BaseMaterial3D::Transparency::TRANSPARENCY_ALPHA;
				}
			}

			StandardMaterial3D::BillboardMode billboard_mode = StandardMaterial3D::BillboardMode(int(properties["billboard"]));
			Ref<Material> sprite_3d_material = StandardMaterial3D::get_material_for_2d(bool(properties["shaded"]), mat_transparency, bool(properties["double_sided"]), billboard_mode == StandardMaterial3D::BILLBOARD_ENABLED, billboard_mode == StandardMaterial3D::BILLBOARD_FIXED_Y, false, bool(properties["no_depth_test"]), bool(properties["fixed_size"]), BaseMaterial3D::TextureFilter(int(properties["texture_filter"])), BaseMaterial3D::AlphaAntiAliasing(int(properties["alpha_antialiasing_mode"])));
			_customize_resource(sprite_3d_material, String());

			if (label_3d != nullptr) {
				// Generate variants with and without MSDF support since we don't have access to the font here.
				Ref<Material> label_3d_material = StandardMaterial3D::get_material_for_2d(bool(properties["shaded"]), mat_transparency, bool(properties["double_sided"]), billboard_mode == StandardMaterial3D::BILLBOARD_ENABLED, billboard_mode == StandardMaterial3D::BILLBOARD_FIXED_Y, true, bool(properties["no_depth_test"]), bool(properties["fixed_size"]), BaseMaterial3D::TextureFilter(int(properties["texture_filter"])), BaseMaterial3D::AlphaAntiAliasing(int(properties["alpha_antialiasing_mode"])));
				_customize_resource(label_3d_material, String());
			}
		}

		// Visit children.
		int child_count = node->get_child_count();
		for (int i = 0; i < child_count; i++) {
			nodes_to_visit.push_back(node->get_child(i));
		}
	}

	return nullptr;
}

uint64_t ShaderBakerExportPlugin::_get_customization_configuration_hash() const {
	return customization_configuration_hash;
}

void ShaderBakerExportPlugin::_customize_shader_version(ShaderRD *p_shader, RID p_version) {
	if (p_shader == nullptr || !p_shader->version_is_valid(p_version)) {
		return;
	}
	const int64_t variant_count = p_shader->get_variant_count();
	const int64_t group_count = p_shader->get_group_count();
	LocalVector<ShaderGroupItem> group_items;
	group_items.resize(group_count);

	RBSet<uint32_t> groups_to_compile;
	for (int64_t i = 0; i < group_count; i++) {
		if (!p_shader->is_group_enabled(i)) {
			continue;
		}

		String cache_path = p_shader->version_get_cache_file_relative_path(p_version, i, shader_container_driver);
		if (cache_path.is_empty()) {
			continue;
		}

		if (recording_resource_shaders) {
			const String suffix = "." + shader_container_driver + ".cache";
			if (cache_path.ends_with(suffix)) {
				current_resource_group_keys.insert(cache_path.trim_suffix(suffix));
			}
		}

		if (processed_group_cache_set.has(cache_path)) {
			continue;
		}

		shader_paths_processed.insert(cache_path);
		processed_group_cache_set.insert(cache_path);
		invalid_group_cache_set.erase(cache_path);

		PackedByteArray cached_bytes;
		if (cache_dir_initialized && _try_load_valid_cached_group(p_shader, i, cache_path, cached_bytes)) {
			ShaderGroupItem cached_item;
			cached_item.cache_path = cache_path;
			cached_item.cached_file_bytes = cached_bytes;
			shader_group_items.push_back(cached_item);
			groups_reused++;
			continue;
		}

		groups_to_compile.insert(i);
		groups_compiled++;

		group_items[i].cache_path = cache_path;
		group_items[i].variants = p_shader->get_group_to_variants(i);

		{
			MutexLock lock(shader_work_results_mutex);
			shader_work_results[cache_path].variant_data.resize(variant_count);
		}
	}

	for (int64_t i = 0; i < variant_count; i++) {
		int group = p_shader->get_variant_to_group(i);
		if (!p_shader->is_variant_enabled(i) || !groups_to_compile.has(group)) {
			continue;
		}

		WorkItem work_item;
		work_item.cache_path = group_items[group].cache_path;
		work_item.shader_name = p_shader->get_name();
		work_item.stage_sources = p_shader->version_build_variant_stage_sources(p_version, i);
		work_item.dynamic_buffers = p_shader->get_dynamic_buffers();
		work_item.variant = i;

		WorkerThreadPool::TaskID task_id = WorkerThreadPool::get_singleton()->add_template_task(this, &ShaderBakerExportPlugin::_process_work_item, work_item);
		group_items[group].variant_tasks.push_back(task_id);
		tasks_total++;
	}

	for (uint32_t i : groups_to_compile) {
		shader_group_items.push_back(group_items[i]);
	}
}

void ShaderBakerExportPlugin::_process_work_item(WorkItem p_work_item) {
	if (!tasks_cancelled) {
		// Only process the item if the tasks haven't been cancelled by the user yet.
		Vector<RD::ShaderStageSPIRVData> spirv_data = ShaderRD::compile_stages(p_work_item.stage_sources, p_work_item.dynamic_buffers);
		if (unlikely(spirv_data.is_empty())) {
			ERR_PRINT("Unable to retrieve SPIR-V data for shader.");
		} else {
			Ref<RenderingShaderContainer> shader_container = shader_container_format->create_container();

			// Compile shader binary from SPIR-V.
			bool code_compiled = shader_container->set_code_from_spirv(p_work_item.shader_name, spirv_data);
			if (unlikely(!code_compiled)) {
				ERR_PRINT("Failed to compile code to native for SPIR-V.");
			} else {
				PackedByteArray shader_bytes = shader_container->to_bytes();
				{
					MutexLock lock(shader_work_results_mutex);
					shader_work_results[p_work_item.cache_path].variant_data.ptrw()[p_work_item.variant] = shader_bytes;
				}
			}
		}
	}

	{
		MutexLock lock(tasks_mutex);
		tasks_processed++;
	}

	tasks_condition.notify_one();
}

ShaderBakerExportPlugin::ShaderBakerExportPlugin() {
	// Do nothing.
}

ShaderBakerExportPlugin::~ShaderBakerExportPlugin() {
	// Do nothing.
}

void ShaderBakerExportPlugin::add_platform(Ref<ShaderBakerExportPluginPlatform> p_platform) {
	platforms.push_back(p_platform);
}

void ShaderBakerExportPlugin::remove_platform(Ref<ShaderBakerExportPluginPlatform> p_platform) {
	platforms.erase(p_platform);
}
