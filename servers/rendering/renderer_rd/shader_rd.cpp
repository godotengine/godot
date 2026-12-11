/**************************************************************************/
/*  shader_rd.cpp                                                         */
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

#include "shader_rd.h"

#include "core/config/engine.h"
#include "core/io/compression.h"
#include "core/io/dir_access.h"
#include "core/io/file_access.h"
#include "core/io/marshalls.h"
#include "core/object/worker_thread_pool.h"
#include "core/os/os.h"
#include "core/string/string_builder.h"
#include "core/version.h"
#include "servers/rendering/rendering_shader_container.h"
#include "servers/rendering/shader_include_db.h"

#include "modules/modules_enabled.gen.h" // For MODULE_GLSLANG_ENABLED.

#if defined(MODULE_GLSLANG_ENABLED) && defined(TOOLS_ENABLED)
#include "modules/glslang/shader_compile.h"
#endif

#define ENABLE_SHADER_CACHE 1

void ShaderRD::_add_stage(const char *p_code, StageType p_stage_type) {
	Vector<String> lines = String(p_code).split("\n");

	String text;

	int line_count = lines.size();
	for (int i = 0; i < line_count; i++) {
		const String &l = lines[i];
		bool push_chunk = false;

		StageTemplate::Chunk chunk;

		if (l.begins_with("#VERSION_DEFINES")) {
			chunk.type = StageTemplate::Chunk::TYPE_VERSION_DEFINES;
			push_chunk = true;
		} else if (l.begins_with("#GLOBALS")) {
			switch (p_stage_type) {
				case STAGE_TYPE_VERTEX:
					chunk.type = StageTemplate::Chunk::TYPE_VERTEX_GLOBALS;
					break;
				case STAGE_TYPE_FRAGMENT:
					chunk.type = StageTemplate::Chunk::TYPE_FRAGMENT_GLOBALS;
					break;
				case STAGE_TYPE_COMPUTE:
					chunk.type = StageTemplate::Chunk::TYPE_COMPUTE_GLOBALS;
					break;
				case STAGE_TYPE_RAYGEN:
					chunk.type = StageTemplate::Chunk::TYPE_RAYGEN_GLOBALS;
					break;
				case STAGE_TYPE_ANY_HIT:
					chunk.type = StageTemplate::Chunk::TYPE_ANY_HIT_GLOBALS;
					break;
				case STAGE_TYPE_CLOSEST_HIT:
					chunk.type = StageTemplate::Chunk::TYPE_CLOSEST_HIT_GLOBALS;
					break;
				case STAGE_TYPE_MISS:
					chunk.type = StageTemplate::Chunk::TYPE_MISS_GLOBALS;
					break;
				case STAGE_TYPE_INTERSECTION:
					chunk.type = StageTemplate::Chunk::TYPE_INTERSECTION_GLOBALS;
					break;
				default: {
				}
			}

			push_chunk = true;
		} else if (l.begins_with("#MATERIAL_UNIFORMS")) {
			chunk.type = StageTemplate::Chunk::TYPE_MATERIAL_UNIFORMS;
			push_chunk = true;
		} else if (l.begins_with("#CODE")) {
			chunk.type = StageTemplate::Chunk::TYPE_CODE;
			push_chunk = true;
			chunk.code = l.replace_first("#CODE", String()).remove_char(':').strip_edges().to_upper();
		} else if (l.begins_with("#include ")) {
			String include_file = l.replace("#include ", "").strip_edges();
			if (include_file[0] == '"') {
				int end_pos = include_file.find_char('"', 1);
				if (end_pos >= 0) {
					include_file = include_file.substr(1, end_pos - 1);

					String include_code = ShaderIncludeDB::get_built_in_include_file(include_file);
					if (!include_code.is_empty()) {
						// Add these lines into our parse list so we parse them as well.
						Vector<String> include_lines = include_code.split("\n");

						for (int j = include_lines.size() - 1; j >= 0; j--) {
							lines.insert(i + 1, include_lines[j]);
						}

						line_count = lines.size();
					} else {
						// Add it in as is.
						text += l + "\n";
					}
				} else {
					// Add it in as is.
					text += l + "\n";
				}
			} else {
				// Add it in as is.
				text += l + "\n";
			}
		} else {
			text += l + "\n";
		}

		if (push_chunk) {
			if (!text.is_empty()) {
				StageTemplate::Chunk text_chunk;
				text_chunk.type = StageTemplate::Chunk::TYPE_TEXT;
				text_chunk.text = text.utf8();
				stage_templates[p_stage_type].chunks.push_back(text_chunk);
				text = String();
			}
			stage_templates[p_stage_type].chunks.push_back(chunk);
		}
	}

	if (!text.is_empty()) {
		StageTemplate::Chunk text_chunk;
		text_chunk.type = StageTemplate::Chunk::TYPE_TEXT;
		text_chunk.text = text.utf8();
		stage_templates[p_stage_type].chunks.push_back(text_chunk);
		text = String();
	}
}

CharString ShaderRD::_decompress_code(const uint8_t *p_compressed, int p_compressed_size, int p_size) {
	CharString code;
	code.resize_uninitialized(p_size);
	const int64_t ret = Compression::decompress((uint8_t *)code.ptrw(), p_size, p_compressed, p_compressed_size, Compression::MODE_DEFLATE);
	ERR_FAIL_COND_V_MSG(ret != p_size, CharString(), "Embedded shader code is corrupt.");
	return code;
}

void ShaderRD::setup(const char *p_vertex_code, const char *p_fragment_code, const char *p_compute_code, const char *p_name) {
	name = p_name;

	if (p_compute_code) {
		_add_stage(p_compute_code, STAGE_TYPE_COMPUTE);
		pipeline_type = RD::PIPELINE_TYPE_COMPUTE;
	} else {
		pipeline_type = RD::PIPELINE_TYPE_RASTERIZATION;
		if (p_vertex_code) {
			_add_stage(p_vertex_code, STAGE_TYPE_VERTEX);
		}
		if (p_fragment_code) {
			_add_stage(p_fragment_code, STAGE_TYPE_FRAGMENT);
		}
	}

	StringBuilder tohash;
	tohash.append("[GodotVersionNumber]");
	tohash.append(GODOT_VERSION_NUMBER);
	tohash.append("[GodotVersionHash]");
	tohash.append(GODOT_VERSION_HASH);
	tohash.append("[Vertex]");
	tohash.append(p_vertex_code ? p_vertex_code : "");
	tohash.append("[Fragment]");
	tohash.append(p_fragment_code ? p_fragment_code : "");
	tohash.append("[Compute]");
	tohash.append(p_compute_code ? p_compute_code : "");
	tohash.append("[DebugInfo]");
	tohash.append(Engine::get_singleton()->is_generate_spirv_debug_info_enabled() ? "1" : "0");

	base_sha256 = tohash.as_string().sha256_text();
}

void ShaderRD::setup_raytracing(const char *p_raygen_code, const char *p_any_hit_code, const char *p_closest_hit_code, const char *p_miss_code, const char *p_intersection_code, const char *p_name) {
	name = p_name;

	pipeline_type = RD::PIPELINE_TYPE_RAYTRACING;
	if (p_raygen_code) {
		_add_stage(p_raygen_code, STAGE_TYPE_RAYGEN);
	}
	if (p_any_hit_code) {
		_add_stage(p_any_hit_code, STAGE_TYPE_ANY_HIT);
	}
	if (p_closest_hit_code) {
		_add_stage(p_closest_hit_code, STAGE_TYPE_CLOSEST_HIT);
	}
	if (p_miss_code) {
		_add_stage(p_miss_code, STAGE_TYPE_MISS);
	}
	if (p_intersection_code) {
		_add_stage(p_intersection_code, STAGE_TYPE_INTERSECTION);
	}

	StringBuilder tohash;
	tohash.append("[GodotVersionNumber]");
	tohash.append(GODOT_VERSION_NUMBER);
	tohash.append("[GodotVersionHash]");
	tohash.append(GODOT_VERSION_HASH);
	tohash.append("[Raygen]");
	tohash.append(p_raygen_code ? p_raygen_code : "");
	tohash.append("[AnyHit]");
	tohash.append(p_any_hit_code ? p_any_hit_code : "");
	tohash.append("[ClosestHit]");
	tohash.append(p_closest_hit_code ? p_closest_hit_code : "");
	tohash.append("[Miss]");
	tohash.append(p_miss_code ? p_miss_code : "");
	tohash.append("[Intersection]");
	tohash.append(p_intersection_code ? p_intersection_code : "");
	tohash.append("[DebugInfo]");
	tohash.append(Engine::get_singleton()->is_generate_spirv_debug_info_enabled() ? "1" : "0");

	base_sha256 = tohash.as_string().sha256_text();
}

RID ShaderRD::version_create(bool p_embedded) {
	//initialize() was never called
	ERR_FAIL_COND_V(group_to_variant_map.is_empty(), RID());

	Version version;
	version.dirty = true;
	version.valid = false;
	version.initialize_needed = true;
	version.embedded = p_embedded;
	version.variants.clear();
	version.variant_data.clear();

	version.mutex = memnew(Mutex);
	RID rid = version_owner.make_rid(version);
	{
		MutexLock lock(versions_mutex);
		version_mutexes.insert(rid, version.mutex);
	}

	if (p_embedded) {
		MutexLock lock(shader_versions_embedded_set_mutex);
		shader_versions_embedded_set.insert({ this, rid });
	}

	return rid;
}

void ShaderRD::_initialize_version(Version *p_version) {
	_clear_version(p_version);

	p_version->valid = false;
	p_version->dirty = false;

	p_version->variants.resize_initialized(variant_defines.size());
	p_version->variant_data.resize(variant_defines.size());
	p_version->group_compilation_tasks.resize_initialized(group_enabled.size());
	p_version->group_loaded_from_cache.resize_initialized(group_enabled.size());
}

void ShaderRD::_clear_version(Version *p_version) {
	_compile_ensure_finished(p_version);

	// Clear versions if they exist.
	if (!p_version->variants.is_empty()) {
		for (int i = 0; i < variant_defines.size(); i++) {
			if (p_version->variants[i].is_valid()) {
				RD::get_singleton()->free_rid(p_version->variants[i]);
			}
		}

		p_version->variants.clear();
		p_version->variant_data.clear();
	}
}

void ShaderRD::_build_variant_code(StringBuilder &builder, uint32_t p_variant, const Version *p_version, const StageTemplate &p_template) {
	for (const StageTemplate::Chunk &chunk : p_template.chunks) {
		switch (chunk.type) {
			case StageTemplate::Chunk::TYPE_VERSION_DEFINES: {
				builder.append("\n"); //make sure defines begin at newline
				builder.append(general_defines.get_data());
				builder.append(variant_defines[p_variant].text.get_data());
				for (int j = 0; j < p_version->custom_defines.size(); j++) {
					builder.append(p_version->custom_defines[j].get_data());
				}
				builder.append("\n"); //make sure defines begin at newline
				if (p_version->uniforms.size()) {
					builder.append("#define MATERIAL_UNIFORMS_USED\n");
				}
				for (const KeyValue<StringName, CharString> &E : p_version->code_sections) {
					builder.append(String("#define ") + String(E.key) + "_CODE_USED\n");
				}
				builder.append(String("#define RENDER_DRIVER_") + OS::get_singleton()->get_current_rendering_driver_name().to_upper() + "\n");
				builder.append("#define samplerExternalOES sampler2D\n");
				builder.append("#define textureExternalOES texture2D\n");
			} break;
			case StageTemplate::Chunk::TYPE_MATERIAL_UNIFORMS: {
				builder.append(p_version->uniforms.get_data()); //uniforms (same for vertex and fragment)
			} break;
			case StageTemplate::Chunk::TYPE_VERTEX_GLOBALS: {
				builder.append(p_version->vertex_globals.get_data()); // vertex globals
			} break;
			case StageTemplate::Chunk::TYPE_FRAGMENT_GLOBALS: {
				builder.append(p_version->fragment_globals.get_data()); // fragment globals
			} break;
			case StageTemplate::Chunk::TYPE_COMPUTE_GLOBALS: {
				builder.append(p_version->compute_globals.get_data()); // compute globals
			} break;
			case StageTemplate::Chunk::TYPE_RAYGEN_GLOBALS: {
				builder.append(p_version->raygen_globals.get_data()); // raygen globals
			} break;
			case StageTemplate::Chunk::TYPE_ANY_HIT_GLOBALS: {
				builder.append(p_version->any_hit_globals.get_data()); // any_hit globals
			} break;
			case StageTemplate::Chunk::TYPE_CLOSEST_HIT_GLOBALS: {
				builder.append(p_version->closest_hit_globals.get_data()); // closest_hit globals
			} break;
			case StageTemplate::Chunk::TYPE_MISS_GLOBALS: {
				builder.append(p_version->miss_globals.get_data()); // miss globals
			} break;
			case StageTemplate::Chunk::TYPE_INTERSECTION_GLOBALS: {
				builder.append(p_version->intersection_globals.get_data()); // intersection globals
			} break;
			case StageTemplate::Chunk::TYPE_CODE: {
				if (p_version->code_sections.has(chunk.code)) {
					builder.append(p_version->code_sections[chunk.code].get_data());
				}
			} break;
			case StageTemplate::Chunk::TYPE_TEXT: {
				builder.append(chunk.text.get_data());
			} break;
		}
	}
}

Vector<String> ShaderRD::_build_variant_stage_sources(uint32_t p_variant, CompileData p_data) {
	if (!variants_enabled[p_variant]) {
		return Vector<String>(); // Variant is disabled, return.
	}

	Vector<String> stage_sources;
	stage_sources.resize(RD::SHADER_STAGE_MAX);

	if (pipeline_type == RD::PIPELINE_TYPE_COMPUTE) {
		// Compute stage.
		StringBuilder builder;
		_build_variant_code(builder, p_variant, p_data.version, stage_templates[STAGE_TYPE_COMPUTE]);
		stage_sources.write[RD::SHADER_STAGE_COMPUTE] = builder.as_string();
	} else if (pipeline_type == RD::PIPELINE_TYPE_RAYTRACING) {
		{
			// Raygen stage.
			StringBuilder builder;
			_build_variant_code(builder, p_variant, p_data.version, stage_templates[STAGE_TYPE_RAYGEN]);
			stage_sources.write[RD::SHADER_STAGE_RAYGEN] = builder.as_string();
		}

		{
			// Any hit stage.
			StringBuilder builder;
			_build_variant_code(builder, p_variant, p_data.version, stage_templates[STAGE_TYPE_ANY_HIT]);
			stage_sources.write[RD::SHADER_STAGE_ANY_HIT] = builder.as_string();
		}

		{
			// Closest hit stage.
			StringBuilder builder;
			_build_variant_code(builder, p_variant, p_data.version, stage_templates[STAGE_TYPE_CLOSEST_HIT]);
			stage_sources.write[RD::SHADER_STAGE_CLOSEST_HIT] = builder.as_string();
		}

		{
			// Miss stage.
			StringBuilder builder;
			_build_variant_code(builder, p_variant, p_data.version, stage_templates[STAGE_TYPE_MISS]);
			stage_sources.write[RD::SHADER_STAGE_MISS] = builder.as_string();
		}

		{
			// Intersection stage.
			StringBuilder builder;
			_build_variant_code(builder, p_variant, p_data.version, stage_templates[STAGE_TYPE_INTERSECTION]);
			stage_sources.write[RD::SHADER_STAGE_INTERSECTION] = builder.as_string();
		}
	} else {
		{
			// Vertex stage.
			StringBuilder builder;
			_build_variant_code(builder, p_variant, p_data.version, stage_templates[STAGE_TYPE_VERTEX]);
			stage_sources.write[RD::SHADER_STAGE_VERTEX] = builder.as_string();
		}

		{
			// Fragment stage.
			StringBuilder builder;
			_build_variant_code(builder, p_variant, p_data.version, stage_templates[STAGE_TYPE_FRAGMENT]);
			stage_sources.write[RD::SHADER_STAGE_FRAGMENT] = builder.as_string();
		}
	}

	return stage_sources;
}

void ShaderRD::_compile_variant(uint32_t p_variant, CompileData p_data) {
	uint32_t variant = group_to_variant_map[p_data.group][p_variant];
	if (!variants_enabled[variant]) {
		return; // Variant is disabled, return.
	}

	Vector<String> variant_stage_sources = _build_variant_stage_sources(variant, p_data);
	Vector<RD::ShaderStageSPIRVData> variant_stages = compile_stages(variant_stage_sources, dynamic_buffers, name + ":" + itos(variant));
	ERR_FAIL_COND(variant_stages.is_empty());

	Vector<uint8_t> shader_data = RD::get_singleton()->shader_compile_binary_from_spirv(variant_stages, name + ":" + itos(variant));
	ERR_FAIL_COND(shader_data.is_empty());

	{
		p_data.version->variants.write[variant] = RD::get_singleton()->shader_create_from_bytecode_with_samplers(shader_data, p_data.version->variants[variant], immutable_samplers);
		p_data.version->variant_data.write[variant] = shader_data;
	}
}

Vector<String> ShaderRD::version_build_variant_stage_sources(RID p_version, int p_variant) {
	Version *version = version_owner.get_or_null(p_version);
	ERR_FAIL_NULL_V(version, Vector<String>());

	if (version->dirty) {
		_initialize_version(version);
	}

	CompileData compile_data;
	compile_data.version = version;
	compile_data.group = variant_to_group[p_variant];
	return _build_variant_stage_sources(p_variant, compile_data);
}

RenderingServerTypes::ShaderNativeSourceCode ShaderRD::version_get_native_source_code(RID p_version) {
	Version *version = version_owner.get_or_null(p_version);
	RenderingServerTypes::ShaderNativeSourceCode source_code;
	ERR_FAIL_NULL_V(version, source_code);

	MutexLock lock(*version->mutex);

	source_code.versions.resize(variant_defines.size());

	for (int i = 0; i < source_code.versions.size(); i++) {
		if (pipeline_type == RD::PIPELINE_TYPE_RASTERIZATION) {
			// Vertex stage.

			StringBuilder builder;
			_build_variant_code(builder, i, version, stage_templates[STAGE_TYPE_VERTEX]);

			RenderingServerTypes::ShaderNativeSourceCode::Version::Stage stage;
			stage.name = "vertex";
			stage.code = builder.as_string();

			source_code.versions.write[i].stages.push_back(stage);
		}

		if (pipeline_type == RD::PIPELINE_TYPE_RASTERIZATION) {
			// Fragment stage.

			StringBuilder builder;
			_build_variant_code(builder, i, version, stage_templates[STAGE_TYPE_FRAGMENT]);

			RenderingServerTypes::ShaderNativeSourceCode::Version::Stage stage;
			stage.name = "fragment";
			stage.code = builder.as_string();

			source_code.versions.write[i].stages.push_back(stage);
		}

		if (pipeline_type == RD::PIPELINE_TYPE_COMPUTE) {
			// Compute stage.

			StringBuilder builder;
			_build_variant_code(builder, i, version, stage_templates[STAGE_TYPE_COMPUTE]);

			RenderingServerTypes::ShaderNativeSourceCode::Version::Stage stage;
			stage.name = "compute";
			stage.code = builder.as_string();

			source_code.versions.write[i].stages.push_back(stage);
		}

		if (pipeline_type == RD::PIPELINE_TYPE_RAYTRACING) {
			// Raygen stage.

			StringBuilder builder;
			_build_variant_code(builder, i, version, stage_templates[STAGE_TYPE_RAYGEN]);

			RenderingServerTypes::ShaderNativeSourceCode::Version::Stage stage;
			stage.name = "raygen";
			stage.code = builder.as_string();

			source_code.versions.write[i].stages.push_back(stage);
		}
		if (pipeline_type == RD::PIPELINE_TYPE_RAYTRACING) {
			// Any hit stage.

			StringBuilder builder;
			_build_variant_code(builder, i, version, stage_templates[STAGE_TYPE_ANY_HIT]);

			RenderingServerTypes::ShaderNativeSourceCode::Version::Stage stage;
			stage.name = "any_hit";
			stage.code = builder.as_string();

			source_code.versions.write[i].stages.push_back(stage);
		}
		if (pipeline_type == RD::PIPELINE_TYPE_RAYTRACING) {
			// Closest hit stage.

			StringBuilder builder;
			_build_variant_code(builder, i, version, stage_templates[STAGE_TYPE_CLOSEST_HIT]);

			RenderingServerTypes::ShaderNativeSourceCode::Version::Stage stage;
			stage.name = "closest_hit";
			stage.code = builder.as_string();

			source_code.versions.write[i].stages.push_back(stage);
		}
		if (pipeline_type == RD::PIPELINE_TYPE_RAYTRACING) {
			// Miss stage.

			StringBuilder builder;
			_build_variant_code(builder, i, version, stage_templates[STAGE_TYPE_MISS]);

			RenderingServerTypes::ShaderNativeSourceCode::Version::Stage stage;
			stage.name = "miss";
			stage.code = builder.as_string();

			source_code.versions.write[i].stages.push_back(stage);
		}
		if (pipeline_type == RD::PIPELINE_TYPE_RAYTRACING) {
			// Intersection stage.

			StringBuilder builder;
			_build_variant_code(builder, i, version, stage_templates[STAGE_TYPE_INTERSECTION]);

			RenderingServerTypes::ShaderNativeSourceCode::Version::Stage stage;
			stage.name = "intersection";
			stage.code = builder.as_string();

			source_code.versions.write[i].stages.push_back(stage);
		}
	}

	return source_code;
}

String ShaderRD::version_get_cache_file_relative_path(RID p_version, int p_group, const String &p_api_name) {
	Version *version = version_owner.get_or_null(p_version);
	ERR_FAIL_NULL_V(version, String());

	return _get_cache_file_relative_path(version, p_group, p_api_name);
}

LocalVector<RID> ShaderRD::get_all_versions() const {
	LocalVector<RID> versions;
	for (const RID &rid : version_owner.get_owned_list()) {
		versions.push_back(rid);
	}
	return versions;
}

String ShaderRD::version_get_debug_fingerprint(RID p_version) {
	Version *version = version_owner.get_or_null(p_version);
	ERR_FAIL_NULL_V(version, String());
	return _version_get_debug_fingerprint(version);
}

String ShaderRD::_version_get_debug_fingerprint(Version *version) const {
	// Decomposes the version SHA1 field by field, because a single hash tells you
	// two versions differ but not *where*. Each component gets its own short hash
	// plus a byte count, so comparing a runtime miss against a baked version names
	// the field responsible immediately -- which a combined hash, and a summary of
	// only some fields, cannot. Learned the hard way: an earlier fingerprint
	// printed the uniforms block and sizes, which matched exactly on both sides
	// while the SHA1s still differed, leaving the real difference invisible.
	auto part = [](const CharString &p_data) -> String {
		String text = String::utf8(p_data.get_data());
		return vformat("%s(%dB)", text.sha1_text().substr(0, 8), p_data.length());
	};

	Vector<String> sections;
	{
		Vector<StringName> keys;
		for (const KeyValue<StringName, CharString> &E : version->code_sections) {
			keys.push_back(E.key);
		}
		keys.sort_custom<StringName::AlphCompare>();
		for (const StringName &key : keys) {
			sections.push_back(vformat("%s=%s", String(key), part(version->code_sections[key])));
		}
	}

	// Custom defines are printed in full rather than hashed: they are short, and
	// they are the field most likely to differ between the editor that bakes a
	// shader and the game that asks for it.
	Vector<String> defines;
	for (const CharString &define : version->custom_defines) {
		defines.push_back(String::utf8(define.get_data()).strip_edges().replace("\n", " "));
	}

	return vformat("uni=%s vtx=%s frag=%s comp=%s sections=[%s] defines(%d)=[%s]",
			part(version->uniforms), part(version->vertex_globals),
			part(version->fragment_globals), part(version->compute_globals),
			String(", ").join(sections), defines.size(), String(" | ").join(defines));
}

String ShaderRD::_version_get_sha1(Version *p_version) const {
	StringBuilder hash_build;

	hash_build.append("[uniforms]");
	hash_build.append(p_version->uniforms.get_data());
	hash_build.append("[vertex_globals]");
	hash_build.append(p_version->vertex_globals.get_data());
	hash_build.append("[fragment_globals]");
	hash_build.append(p_version->fragment_globals.get_data());
	hash_build.append("[compute_globals]");
	hash_build.append(p_version->compute_globals.get_data());
	hash_build.append("[raygen_globals]");
	hash_build.append(p_version->raygen_globals.get_data());
	hash_build.append("[any_hit_globals]");
	hash_build.append(p_version->any_hit_globals.get_data());
	hash_build.append("[closest_hit_globals]");
	hash_build.append(p_version->closest_hit_globals.get_data());
	hash_build.append("[miss_globals]");
	hash_build.append(p_version->miss_globals.get_data());
	hash_build.append("[intersection_globals]");
	hash_build.append(p_version->intersection_globals.get_data());

	Vector<StringName> code_sections;
	for (const KeyValue<StringName, CharString> &E : p_version->code_sections) {
		code_sections.push_back(E.key);
	}
	code_sections.sort_custom<StringName::AlphCompare>();

	for (int i = 0; i < code_sections.size(); i++) {
		hash_build.append(String("[code:") + String(code_sections[i]) + "]");
		hash_build.append(p_version->code_sections[code_sections[i]].get_data());
	}
	for (int i = 0; i < p_version->custom_defines.size(); i++) {
		hash_build.append("[custom_defines:" + itos(i) + "]");
		hash_build.append(p_version->custom_defines[i].get_data());
	}

	return hash_build.as_string().sha1_text();
}

static const char *shader_file_header = "GDSC";
static const uint32_t cache_file_version = 4;

String ShaderRD::_get_cache_file_relative_path(Version *p_version, int p_group, const String &p_api_name) {
	String sha1 = _version_get_sha1(p_version);
	return name.path_join(group_sha256[p_group]).path_join(sha1) + "." + p_api_name + ".cache";
}

String ShaderRD::_get_cache_file_path(Version *p_version, int p_group, const String &p_api_name, bool p_user_dir) {
	const String &shader_cache_dir = p_user_dir ? shader_cache_user_dir : shader_cache_res_dir;
	String relative_path = _get_cache_file_relative_path(p_version, p_group, p_api_name);
	return shader_cache_dir.path_join(relative_path);
}

// Drops the shader bytecode of every variant in a group once that group is fully
// loaded, on backends whose api_trait says it is worth doing
// (API_TRAIT_RELEASE_SHADER_BYTECODE_AFTER_LOAD -- see its doc comment).
//
// Safe because nothing reads variant_data after this point: the only consumers
// are shader_create_from_bytecode_with_samplers() (already called for every
// variant in the group by the time either caller below runs) and _save_to_cache()
// for this same group (likewise already done, where it runs at all). Anything
// that needs the bytecode again -- a variant being enabled later, a version whose
// code changed -- goes through _initialize_version()/_compile_version_start(),
// which recompiles or re-reads it from the cache file. Scoped to the group rather
// than the whole version precisely because the other groups have not necessarily
// been compiled or saved yet.
void ShaderRD::_release_group_bytecode(Version *p_version, int p_group) {
	if (!RD::get_singleton()->releases_shader_bytecode_after_load()) {
		return;
	}
	if (p_version->variant_data.is_empty()) {
		return;
	}
	for (uint32_t i = 0; i < group_to_variant_map[p_group].size(); i++) {
		int variant_id = group_to_variant_map[p_group][i];
		if (variant_id < p_version->variant_data.size()) {
			p_version->variant_data.write[variant_id] = Vector<uint8_t>();
		}
	}
}

void ShaderRD::_load_variant_from_cache(uint32_t p_variant, CompileData p_data) {
	uint32_t variant = group_to_variant_map[p_data.group][p_variant];
	if (!variants_enabled[variant]) {
		p_data.version->variants.write[variant] = RID();
		return; // Variant is disabled, return.
	}

	RID shader = RD::get_singleton()->shader_create_from_bytecode_with_samplers(p_data.version->variant_data[variant], p_data.version->variants[variant], immutable_samplers);

	if (shader.is_null()) {
		p_data.version->group_loaded_from_cache.write[p_data.group] = false;
		_compile_variant(p_variant, p_data);
	} else {
		p_data.version->variants.write[variant] = shader;
	}
}

bool ShaderRD::_load_from_cache(Version *p_version, int p_group) {
	String api_safe_name = String(RD::get_singleton()->get_device_api_name()).validate_filename().to_lower();
	Ref<FileAccess> f;

	// res:// (the export's baked cache) is tried BEFORE user:// (whatever this
	// installation compiled for itself on an earlier run). Both are keyed by the
	// same content hash, so they describe the same shader -- but they are not
	// equally complete. The baked one is written by the exporter, which runs the
	// target's RenderingShaderContainer with baking enabled; the user one is
	// written by the running game, whose container has no baker compiled in.
	//
	// On WebGPU that difference is the whole point of baking: a baked container
	// carries ready-to-use WGSL, a runtime-written one carries only SPIR-V, so
	// loading the user copy means converting every shader again on the main
	// thread. With user:// searched first, one early run that predates a working
	// bake writes WGSL-less entries and then shadows the baked cache permanently --
	// every later run pays full translation cost no matter how correct the bake
	// became. That is exactly what happened here: eight scene-shader variants kept
	// translating across three unrelated bake fixes because the stale user-side
	// entries were being found first. See webgpu_notes/TASKS.md Task 33.
	//
	// res:// is only set for an exported project that actually shipped a baked
	// cache (renderer_compositor_rd.cpp), so this changes nothing in the editor and
	// nothing for an export without baked shaders. user:// remains the fallback, so
	// shaders the bake did not cover are still cached across runs as before.
	if (shader_cache_res_dir_valid) {
		f = FileAccess::open(_get_cache_file_path(p_version, p_group, api_safe_name, false), FileAccess::READ);

		// A shipped cache that never matches anything is the single most
		// expensive silent failure here, and it looks exactly like "baking is
		// broken". Its usual cause is not baking at all: base_sha256 mixes in
		// GODOT_VERSION_HASH (see setup()), so an editor and an export template
		// built from *different commits* produce different hashes for every
		// shader, and not one entry of the shipped cache can ever be found.
		// Everything then recompiles from GLSL on the main thread, and the only
		// visible symptom is a slow start. Say it once, plainly.
		//
		// Only an export template runs a shipped cache. An editor binary running
		// a project from source (`--path`) finds the editor's own
		// .godot/shader_cache here too, written by whichever build last opened
		// the project; a miss there costs nothing and is not a broken export.
		static const bool is_export = OS::get_singleton()->has_feature("template");
		static uint32_t res_hits = 0;
		static uint32_t res_misses = 0;
		static bool warned_res_cache_unusable = false;
		if (f.is_null()) {
			res_misses++;
			if (is_export && !warned_res_cache_unusable && res_hits == 0 && res_misses >= 16) {
				warned_res_cache_unusable = true;
				WARN_PRINT("This export ships a baked shader cache, but none of it matches what this build asks for, so every shader is being compiled from source at load. Shader hashes include the engine version hash, so the editor that exported the project and this build must come from the same commit. Rebuild both from the same commit and export again.");
			}
		} else {
			res_hits++;
		}
	}

	// Groups the export deferred to the extras, once they have arrived.
	if (f.is_null() && shader_cache_res_dir_valid) {
		f = _open_from_extras(_get_cache_file_relative_path(p_version, p_group, api_safe_name));
	}

	if (f.is_null() && shader_cache_user_dir_valid) {
		f = FileAccess::open(_get_cache_file_path(p_version, p_group, api_safe_name, true), FileAccess::READ);
	}

	if (f.is_null()) {
		const String &sha1 = _version_get_sha1(p_version);
		// The export baked this version's first group but not this one: the shader
		// baker's variant pruning decided the game could not reach it (see
		// ShaderRD::GroupBakeRequirement). It compiles from source now, which is a
		// stall at the moment a feature turns on, so say once what to do about it.
		if (shader_cache_res_dir_valid && p_group != 0 && group_bake_requirements[p_group] != 0) {
			static bool warned_pruned_group = false;
			bool extras_pending = false;
			{
				MutexLock lock(shader_cache_extras_mutex);
				extras_pending = !shader_cache_extras_path.is_empty() && !shader_cache_extras_indexed;
			}
			if (extras_pending) {
				// Expected while the extras are still downloading; the group would
				// have been in them.
				print_verbose(vformat("Shader '%s' needs shader group %d before the shader cache extras have arrived, so it is compiling from source.", name, p_group));
			} else if (!warned_pruned_group && OS::get_singleton()->has_feature("template") && FileAccess::exists(_get_cache_file_path(p_version, 0, api_safe_name, false))) {
				warned_pruned_group = true;
				WARN_PRINT(vformat("Shader '%s' needs shader group %d, which this export did not bake, so it is compiling from source now. The exporter's variant pruning found nothing in the project that uses it (it looks for TAA, FSR 2, LightmapGI, VoxelGI, SDFGI, subsurface scattering and compositor effects needing motion vectors or separate specular). Export again with shader_baker/variant_pruning set to Disabled to bake it.", name, p_group));
			}
		}
		print_verbose(vformat("Shader cache miss for %s", name.path_join(group_sha256[p_group]).path_join(sha1)));
		// Says which material's version this is, so a gap between what the baker
		// enumerated and what the runtime wants can be named rather than only
		// counted. Matches the fingerprint the shader baker logs per baked version.
		print_verbose(vformat("  ^ version is: %s", _version_get_debug_fingerprint(p_version)));
		// The generated code itself, bounded. A hash says two versions differ; the
		// code says what the shader actually *is*, which is the last step in naming
		// an unbaked material when its uniforms and globals are identical to a baked
		// one and only the generated body differs. Sections are small (hundreds of
		// bytes for a BaseMaterial3D) and this only runs on a miss.
		for (const KeyValue<StringName, CharString> &E : p_version->code_sections) {
			String body = String::utf8(E.value.get_data()).strip_edges().replace("\n", " \\n ");
			if (body.length() > 900) {
				body = body.substr(0, 900) + "... [truncated]";
			}
			print_verbose(vformat("  ^ code[%s]: %s", String(E.key), body));
		}
		return false;
	}

	char header[5] = { 0, 0, 0, 0, 0 };
	f->get_buffer((uint8_t *)header, 4);
	ERR_FAIL_COND_V(header != String(shader_file_header), false);

	uint32_t file_version = f->get_32();
	if (file_version != cache_file_version) {
		return false; // wrong version
	}

	uint32_t variant_count = f->get_32();

	ERR_FAIL_COND_V(variant_count != (uint32_t)group_to_variant_map[p_group].size(), false); //should not happen but check

	for (uint32_t i = 0; i < variant_count; i++) {
		int variant_id = group_to_variant_map[p_group][i];
		uint32_t variant_size = f->get_32();
		if (!variants_enabled[variant_id]) {
			f->seek(f->get_position() + variant_size);
			continue;
		}
		if (variant_size == 0) {
			// A new variant has been requested, failing the entire load will generate it
			print_verbose(vformat("Shader cache miss for %s due to missing variant %d", name.path_join(group_sha256[p_group]).path_join(_version_get_sha1(p_version)), variant_id));
			return false;
		}
		Vector<uint8_t> variant_bytes;
		variant_bytes.resize(variant_size);

		uint32_t br = f->get_buffer(variant_bytes.ptrw(), variant_size);

		ERR_FAIL_COND_V(br != variant_size, false);

		p_version->variant_data.write[variant_id] = variant_bytes;
	}

	CompileData compile_data;
	compile_data.version = p_version;
	compile_data.group = p_group;

	// Set before spawning the group task (or synchronous load). If a cached shader fails to load,
	// this will be set to `false`, allowing the recompiled shader to be resaved to the cache.
	p_version->group_loaded_from_cache.write[p_group] = true;

	// On a backend whose object handles are thread-local (WebGPU), variants must be created on the
	// calling thread rather than WorkerThreadPool background threads.
	if (RD::get_singleton()->requires_synchronous_pipeline_compilation()) {
		for (uint32_t i = 0; i < variant_count; i++) {
			_load_variant_from_cache(i, compile_data);
		}
		p_version->group_compilation_tasks.write[p_group] = 0;
		_compile_version_finish(p_version, p_group);
		return true;
	}
	WorkerThreadPool::GroupID group_task = WorkerThreadPool::get_singleton()->add_template_group_task(this, &ShaderRD::_load_variant_from_cache, compile_data, variant_count, -1, true, "LoadVariantFromCache");
	p_version->group_compilation_tasks.write[p_group] = group_task;

	return true;
}

void ShaderRD::_save_to_cache(Version *p_version, int p_group) {
	ERR_FAIL_COND(!shader_cache_user_dir_valid);
	String api_safe_name = String(RD::get_singleton()->get_device_api_name()).validate_filename().to_lower();
	const String &path = _get_cache_file_path(p_version, p_group, api_safe_name, true);
	Ref<FileAccess> f = FileAccess::open(path, FileAccess::WRITE);
	ERR_FAIL_COND(f.is_null());

	PackedByteArray shader_cache_bytes = ShaderRD::save_shader_cache_bytes(group_to_variant_map[p_group], p_version->variant_data);
	f->store_buffer(shader_cache_bytes);
}

void ShaderRD::_allocate_placeholders(Version *p_version, int p_group) {
	ERR_FAIL_COND(p_version->variants.is_empty());

	for (uint32_t i = 0; i < group_to_variant_map[p_group].size(); i++) {
		int variant_id = group_to_variant_map[p_group][i];
		RID shader = RD::get_singleton()->shader_create_placeholder();
		{
			p_version->variants.write[variant_id] = shader;
		}
	}
}

// Try to compile all variants for a given group.
// Will skip variants that are disabled.
void ShaderRD::_compile_version_start(Version *p_version, int p_group) {
	if (!group_enabled[p_group]) {
		return;
	}

	p_version->dirty = false;

#if ENABLE_SHADER_CACHE
	if (shader_cache_user_dir_valid || shader_cache_res_dir_valid) {
		if (_load_from_cache(p_version, p_group)) {
			return;
		}
	}
#endif

	CompileData compile_data;
	compile_data.version = p_version;
	compile_data.group = p_group;

	// Some backends (currently WebGPU) require shader/pipeline creation to happen on
	// whichever thread owns the device rather than an arbitrary WorkerThreadPool
	// background thread -- see API_TRAIT_REQUIRES_SYNCHRONOUS_PIPELINE_COMPILATION's
	// doc comment in rendering_device_driver.h for why. Compile every variant directly
	// on the calling thread instead of dispatching a group task in that case, then run
	// the same post-compile validation/cache-write work _compile_version_end() would
	// have run after waiting on that task -- there's nothing left to wait for.
	if (RD::get_singleton()->requires_synchronous_pipeline_compilation()) {
		for (uint32_t i = 0; i < group_to_variant_map[p_group].size(); i++) {
			_compile_variant(i, compile_data);
		}
		p_version->group_compilation_tasks.write[p_group] = 0;
		_compile_version_finish(p_version, p_group);
		return;
	}

	WorkerThreadPool::GroupID group_task = WorkerThreadPool::get_singleton()->add_template_group_task(this, &ShaderRD::_compile_variant, compile_data, group_to_variant_map[p_group].size(), -1, true, SNAME("ShaderCompilation"));
	p_version->group_compilation_tasks.write[p_group] = group_task;
	p_version->group_loaded_from_cache.write[p_group] = false;
}

void ShaderRD::_compile_version_end(Version *p_version, int p_group) {
	if (p_version->group_compilation_tasks.size() <= p_group || p_version->group_compilation_tasks[p_group] == 0) {
		return;
	}
	WorkerThreadPool::GroupID group_task = p_version->group_compilation_tasks[p_group];
	WorkerThreadPool::get_singleton()->wait_for_group_task_completion(group_task);
	p_version->group_compilation_tasks.write[p_group] = 0;
	_compile_version_finish(p_version, p_group);
}

// Post-compile validation/cache-write, shared between the normal (WorkerThreadPool
// group task) and synchronous (API_TRAIT_REQUIRES_SYNCHRONOUS_PIPELINE_COMPILATION)
// paths -- see _compile_version_start()/_compile_version_end() above. By the time this
// runs, every variant in the group is known to have already finished compiling.
void ShaderRD::_compile_version_finish(Version *p_version, int p_group) {
	bool all_valid = true;

	for (uint32_t i = 0; i < group_to_variant_map[p_group].size(); i++) {
		int variant_id = group_to_variant_map[p_group][i];
		if (!variants_enabled[variant_id]) {
			continue; // Disabled.
		}
		if (p_version->variants[variant_id].is_null()) {
			all_valid = false;
			break;
		}
	}

	if (!all_valid) {
		// Clear versions if they exist.
		for (int i = 0; i < variant_defines.size(); i++) {
			if (!variants_enabled[i] || !group_enabled[variant_defines[i].group]) {
				continue; // Disabled.
			}
			if (!p_version->variants[i].is_null()) {
				RD::get_singleton()->free_rid(p_version->variants[i]);
			}
		}

		p_version->variants.clear();
		p_version->variant_data.clear();
		return;
	}
#if ENABLE_SHADER_CACHE
	else if (shader_cache_user_dir_valid && !p_version->group_loaded_from_cache[p_group]) {
		_save_to_cache(p_version, p_group);
	}
#endif

	// After _save_to_cache(), which is the last reader of this group's bytecode.
	_release_group_bytecode(p_version, p_group);

	p_version->valid = true;
}

void ShaderRD::_compile_ensure_finished(Version *p_version) {
	// Wait for compilation of existing groups if necessary.
	for (int i = 0; i < group_enabled.size(); i++) {
		_compile_version_end(p_version, i);
	}
}

void ShaderRD::_version_set(Version *p_version, const HashMap<String, String> &p_code, const Vector<String> &p_custom_defines) {
	p_version->code_sections.clear();
	for (const KeyValue<String, String> &E : p_code) {
		p_version->code_sections[StringName(E.key.to_upper())] = E.value.utf8();
	}

	p_version->custom_defines.clear();
	for (const String &custom_define : p_custom_defines) {
		p_version->custom_defines.push_back(custom_define.utf8());
	}

	p_version->dirty = true;
	if (p_version->initialize_needed) {
		_initialize_version(p_version);
		for (int i = 0; i < group_enabled.size(); i++) {
			if (!group_enabled[i]) {
				_allocate_placeholders(p_version, i);
				continue;
			}
			_compile_version_start(p_version, i);
		}
		p_version->initialize_needed = false;
	}
}

void ShaderRD::version_set_code(RID p_version, const HashMap<String, String> &p_code, const String &p_uniforms, const String &p_vertex_globals, const String &p_fragment_globals, const Vector<String> &p_custom_defines) {
	ERR_FAIL_COND(pipeline_type != RD::PIPELINE_TYPE_RASTERIZATION);

	Version *version = version_owner.get_or_null(p_version);
	ERR_FAIL_NULL(version);

	MutexLock lock(*version->mutex);

	_compile_ensure_finished(version);

	version->vertex_globals = p_vertex_globals.utf8();
	version->fragment_globals = p_fragment_globals.utf8();
	version->uniforms = p_uniforms.utf8();

	_version_set(version, p_code, p_custom_defines);
}

void ShaderRD::version_set_compute_code(RID p_version, const HashMap<String, String> &p_code, const String &p_uniforms, const String &p_compute_globals, const Vector<String> &p_custom_defines) {
	ERR_FAIL_COND(pipeline_type != RD::PIPELINE_TYPE_COMPUTE);

	Version *version = version_owner.get_or_null(p_version);
	ERR_FAIL_NULL(version);

	MutexLock lock(*version->mutex);

	_compile_ensure_finished(version);

	version->compute_globals = p_compute_globals.utf8();
	version->uniforms = p_uniforms.utf8();

	_version_set(version, p_code, p_custom_defines);
}

void ShaderRD::version_set_raytracing_code(RID p_version, const HashMap<String, String> &p_code, const String &p_uniforms, const String &p_raygen_globals, const String &p_any_hit_globals, const String &p_closest_hit_globals, const String &p_miss_globals, const String &p_intersection_globals, const Vector<String> &p_custom_defines) {
	ERR_FAIL_COND(pipeline_type != RD::PIPELINE_TYPE_RAYTRACING);

	Version *version = version_owner.get_or_null(p_version);
	ERR_FAIL_NULL(version);

	version->raygen_globals = p_raygen_globals.utf8();
	version->any_hit_globals = p_any_hit_globals.utf8();
	version->closest_hit_globals = p_closest_hit_globals.utf8();
	version->miss_globals = p_miss_globals.utf8();
	version->intersection_globals = p_intersection_globals.utf8();
	version->uniforms = p_uniforms.utf8();

	_version_set(version, p_code, p_custom_defines);
}

bool ShaderRD::version_is_valid(RID p_version) {
	Version *version = version_owner.get_or_null(p_version);
	ERR_FAIL_NULL_V(version, false);

	MutexLock lock(*version->mutex);

	if (version->dirty) {
		_initialize_version(version);
		for (int i = 0; i < group_enabled.size(); i++) {
			if (!group_enabled[i]) {
				_allocate_placeholders(version, i);
				continue;
			}
			_compile_version_start(version, i);
		}
	}

	_compile_ensure_finished(version);

	return version->valid;
}

bool ShaderRD::version_free(RID p_version) {
	if (version_owner.owns(p_version)) {
		{
			MutexLock lock(versions_mutex);
			version_mutexes.erase(p_version);
		}

		Version *version = version_owner.get_or_null(p_version);
		if (version->embedded) {
			MutexLock lock(shader_versions_embedded_set_mutex);
			shader_versions_embedded_set.erase({ this, p_version });
		}

		version->mutex->lock();
		_clear_version(version);
		version_owner.free(p_version);
		version->mutex->unlock();
		memdelete(version->mutex);
	} else {
		return false;
	}

	return true;
}

void ShaderRD::set_variant_enabled(int p_variant, bool p_enabled) {
	ERR_FAIL_COND(version_owner.get_rid_count() > 0); //versions exist
	ERR_FAIL_INDEX(p_variant, variants_enabled.size());
	variants_enabled.write[p_variant] = p_enabled;
}

bool ShaderRD::is_variant_enabled(int p_variant) const {
	ERR_FAIL_INDEX_V(p_variant, variants_enabled.size(), false);
	return variants_enabled[p_variant];
}

int64_t ShaderRD::get_variant_count() const {
	return variants_enabled.size();
}

int ShaderRD::get_variant_to_group(int p_variant) const {
	return variant_to_group[p_variant];
}

void ShaderRD::enable_group(int p_group) {
	ERR_FAIL_INDEX(p_group, group_enabled.size());

	if (group_enabled[p_group]) {
		// Group already enabled, do nothing.
		return;
	}

	group_enabled.write[p_group] = true;

	// Compile all versions again to include the new group.
	for (const RID &version_rid : version_owner.get_owned_list()) {
		Version *version = version_owner.get_or_null(version_rid);
		version->mutex->lock();
		_compile_version_start(version, p_group);
		version->mutex->unlock();
	}
}

bool ShaderRD::is_group_enabled(int p_group) const {
	return group_enabled[p_group];
}

int64_t ShaderRD::get_group_count() const {
	return group_enabled.size();
}

const LocalVector<int> &ShaderRD::get_group_to_variants(int p_group) const {
	return group_to_variant_map[p_group];
}

void ShaderRD::set_group_bake_requirements(int p_group, uint32_t p_requirements) {
	ERR_FAIL_INDEX(p_group, group_bake_requirements.size());
	group_bake_requirements.write[p_group] = p_requirements;
}

uint32_t ShaderRD::get_group_bake_requirements(int p_group) const {
	ERR_FAIL_INDEX_V(p_group, group_bake_requirements.size(), 0);
	return group_bake_requirements[p_group];
}

String ShaderRD::get_group_cache_dir_name(int p_group) const {
	ERR_FAIL_INDEX_V(p_group, (int)group_sha256.size(), String());
	return group_sha256[p_group];
}

const String &ShaderRD::get_name() const {
	return name;
}

const Vector<uint64_t> &ShaderRD::get_dynamic_buffers() const {
	return dynamic_buffers;
}

bool ShaderRD::shader_cache_cleanup_on_start = false;

ShaderRD::ShaderRD() {
	// Do not feel forced to use this, in most cases it makes little to no difference.
	bool use_32_threads = false;
	if (RD::get_singleton()->get_device_vendor_name() == "NVIDIA") {
		use_32_threads = true;
	}
	String base_compute_define_text;
	if (use_32_threads) {
		base_compute_define_text = "\n#define NATIVE_LOCAL_GROUP_SIZE 32\n#define NATIVE_LOCAL_SIZE_2D_X 8\n#define NATIVE_LOCAL_SIZE_2D_Y 4\n";
	} else {
		base_compute_define_text = "\n#define NATIVE_LOCAL_GROUP_SIZE 64\n#define NATIVE_LOCAL_SIZE_2D_X 8\n#define NATIVE_LOCAL_SIZE_2D_Y 8\n";
	}

	base_compute_defines = base_compute_define_text.ascii();
}

void ShaderRD::initialize(const Vector<String> &p_variant_defines, const String &p_general_defines, const Vector<RD::PipelineImmutableSampler> &p_immutable_samplers, const Vector<uint64_t> &p_dynamic_buffers) {
	ERR_FAIL_COND(variant_defines.size());
	ERR_FAIL_COND(p_variant_defines.is_empty());

	general_defines = p_general_defines.utf8();
	immutable_samplers = p_immutable_samplers;
	dynamic_buffers = p_dynamic_buffers;

	// When initialized this way, there is just one group and its always enabled.
	group_to_variant_map.insert(0, LocalVector<int>{});
	group_enabled.push_back(true);
	group_bake_requirements.push_back(0);

	for (int i = 0; i < p_variant_defines.size(); i++) {
		variant_defines.push_back(VariantDefine(0, p_variant_defines[i], true));
		variants_enabled.push_back(true);
		variant_to_group.push_back(0);
		group_to_variant_map[0].push_back(i);
	}

	if (!shader_cache_user_dir.is_empty() || !shader_cache_res_dir.is_empty()) {
		group_sha256.resize(1);
		_initialize_cache();
	}
}

void ShaderRD::_initialize_cache() {
	shader_cache_user_dir_valid = !shader_cache_user_dir.is_empty();
	shader_cache_res_dir_valid = !shader_cache_res_dir.is_empty();
	if (!shader_cache_user_dir_valid) {
		return;
	}

	for (const KeyValue<int, LocalVector<int>> &E : group_to_variant_map) {
		StringBuilder hash_build;

		hash_build.append("[base_hash]");
		hash_build.append(base_sha256);
		hash_build.append("[general_defines]");
		hash_build.append(general_defines.get_data());
		hash_build.append("[group_id]");
		hash_build.append(itos(E.key));
		for (uint32_t i = 0; i < E.value.size(); i++) {
			hash_build.append("[variant_defines:" + itos(E.value[i]) + "]");
			hash_build.append(variant_defines[E.value[i]].text.get_data());
		}

		for (const uint64_t dyn_buffer : dynamic_buffers) {
			hash_build.append("[dynamic_buffer]");
			hash_build.append(uitos(dyn_buffer));
		}

		group_sha256[E.key] = hash_build.as_string().sha256_text();

		if (!shader_cache_user_dir.is_empty()) {
			// Validate if it's possible to write to all the directories required by in the user directory.
			Ref<DirAccess> d = DirAccess::open(shader_cache_user_dir);
			if (d.is_null()) {
				shader_cache_user_dir_valid = false;
				ERR_FAIL_MSG(vformat("Unable to open shader cache directory at %s.", shader_cache_user_dir));
			}

			if (d->change_dir(name) != OK) {
				Error err = d->make_dir(name);
				if (err != OK) {
					shader_cache_user_dir_valid = false;
					ERR_FAIL_MSG(vformat("Unable to create shader cache directory %s at %s.", name, shader_cache_user_dir));
				}

				d->change_dir(name);
			}

			if (d->change_dir(group_sha256[E.key]) != OK) {
				Error err = d->make_dir(group_sha256[E.key]);
				if (err != OK) {
					shader_cache_user_dir_valid = false;
					ERR_FAIL_MSG(vformat("Unable to create shader cache directory %s/%s at %s.", name, group_sha256[E.key], shader_cache_user_dir));
				}
			}
		}

		print_verbose("Shader '" + name + "' (group " + itos(E.key) + ") SHA256: " + group_sha256[E.key]);
	}

	// Every group directory under this shader's name that this build will never
	// ask for. The group hash folds in GODOT_VERSION_HASH (base_sha256, see
	// setup()), so each engine build writes into directories of its own and
	// the previous build's become unreachable the moment it is replaced: an
	// editor used across a month of local builds had 1,021 group directories
	// (84 MB) under one project, 81 of them for the clustered scene shader
	// alone, and an exported web game grows its IndexedDB-backed user:// the
	// same way across deploys. This shader owns everything under its name, so
	// it is the one place that knows which of them are live.
	if (!shader_cache_user_dir.is_empty()) {
		const String shader_dir = shader_cache_user_dir.path_join(name);
		for (const String &group_dir_name : DirAccess::get_directories_at(shader_dir)) {
			if (group_sha256.has(group_dir_name)) {
				continue;
			}
			const String group_dir = shader_dir.path_join(group_dir_name);
			Ref<DirAccess> da = DirAccess::open(group_dir);
			if (da.is_null()) {
				continue;
			}
			if (da->erase_contents_recursive() == OK && DirAccess::remove_absolute(group_dir) == OK) {
				print_verbose(vformat("Shader '%s': removed stale cache group %s (written by a different engine build).", name, group_dir_name));
			}
		}
	}
}

// Same as above, but allows specifying shader compilation groups.
void ShaderRD::initialize(const Vector<VariantDefine> &p_variant_defines, const String &p_general_defines, const Vector<RD::PipelineImmutableSampler> &p_immutable_samplers, const Vector<uint64_t> &p_dynamic_buffers) {
	ERR_FAIL_COND(variant_defines.size());
	ERR_FAIL_COND(p_variant_defines.is_empty());

	general_defines = p_general_defines.utf8();
	immutable_samplers = p_immutable_samplers;
	dynamic_buffers = p_dynamic_buffers;

	int max_group_id = 0;

	for (int i = 0; i < p_variant_defines.size(); i++) {
		// Fill variant array.
		variant_defines.push_back(p_variant_defines[i]);
		variants_enabled.push_back(true);
		variant_to_group.push_back(p_variant_defines[i].group);

		// Map variant array index to group id, so we can iterate over groups later.
		if (!group_to_variant_map.has(p_variant_defines[i].group)) {
			group_to_variant_map.insert(p_variant_defines[i].group, LocalVector<int>{});
		}
		group_to_variant_map[p_variant_defines[i].group].push_back(i);

		// Track max size.
		if (p_variant_defines[i].group > max_group_id) {
			max_group_id = p_variant_defines[i].group;
		}
	}

	// Set all to groups to false, then enable those that should be default.
	group_enabled.resize_initialized(max_group_id + 1);
	group_bake_requirements.resize_initialized(max_group_id + 1);
	bool *enabled_ptr = group_enabled.ptrw();
	for (int i = 0; i < p_variant_defines.size(); i++) {
		if (p_variant_defines[i].default_enabled) {
			enabled_ptr[p_variant_defines[i].group] = true;
		}
	}

	if (!shader_cache_user_dir.is_empty()) {
		group_sha256.resize(max_group_id + 1);
		_initialize_cache();
	}
}

LocalVector<ShaderRD::GeneralDefinesRefreshCallback> ShaderRD::general_defines_refresh_callbacks;

void ShaderRD::set_general_defines(const String &p_general_defines) {
	CharString new_defines = p_general_defines.utf8();
	if (strcmp(new_defines.get_data(), general_defines.get_data()) == 0) {
		return; // Nothing changed; don't churn the cache directories for nothing.
	}

	general_defines = new_defines;

	// group_sha256 is derived from general_defines, so it has to be rebuilt or the
	// baked cache would be filed under the old key and the runtime would look for
	// it under the new one.
	if (!shader_cache_user_dir.is_empty() || !shader_cache_res_dir.is_empty()) {
		_initialize_cache();
	}
}

void ShaderRD::set_variant_define_text(int p_variant, const String &p_text) {
	ERR_FAIL_INDEX(p_variant, variant_defines.size());
	CharString new_text = p_text.utf8();
	if (strcmp(new_text.get_data(), variant_defines[p_variant].text.get_data()) == 0) {
		return;
	}

	variant_defines.write[p_variant].text = new_text;

	if (!shader_cache_user_dir.is_empty() || !shader_cache_res_dir.is_empty()) {
		_initialize_cache();
	}
}

String ShaderRD::get_general_defines() const {
	return String::utf8(general_defines.get_data());
}

void ShaderRD::add_general_defines_refresh_callback(GeneralDefinesRefreshCallback p_callback) {
	ERR_FAIL_NULL(p_callback);
	if (general_defines_refresh_callbacks.has(p_callback)) {
		return;
	}
	general_defines_refresh_callbacks.push_back(p_callback);
}

void ShaderRD::refresh_all_general_defines() {
	for (GeneralDefinesRefreshCallback callback : general_defines_refresh_callbacks) {
		callback();
	}
}

void ShaderRD::shaders_embedded_set_lock() {
	shader_versions_embedded_set_mutex.lock();
}

const ShaderRD::ShaderVersionPairSet &ShaderRD::shaders_embedded_set_get() {
	return shader_versions_embedded_set;
}

void ShaderRD::shaders_embedded_set_unlock() {
	shader_versions_embedded_set_mutex.unlock();
}

void ShaderRD::set_shader_cache_user_dir(const String &p_dir) {
	shader_cache_user_dir = p_dir;
}

const String &ShaderRD::get_shader_cache_user_dir() {
	return shader_cache_user_dir;
}

void ShaderRD::set_shader_cache_res_dir(const String &p_dir) {
	shader_cache_res_dir = p_dir;
}

const String &ShaderRD::get_shader_cache_res_dir() {
	return shader_cache_res_dir;
}

static const char *shader_cache_extras_magic = "GDSX";
static const uint32_t shader_cache_extras_version = 1;

void ShaderRD::set_shader_cache_extras_path(const String &p_path) {
	MutexLock lock(shader_cache_extras_mutex);
	shader_cache_extras_path = p_path;
	shader_cache_extras_indexed = false;
	shader_cache_extras_index.clear();
}

bool ShaderRD::are_shader_cache_extras_loaded() {
	MutexLock lock(shader_cache_extras_mutex);
	return shader_cache_extras_indexed;
}

PackedByteArray ShaderRD::build_shader_cache_extras(const Vector<Pair<String, Vector<uint8_t>>> &p_files) {
	// Header and index first, so the reader can index the file from its start.
	Vector<CharString> paths;
	uint64_t index_size = 4 + 4 + 4;
	for (const Pair<String, Vector<uint8_t>> &file : p_files) {
		paths.push_back(file.first.utf8());
		index_size += 4 + paths[paths.size() - 1].length() + 8 + 8;
	}

	PackedByteArray bytes;
	uint64_t total = index_size;
	for (const Pair<String, Vector<uint8_t>> &file : p_files) {
		total += file.second.size();
	}
	bytes.resize(total);
	uint8_t *w = bytes.ptrw();
	uint64_t pos = 0;
	auto put_32 = [&](uint32_t p_value) {
		encode_uint32(p_value, w + pos);
		pos += 4;
	};
	auto put_64 = [&](uint64_t p_value) {
		encode_uint64(p_value, w + pos);
		pos += 8;
	};

	memcpy(w + pos, shader_cache_extras_magic, 4);
	pos += 4;
	put_32(shader_cache_extras_version);
	put_32(p_files.size());
	uint64_t data_offset = index_size;
	for (int i = 0; i < p_files.size(); i++) {
		put_32(paths[i].length());
		memcpy(w + pos, paths[i].get_data(), paths[i].length());
		pos += paths[i].length();
		put_64(data_offset);
		put_64(p_files[i].second.size());
		data_offset += p_files[i].second.size();
	}
	for (const Pair<String, Vector<uint8_t>> &file : p_files) {
		memcpy(w + pos, file.second.ptr(), file.second.size());
		pos += file.second.size();
	}
	DEV_ASSERT(pos == total);
	return bytes;
}

Ref<FileAccess> ShaderRD::_open_from_extras(const String &p_relative_path) {
	ExtrasEntry entry;
	String path;
	{
		MutexLock lock(shader_cache_extras_mutex);
		if (shader_cache_extras_path.is_empty()) {
			return Ref<FileAccess>();
		}
		if (!shader_cache_extras_indexed) {
			// Not delivered yet, most likely; try again on the next miss. The
			// platform writes the file in one step, so it is complete once it exists.
			if (!FileAccess::exists(shader_cache_extras_path)) {
				return Ref<FileAccess>();
			}
			Ref<FileAccess> f = FileAccess::open(shader_cache_extras_path, FileAccess::READ);
			if (f.is_null()) {
				return Ref<FileAccess>();
			}
			shader_cache_extras_indexed = true; // Whatever the outcome, index it once.
			char magic[5] = {};
			f->get_buffer((uint8_t *)magic, 4);
			if (String(magic) != shader_cache_extras_magic || f->get_32() != shader_cache_extras_version) {
				ERR_PRINT(vformat("Shader cache extras at '%s' are not in a format this build reads; the shaders they hold will compile from source when first used.", shader_cache_extras_path));
				return Ref<FileAccess>();
			}
			const uint32_t count = f->get_32();
			for (uint32_t i = 0; i < count && !f->eof_reached(); i++) {
				const uint32_t path_length = f->get_32();
				Vector<uint8_t> path_utf8;
				path_utf8.resize(path_length);
				f->get_buffer(path_utf8.ptrw(), path_length);
				ExtrasEntry e;
				e.offset = f->get_64();
				e.size = f->get_64();
				shader_cache_extras_index[String::utf8((const char *)path_utf8.ptr(), path_length)] = e;
			}
			print_verbose(vformat("Shader cache extras: indexed %d cache file(s) from '%s'.", shader_cache_extras_index.size(), shader_cache_extras_path));
		}
		const ExtrasEntry *found = shader_cache_extras_index.getptr(p_relative_path);
		if (found == nullptr) {
			return Ref<FileAccess>();
		}
		entry = *found;
		path = shader_cache_extras_path;
	}

	// The cache reader in _load_from_cache() reads exactly the bytes it needs, so a
	// handle positioned at the entry behaves as the entry's own file.
	Ref<FileAccess> f = FileAccess::open(path, FileAccess::READ);
	if (f.is_valid()) {
		f->seek(entry.offset);
	}
	return f;
}

void ShaderRD::set_shader_cache_save_compressed(bool p_enable) {
	shader_cache_save_compressed = p_enable;
}

void ShaderRD::set_shader_cache_save_compressed_zstd(bool p_enable) {
	shader_cache_save_compressed_zstd = p_enable;
}

void ShaderRD::set_shader_cache_save_debug(bool p_enable) {
	shader_cache_save_debug = p_enable;
}

Vector<RD::ShaderStageSPIRVData> ShaderRD::compile_stages(const Vector<String> &p_stage_sources, const Vector<uint64_t> &p_dynamic_buffers, const String &p_shader_name) {
	RD::ShaderStageSPIRVData stage;
	Vector<RD::ShaderStageSPIRVData> stages;
	String error;
	RD::ShaderStage compilation_failed_stage = RD::SHADER_STAGE_MAX;
	bool compilation_failed = false;

#if defined(MODULE_GLSLANG_ENABLED) && defined(TOOLS_ENABLED)
	// GODOT_DUMP_SPIRV exists specifically to feed webgpu_tests' shader-corpus
	// validation, which is tuned for SHADER_SPIRV_VERSION_1_3 (the version the
	// WebGPU driver's own RenderingShaderContainerFormatWebGPU actually requests —
	// see rendering_shader_container_webgpu.h). A native (non-web) editor build
	// never links drivers/webgpu/ at all, so `driver` here is always some other
	// backend (Vulkan requests 1.4) — dumping its native SPIR-V produces a
	// version mismatch that has independently derailed three prior investigations
	// (webgpu_notes/TASKS.md Tasks 8.6, 8.8, 9.7: feeding 1.4 SPIR-V through the
	// 1.3-tuned preprocessing/conversion pipeline produces ~100+ generic, meaningless
	// failures). Since this dump's only real consumer is that WebGPU pipeline,
	// recompile a second copy of the same source forced to the WebGPU driver's
	// exact target (SHADER_SPIRV_VERSION_1_3, Vulkan-flavour GLSL 1.1) whenever
	// the active driver isn't already at that version, so the dump reflects what
	// the WebGPU driver would actually produce rather than whichever driver
	// happens to be running the editor. Guarded by TOOLS_ENABLED since
	// GODOT_DUMP_SPIRV is only ever used against editor builds; export templates
	// never need this extra recompile.
	const bool dump_spirv = !OS::get_singleton()->get_environment("GODOT_DUMP_SPIRV").is_empty();
#endif

	for (int64_t i = 0; i < p_stage_sources.size() && !compilation_failed; i++) {
		if (p_stage_sources[i].is_empty()) {
			continue;
		}

		stage.spirv = RD::get_singleton()->shader_compile_spirv_from_source(RD::ShaderStage(i), p_stage_sources[i], RD::SHADER_LANGUAGE_GLSL, &error);
		stage.dynamic_buffers = p_dynamic_buffers;
		stage.shader_stage = RD::ShaderStage(i);
		stage.dump_override_spirv.clear();
#if defined(MODULE_GLSLANG_ENABLED) && defined(TOOLS_ENABLED)
		// The SPIR-V version is per stage (Vulkan builds ray tracing stages at 1.4).
		const bool need_dump_override = dump_spirv && RD::get_singleton()->get_device_driver()->get_shader_container_format().get_shader_spirv_version(RD::ShaderStage(i)) != RD::SHADER_SPIRV_VERSION_1_3;
		if (need_dump_override && !stage.spirv.is_empty()) {
			String dump_error;
			stage.dump_override_spirv = compile_glslang_shader(RD::ShaderStage(i), ShaderIncludeDB::parse_include_files(p_stage_sources[i]), RD::SHADER_LANGUAGE_VULKAN_VERSION_1_1, RD::SHADER_SPIRV_VERSION_1_3, &dump_error);
			if (stage.dump_override_spirv.is_empty()) {
				WARN_PRINT(vformat("GODOT_DUMP_SPIRV: failed to recompile '%s' stage %d at SPIR-V 1.3 for dump: %s", p_shader_name, i, dump_error));
			}
		}
#endif
		if (!stage.spirv.is_empty()) {
			stages.push_back(stage);

		} else {
			compilation_failed_stage = RD::ShaderStage(i);
			compilation_failed = true;
		}
	}

	if (compilation_failed) {
		ERR_PRINT("Error compiling " + String(compilation_failed_stage == RD::SHADER_STAGE_COMPUTE ? "Compute " : (compilation_failed_stage == RD::SHADER_STAGE_VERTEX ? "Vertex" : "Fragment")) + " shader.");
		ERR_PRINT(error);

#ifdef DEBUG_ENABLED
		ERR_PRINT("code:\n" + p_stage_sources[compilation_failed_stage].get_with_code_lines());
#endif

		return Vector<RD::ShaderStageSPIRVData>();
	} else {
		return stages;
	}
}

PackedByteArray ShaderRD::save_shader_cache_bytes(const LocalVector<int> &p_variants, const Vector<Vector<uint8_t>> &p_variant_data) {
	uint32_t variant_count = p_variants.size();
	PackedByteArray bytes;
	int64_t total_size = 0;
	total_size += 4 + sizeof(uint32_t) * 2;
	for (uint32_t i = 0; i < variant_count; i++) {
		total_size += sizeof(uint32_t) + p_variant_data[p_variants[i]].size();
	}

	bytes.resize(total_size);

	uint8_t *bytes_ptr = bytes.ptrw();
	memcpy(bytes_ptr, shader_file_header, 4);
	bytes_ptr += 4;

	*(uint32_t *)(bytes_ptr) = cache_file_version;
	bytes_ptr += sizeof(uint32_t);

	*(uint32_t *)(bytes_ptr) = variant_count;
	bytes_ptr += sizeof(uint32_t);

	for (uint32_t i = 0; i < variant_count; i++) {
		int variant_id = p_variants[i];
		*(uint32_t *)(bytes_ptr) = uint32_t(p_variant_data[variant_id].size());
		bytes_ptr += sizeof(uint32_t);

		memcpy(bytes_ptr, p_variant_data[variant_id].ptr(), p_variant_data[variant_id].size());
		bytes_ptr += p_variant_data[variant_id].size();
	}

	DEV_ASSERT((bytes.ptrw() + bytes.size()) == bytes_ptr);
	return bytes;
}

String ShaderRD::shader_cache_user_dir;
String ShaderRD::shader_cache_res_dir;
String ShaderRD::shader_cache_extras_path;
Mutex ShaderRD::shader_cache_extras_mutex;
bool ShaderRD::shader_cache_extras_indexed = false;
HashMap<String, ShaderRD::ExtrasEntry> ShaderRD::shader_cache_extras_index;
bool ShaderRD::shader_cache_save_compressed = true;
bool ShaderRD::shader_cache_save_compressed_zstd = true;
bool ShaderRD::shader_cache_save_debug = true;

ShaderRD::~ShaderRD() {
	LocalVector<RID> remaining = version_owner.get_owned_list();
	if (remaining.size()) {
		ERR_PRINT(itos(remaining.size()) + " shaders of type " + name + " were never freed");
		for (const RID &version_rid : remaining) {
			version_free(version_rid);
		}
	}
}
