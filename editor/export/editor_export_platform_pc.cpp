/**************************************************************************/
/*  editor_export_platform_pc.cpp                                         */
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

#include "editor_export_platform_pc.h"

#include "core/config/project_settings.h"
#include "core/io/dir_access.h"
#include "core/io/file_access.h"
#include "core/io/zip_io.h"
#include "core/os/os.h"
#include "core/os/shared_object.h"
#include "scene/resources/image_texture.h" // IWYU pragma: keep. Misdetection of `logo`.

void EditorExportPlatformPC::get_preset_features(const Ref<EditorExportPreset> &p_preset, List<String> *r_features) const {
	if (p_preset->get("texture_format/s3tc_bptc")) {
		r_features->push_back("s3tc");
		r_features->push_back("bptc");
	}
	if (p_preset->get("texture_format/etc2_astc")) {
		r_features->push_back("etc2");
		r_features->push_back("astc");
	}
	if (!p_preset->is_dedicated_server() && p_preset->get("shader_baker/enabled")) {
		// Don't use the shader baker if exporting as a dedicated server, as no rendering is performed.
		r_features->push_back("shader_baker");
	}
	// PC platforms only have one architecture per export, since
	// we export a single executable instead of a bundle.
	r_features->push_back(p_preset->get("binary_format/architecture"));
}

void EditorExportPlatformPC::get_export_options(List<ExportOption> *r_options) const {
	String ext_filter = (get_os_name() == "Windows") ? "*.exe" : "";
	r_options->push_back(ExportOption(PropertyInfo(Variant::STRING, "custom_template/debug", PROPERTY_HINT_GLOBAL_FILE, ext_filter), ""));
	r_options->push_back(ExportOption(PropertyInfo(Variant::STRING, "custom_template/release", PROPERTY_HINT_GLOBAL_FILE, ext_filter), ""));

	r_options->push_back(ExportOption(PropertyInfo(Variant::INT, "debug/export_console_wrapper", PROPERTY_HINT_ENUM, "No,Debug Only,Debug and Release"), 1));
	r_options->push_back(ExportOption(PropertyInfo(Variant::INT, "debug/export_debug_symbols", PROPERTY_HINT_ENUM, "No,Debug Only,Debug and Release"), 0));

	r_options->push_back(ExportOption(PropertyInfo(Variant::BOOL, "binary_format/embed_pck"), false));

	r_options->push_back(ExportOption(PropertyInfo(Variant::BOOL, "texture_format/s3tc_bptc"), true));
	r_options->push_back(ExportOption(PropertyInfo(Variant::BOOL, "texture_format/etc2_astc"), false));

	r_options->push_back(ExportOption(PropertyInfo(Variant::BOOL, "shader_baker/enabled"), false));
}

String EditorExportPlatformPC::get_export_option_warning(const EditorExportPreset *p_preset, const StringName &p_name) const {
	if (p_name == "shader_baker/enabled" && bool(p_preset->get("shader_baker/enabled"))) {
		String export_renderer = GLOBAL_GET("rendering/renderer/rendering_method");
		if (OS::get_singleton()->get_current_rendering_method() == "gl_compatibility") {
			return TTR("\"Shader Baker\" is not supported when using the Compatibility renderer.");
		} else if (OS::get_singleton()->get_current_rendering_method() != export_renderer) {
			return vformat(TTR("The editor is currently using a different renderer than what the target platform will use. \"Shader Baker\" won't be able to include core shaders. Switch to the \"%s\" renderer temporarily to fix this."), export_renderer);
		}
	}

	return String();
}

String EditorExportPlatformPC::get_name() const {
	return name;
}

String EditorExportPlatformPC::get_os_name() const {
	return os_name;
}

Ref<Texture2D> EditorExportPlatformPC::get_logo() const {
	return logo;
}

void EditorExportPlatformPC::check_export_template_debugsymbols(const String &p_template_path, String *r_err) const {
	if (FileAccess::exists(p_template_path + ".debugsymbols")) {
		return;
	}

	if (FileAccess::exists(p_template_path + ".debugsymbols.zip")) {
		return;
	}

	if (FileAccess::exists(p_template_path.get_base_dir().path_join(get_official_debugsymbols_file_name(p_template_path.get_file())))) {
		return;
	}

	// Not found.
	if (r_err) {
		*r_err += vformat(TTR("Export Debug Symbols is set, but no export template .debugsymbols nor .debugsymbols.zip found for: %s"), p_template_path.get_file()) + "\n";
	}
}

bool EditorExportPlatformPC::has_valid_export_configuration(const Ref<EditorExportPreset> &p_preset, String &r_error, bool &r_missing_templates, bool p_debug) const {
	String err;
	bool valid = false;

	// Look for export templates (first official, and if defined custom templates).
	String arch = p_preset->get("binary_format/architecture");
	String dtemplate_path = find_export_template(get_template_file_name("debug", arch), &err);
	String rtemplate_path = find_export_template(get_template_file_name("release", arch), &err);
	bool dvalid = dtemplate_path != "";
	bool rvalid = rtemplate_path != "";

	String dcustom_template_path = p_preset->get("custom_template/debug");
	dcustom_template_path = dcustom_template_path.strip_edges();
	if (dcustom_template_path != "") {
		dtemplate_path = dcustom_template_path;
		dvalid = FileAccess::exists(dcustom_template_path);
		if (!dvalid) {
			err += TTR("Custom debug template not found.") + "\n";
		}
	}

	String rcustom_template_path = p_preset->get("custom_template/release");
	rcustom_template_path = rcustom_template_path.strip_edges();
	if (rcustom_template_path != "") {
		rtemplate_path = rcustom_template_path;
		rvalid = FileAccess::exists(rcustom_template_path);
		if (!rvalid) {
			err += TTR("Custom release template not found.") + "\n";
		}
	}

	// Warn if the debug symbols for the effectively used  files are not found.
	int debug_symbol_mode = p_preset->get("debug/export_debug_symbols");
	if (debug_symbol_mode > 0) {
		if (dvalid) {
			check_export_template_debugsymbols(dtemplate_path, &err);
		}
		if (rvalid && debug_symbol_mode == 2) {
			check_export_template_debugsymbols(rtemplate_path, &err);
		}
	}

	valid = dvalid || rvalid;
	r_missing_templates = !valid;

	bool uses_s3tc_bptc = p_preset->get("texture_format/s3tc_bptc");
	bool uses_etc2_astc = p_preset->get("texture_format/etc2_astc");

	if (!uses_s3tc_bptc && !uses_etc2_astc) {
		valid = false;
		err += TTR("A texture format must be selected to export the project. Please select at least one texture format.");
	}

	bool sparse_enabled = p_preset->is_sparse_pck_enabled();
	Vector<String> sparse_downloadable_filters = p_preset->get_sparse_downloadable_filters();
	String sparse_downloadable_dir = p_preset->get_sparse_downloadable_dir();
	if (sparse_enabled && !sparse_downloadable_filters.is_empty() && sparse_downloadable_dir.strip_edges().is_empty()) {
		// TODO: This needs to happen for every applicable platform (unfortunately).
		valid = false;
		err += TTR("No output directory set for downloadable resources.") + "\n";
	}

	if (!err.is_empty()) {
		r_error = err;
	}
	return valid;
}

bool EditorExportPlatformPC::has_valid_project_configuration(const Ref<EditorExportPreset> &p_preset, String &r_error) const {
	return true;
}

Error EditorExportPlatformPC::export_project(const Ref<EditorExportPreset> &p_preset, bool p_debug, const String &p_path, BitField<EditorExportPlatform::DebugFlags> p_flags, bool p_notify) {
	ExportNotifier notifier(*this, p_preset, p_debug, p_path, p_flags, p_notify);

	Error err = prepare_template(p_preset, p_debug, p_path, p_flags);
	if (err == OK) {
		err = modify_template(p_preset, p_debug, p_path, p_flags);
	}
	if (err == OK) {
		err = export_project_data(p_preset, p_debug, p_path, p_flags);
	}

	return err;
}

Error EditorExportPlatformPC::_unzip_debugsymbols(Ref<DirAccess> &p_da, const String &p_path, const String &p_symbols_path, const String &p_zip_path) {
	PackedByteArray extracted_data;
	{
		Ref<FileAccess> zip_access;
		zlib_filefunc64_def io = zipio_create_io(&zip_access);
		unzFile uzf = unzOpen2_64(p_zip_path.utf8().get_data(), &io);
		if (!uzf) {
			add_message(EXPORT_MESSAGE_WARNING, TTR("Prepare Templates"), vformat(TTR("Could not find debug symbols to export: \"%s\"."), p_zip_path));
			return ERR_FILE_NOT_FOUND;
		}

		int err = UNZ_OK;

		// Locate and open the file.
		err = godot_unzip_locate_file(uzf, p_symbols_path, true);
		if (err != UNZ_OK) {
			unzClose(uzf);
			add_message(EXPORT_MESSAGE_WARNING, TTR("Prepare Templates"), vformat(TTR("Could not find debug symbols to export: \"%s\" \"%s\"."), p_symbols_path, p_zip_path));
			return ERR_FILE_NOT_FOUND;
		}

		err = unzOpenCurrentFile(uzf);
		if (err != UNZ_OK) {
			unzClose(uzf);
			add_message(EXPORT_MESSAGE_WARNING, TTR("Prepare Templates"), vformat(TTR("Could not open debug symbols to export: \"%s\" \"%s\"."), p_symbols_path, p_zip_path));
			return ERR_FILE_CANT_OPEN;
		}

		// Read the file info.
		unz_file_info64 info;
		err = unzGetCurrentFileInfo64(uzf, &info, nullptr, 0, nullptr, 0, nullptr, 0);
		if (err != UNZ_OK) {
			unzCloseCurrentFile(uzf);
			unzClose(uzf);
			add_message(EXPORT_MESSAGE_WARNING, TTR("Prepare Templates"), vformat(TTR("Could not open debug symbols to export: \"%s\" \"%s\"."), p_symbols_path, p_zip_path));
			return ERR_FILE_CANT_OPEN;
		}

		// Read the file data.
		extracted_data.resize(info.uncompressed_size);
		uint8_t *buffer = extracted_data.ptrw();
		int64_t to_read = extracted_data.size();
		while (to_read > 0) {
			int chunk_size = static_cast<int>(MIN(to_read, INT_MAX));
			int bytes_read_current = unzReadCurrentFile(uzf, buffer, chunk_size);
			if (bytes_read_current < 0 || (bytes_read_current == UNZ_EOF && to_read != 0)) {
				unzCloseCurrentFile(uzf);
				unzClose(uzf);
				add_message(EXPORT_MESSAGE_WARNING, TTR("Prepare Templates"), vformat(TTR("Could not open debug symbols to export: \"%s\" \"%s\"."), p_symbols_path, p_zip_path));
				return ERR_FILE_CANT_READ;
			}
			buffer += bytes_read_current;
			to_read -= bytes_read_current;
		}

		// Verify the data and return.
		err = unzCloseCurrentFile(uzf);
		if (err != UNZ_OK) {
			unzClose(uzf);
			add_message(EXPORT_MESSAGE_WARNING, TTR("Prepare Templates"), vformat(TTR("Could not open debug symbols to export: \"%s\" \"%s\"."), p_symbols_path, p_zip_path));
			return ERR_FILE_CANT_READ;
		}
		unzClose(uzf);
	}

	// Prepare target file.
	Ref<FileAccess> f = FileAccess::open(p_path, FileAccess::WRITE);
	if (f.is_null()) {
		add_message(EXPORT_MESSAGE_WARNING, TTR("Prepare Templates"), vformat(TTR("Failed to copy file \"%s\"."), p_path));
		return ERR_CANT_CREATE;
	}
	f->store_buffer(extracted_data);

	return OK;
}

bool EditorExportPlatformPC::_copy_debugsymbols(Ref<DirAccess> &p_da, const String &p_path, const String &p_symbols_path, Error &r_err) {
	r_err = OK;

	String sym_path = p_symbols_path + ".debugsymbols";
	String zip_path = p_symbols_path + ".debugsymbols.zip";
	String zip_path_full = p_symbols_path.simplify_path().path_join(get_official_debugsymbols_file_name(p_symbols_path.get_file()));

	if (FileAccess::exists(sym_path)) {
		r_err = p_da->copy(sym_path, p_path + ".debugsymbols");
	} else if (FileAccess::exists(zip_path)) {
		r_err = _unzip_debugsymbols(p_da, p_path + ".debugsymbols", p_symbols_path.get_file() + ".debugsymbols", p_symbols_path + ".debugsymbols.zip");
	} else if (FileAccess::exists(zip_path_full)) {
		r_err = _unzip_debugsymbols(p_da, p_path + ".debugsymbols", p_symbols_path.get_file() + ".debugsymbols", zip_path_full);
	} else {
		return false;
	}
	Vector<String> exec_debug_ids = OS::get_singleton()->get_debug_build_id(p_path);
	Vector<String> symb_debug_ids = OS::get_singleton()->get_debug_build_id(p_path + ".debugsymbols");
	print_verbose(vformat("Executable debug IDs: %s", exec_debug_ids));
	print_verbose(vformat("Symbols debug IDs: %s", symb_debug_ids));
	if (exec_debug_ids != symb_debug_ids) {
		add_message(EXPORT_MESSAGE_WARNING, TTR("Prepare Templates"), vformat(TTR("Executable and symbols debug ID mismatch: %s != %s."), exec_debug_ids, symb_debug_ids));
		return false;
	}
	if (r_err == OK) {
		r_err = fixup_debug_symbol_link(p_path, p_path.get_file() + ".debugsymbols");
	}

	return r_err == OK;
}

Error EditorExportPlatformPC::prepare_template(const Ref<EditorExportPreset> &p_preset, bool p_debug, const String &p_path, BitField<EditorExportPlatform::DebugFlags> p_flags) {
	if (!DirAccess::exists(p_path.get_base_dir())) {
		add_message(EXPORT_MESSAGE_ERROR, TTR("Prepare Template"), TTR("The given export path doesn't exist."));
		return ERR_FILE_BAD_PATH;
	}

	String custom_debug = p_preset->get("custom_template/debug");
	String custom_release = p_preset->get("custom_template/release");

	String template_path = p_debug ? custom_debug : custom_release;

	template_path = template_path.strip_edges();

	if (template_path.is_empty()) {
		template_path = find_export_template(get_template_file_name(p_debug ? "debug" : "release", p_preset->get("binary_format/architecture")));
	}

	if (!template_path.is_empty() && !FileAccess::exists(template_path)) {
		add_message(EXPORT_MESSAGE_ERROR, TTR("Prepare Template"), vformat(TTR("Template file not found: \"%s\"."), template_path));
		return ERR_FILE_NOT_FOUND;
	}

	// Matching the extensions in platform/windows/console_wrapper_windows.cpp
	static const char *const wrapper_extensions[] = {
		".console.exe",
		"_console.exe",
		" console.exe",
		"console.exe",
		nullptr,
	};

	int con_wrapper_mode = p_preset->get("debug/export_console_wrapper");
	bool copy_wrapper = (con_wrapper_mode == 1 && p_debug) || (con_wrapper_mode == 2);

	int debug_symbols_mode = p_preset->get("debug/export_debug_symbols");
	bool copy_debug_symbols = (debug_symbols_mode == 1 && p_debug) || (debug_symbols_mode == 2);

	Ref<DirAccess> da = DirAccess::create(DirAccess::ACCESS_FILESYSTEM);
	da->make_dir_recursive(p_path.get_base_dir());
	Error err = da->copy(template_path, p_path, get_chmod_flags());
	if (err == OK && copy_wrapper) {
		for (int i = 0; wrapper_extensions[i]; ++i) {
			const String wrapper_path = template_path.get_basename() + wrapper_extensions[i];
			if (FileAccess::exists(wrapper_path)) {
				err = da->copy(wrapper_path, p_path.get_basename() + ".console.exe", get_chmod_flags());
				break;
			}
		}
	}
	if (err == OK && copy_debug_symbols) {
		// We don't copy symbols for the wrapper as they are trivial.
		_copy_debugsymbols(da, p_path, template_path, err);
	}
	if (err != OK) {
		add_message(EXPORT_MESSAGE_ERROR, TTR("Prepare Template"), TTR("Failed to copy export template."));
		return err;
	}

	return err;
}

Error EditorExportPlatformPC::export_project_data(const Ref<EditorExportPreset> &p_preset, bool p_debug, const String &p_path, BitField<EditorExportPlatform::DebugFlags> p_flags) {
	if (p_preset->get("binary_format/embed_pck") && p_preset->is_sparse_pck_enabled()) {
		// TODO: We should try and support this. If that can't be, then this should be warned about in the export dialog.
		add_message(EXPORT_MESSAGE_ERROR, TTR("PCK Embedding"), TTR("Embedded PCK cannot also be sparse."));
		return ERR_INVALID_PARAMETER;
	}

	String pck_path;
	if (p_preset->get("binary_format/embed_pck")) {
		pck_path = p_path;
	} else {
		pck_path = p_path.get_basename() + ".pck";
	}

	Error err = OK;
	Vector<SharedObject> so_files;

	if (p_preset->is_sparse_pck_enabled()) {
		err = save_pack_sparse(p_preset, p_debug, pck_path, &so_files);
	} else {
		int64_t embedded_pos;
		int64_t embedded_size;
		err = save_pack(p_preset, p_debug, pck_path, &so_files, nullptr, nullptr, p_preset->get("binary_format/embed_pck"), &embedded_pos, &embedded_size);
		if (err == OK && p_preset->get("binary_format/embed_pck")) {
			if (embedded_size >= 0x100000000 && String(p_preset->get("binary_format/architecture")).contains("32")) {
				add_message(EXPORT_MESSAGE_ERROR, TTR("PCK Embedding"), TTR("On 32-bit exports the embedded PCK cannot be bigger than 4 GiB."));
				return ERR_INVALID_PARAMETER;
			}

			err = fixup_embedded_pck(p_path, embedded_pos, embedded_size);
		}
	}

	if (err == OK && !so_files.is_empty()) {
		// If shared object files, copy them.
		Ref<DirAccess> da = DirAccess::create(DirAccess::ACCESS_FILESYSTEM);
		for (int i = 0; i < so_files.size() && err == OK; i++) {
			String src_path = ProjectSettings::get_singleton()->globalize_path(so_files[i].path);
			String target_path;
			if (so_files[i].target.is_empty()) {
				target_path = p_path.get_base_dir();
			} else {
				target_path = p_path.get_base_dir().path_join(so_files[i].target);
				da->make_dir_recursive(target_path);
			}
			target_path = target_path.path_join(src_path.get_file());

			if (da->dir_exists(src_path)) {
				err = da->make_dir_recursive(target_path);
				if (err == OK) {
					err = da->copy_dir(src_path, target_path, -1, true);
					if (err != OK) {
						add_message(EXPORT_MESSAGE_ERROR, TTR("GDExtension"), vformat(TTR("Failed to copy shared object \"%s\"."), src_path));
					}
				}
			} else {
				err = da->copy(src_path, target_path);
				if (err != OK) {
					add_message(EXPORT_MESSAGE_ERROR, TTR("GDExtension"), vformat(TTR("Failed to copy shared object \"%s\"."), src_path));
				}
				if (err == OK) {
					err = sign_shared_object(p_preset, p_debug, target_path);
				}
			}
		}
	}

	return err;
}

Error EditorExportPlatformPC::sign_shared_object(const Ref<EditorExportPreset> &p_preset, bool p_debug, const String &p_path) {
	return OK;
}

void EditorExportPlatformPC::set_name(const String &p_name) {
	name = p_name;
}

void EditorExportPlatformPC::set_os_name(const String &p_name) {
	os_name = p_name;
}

void EditorExportPlatformPC::set_logo(const Ref<Texture2D> &p_logo) {
	logo = p_logo;
}

void EditorExportPlatformPC::get_platform_features(List<String> *r_features) const {
	r_features->push_back("pc"); // Identify PC platforms as such.
}

void EditorExportPlatformPC::resolve_platform_feature_priorities(const Ref<EditorExportPreset> &p_preset, HashSet<String> &p_features) {
}

int EditorExportPlatformPC::get_chmod_flags() const {
	return chmod_flags;
}

void EditorExportPlatformPC::set_chmod_flags(int p_flags) {
	chmod_flags = p_flags;
}
