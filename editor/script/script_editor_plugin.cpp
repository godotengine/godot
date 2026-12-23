/**************************************************************************/
/*  script_editor_plugin.cpp                                              */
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

#include "script_editor_plugin.h"

#include "core/config/project_settings.h"
#include "core/io/config_file.h"
#include "core/io/file_access.h"
#include "core/io/json.h"
#include "core/io/resource_loader.h"
#include "core/io/resource_saver.h"
#include "core/object/callable_mp.h"
#include "core/object/class_db.h"
#include "core/object/editor_language.h"
#include "core/os/keyboard.h"
#include "core/os/os.h"
#include "core/string/fuzzy_search.h"
#include "core/variant/dictionary.h"
#include "core/version.h"
#include "editor/debugger/editor_debugger_node.h"
#include "editor/debugger/script_editor_debugger.h"
#include "editor/doc/editor_help.h"
#include "editor/doc/editor_help_search.h"
#include "editor/docks/editor_dock_manager.h"
#include "editor/docks/filesystem_dock.h"
#include "editor/docks/inspector_dock.h"
#include "editor/editor_interface.h"
#include "editor/editor_main_screen.h"
#include "editor/editor_node.h"
#include "editor/editor_string_names.h"
#include "editor/file_system/editor_paths.h"
#include "editor/gui/code_editor.h"
#include "editor/gui/editor_file_dialog.h"
#include "editor/gui/editor_toaster.h"
#include "editor/gui/filter_line_edit.h"
#include "editor/gui/window_wrapper.h"
#include "editor/inspector/editor_context_menu_plugin.h"
#include "editor/run/editor_run_bar.h"
#include "editor/scene/editor_scene_tabs.h"
#include "editor/script/find_in_files.h"
#include "editor/script/script_editor_base.h"
#include "editor/script/script_editor_navigation_marker.h"
#include "editor/script/script_text_editor.h"
#include "editor/script/syntax_highlighters.h"
#include "editor/script/text_editor.h"
#include "editor/settings/editor_command_palette.h"
#include "editor/settings/editor_settings.h"
#include "editor/shader/shader_create_dialog.h"
#include "editor/shader/shader_editor_plugin.h"
#include "editor/shader/shader_text_editor.h"
#include "editor/themes/editor_scale.h"
#include "editor/themes/editor_theme_manager.h"
#include "scene/gui/menu_bar.h"
#include "scene/gui/separator.h"
#include "scene/gui/tab_container.h"
#include "scene/gui/texture_rect.h"
#include "scene/main/node.h"
#include "scene/main/scene_tree.h"
#include "scene/main/window.h"
#include "servers/display/display_server.h"

void ScriptEditorQuickOpen::popup_dialog(const Vector<String> &p_functions, bool p_dontclear) {
	popup_centered_ratio(0.6);
	if (p_dontclear) {
		search_box->select_all();
	} else {
		search_box->clear();
	}
	search_box->grab_focus();
	functions = p_functions;
	_update_search();
}

void ScriptEditorQuickOpen::_text_changed(const String &p_newtext) {
	_update_search();
}

void ScriptEditorQuickOpen::_update_search() {
	search_options->clear();
	TreeItem *root = search_options->create_item();

	for (int i = 0; i < functions.size(); i++) {
		String file = functions[i];
		if ((search_box->get_text().is_empty() || file.containsn(search_box->get_text()))) {
			TreeItem *ti = search_options->create_item(root);
			ti->set_text(0, file);
			if (root->get_first_child() == ti) {
				ti->select(0);
			}
		}
	}

	get_ok_button()->set_disabled(root->get_first_child() == nullptr);
}

void ScriptEditorQuickOpen::_confirmed() {
	TreeItem *ti = search_options->get_selected();
	if (!ti) {
		return;
	}
	int line = ti->get_text(0).get_slicec(':', 1).to_int();

	emit_signal(SNAME("goto_line"), line - 1);
	hide();
}

void ScriptEditorQuickOpen::_notification(int p_what) {
	switch (p_what) {
		case NOTIFICATION_ENTER_TREE: {
			connect(SceneStringName(confirmed), callable_mp(this, &ScriptEditorQuickOpen::_confirmed));
		} break;

		case NOTIFICATION_EXIT_TREE: {
			disconnect(SceneStringName(confirmed), callable_mp(this, &ScriptEditorQuickOpen::_confirmed));
		} break;
	}
}

void ScriptEditorQuickOpen::_bind_methods() {
	ADD_SIGNAL(MethodInfo("goto_line", PropertyInfo(Variant::INT, "line")));
}

ScriptEditorQuickOpen::ScriptEditorQuickOpen() {
	set_ok_button_text(TTRC("Open"));
	get_ok_button()->set_disabled(true);
	set_hide_on_ok(false);

	VBoxContainer *vbc = memnew(VBoxContainer);
	add_child(vbc);

	search_box = memnew(FilterLineEdit);
	vbc->add_margin_child(TTRC("Search:"), search_box);
	search_box->connect(SceneStringName(text_changed), callable_mp(this, &ScriptEditorQuickOpen::_text_changed));
	register_text_enter(search_box);

	search_options = memnew(Tree);
	search_box->set_forward_control(search_options);
	search_options->set_auto_translate_mode(AUTO_TRANSLATE_MODE_DISABLED);
	search_options->set_hide_root(true);
	search_options->set_hide_folding(true);
	search_options->add_theme_constant_override("draw_guides", 1);
	vbc->add_margin_child(TTRC("Matches:"), search_options, true);
	search_options->connect("item_activated", callable_mp(this, &ScriptEditorQuickOpen::_confirmed));
}

/////////////////////////////////

void DocumentList::_notification(int p_what) {
	switch (p_what) {
		case NOTIFICATION_THEME_CHANGED: {
			filter->set_right_icon(get_editor_theme_icon(SNAME("Search")));
			item_list->set_fixed_icon_size(Vector2i(1, 1) * get_theme_constant("class_icon_size", EditorStringName(Editor)));

			const Ref<Texture2D> &help_icon = get_editor_theme_icon(SNAME("Help"));
			for (ItemData &item : items) {
				Control *editor = document_editor_container->tab_container->get_tab_control(item.index);
				ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(editor);
				EditorHelp *eh = Object::cast_to<EditorHelp>(editor);
				if (seb) {
					item.icon = seb->get_theme_icon();
				} else if (eh) {
					item.icon = help_icon;
				}
			}
			_update_item_list();
		} break;
	}
}

Variant DocumentList::get_drag_data_fw(const Point2 &p_point, Control *p_from) {
	Node *cur_node = document_editor_container->tab_container->get_current_tab_control();
	if (cur_node == nullptr) {
		return Variant();
	}

	HBoxContainer *drag_preview = memnew(HBoxContainer);
	String preview_name;
	Ref<Texture2D> preview_icon;

	ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(cur_node);
	if (seb) {
		preview_name = seb->get_document_name();
		preview_icon = seb->get_theme_icon();
	}
	EditorHelp *eh = Object::cast_to<EditorHelp>(cur_node);
	if (eh) {
		preview_name = eh->get_class();
		preview_icon = get_editor_theme_icon(SNAME("Help"));
	}

	if (preview_icon.is_valid()) {
		TextureRect *tf = memnew(TextureRect);
		tf->set_texture(preview_icon);
		tf->set_stretch_mode(TextureRect::STRETCH_KEEP_CENTERED);
		drag_preview->add_child(tf);
	}
	Label *label = memnew(Label(preview_name));
	label->set_auto_translate_mode(AUTO_TRANSLATE_MODE_DISABLED); // Don't translate script names and class names.
	drag_preview->add_child(label);
	set_drag_preview(drag_preview);

	Dictionary drag_data;
	drag_data["type"] = "script_list_element";
	drag_data["script_list_element"] = cur_node;
	drag_data["editor"] = document_editor_container->config_section;

	return drag_data;
}

bool DocumentList::can_drop_data_fw(const Point2 &p_point, const Variant &p_data, Control *p_from) const {
	Dictionary d = p_data;
	const String type = d.get("type", "");

	if (type == "script_list_element") {
		if (d["editor"] != document_editor_container->config_section) {
			return false;
		}
		Node *node = Object::cast_to<Node>(d["script_list_element"]);

		if (Object::cast_to<ScriptEditorBase>(node) || Object::cast_to<EditorHelp>(node)) {
			return true;
		}
	}

	if (type == "files") {
		Vector<String> files = d["files"];

		if (files.is_empty()) {
			return false; // Weird.
		}

		for (const String &file : files) {
			if (document_editor_container->can_open_file(file)) {
				return true;
			}
		}
		return false;
	}

	return false;
}

void DocumentList::drop_data_fw(const Point2 &p_point, const Variant &p_data, Control *p_from) {
	if (!can_drop_data_fw(p_point, p_data, p_from)) {
		return;
	}

	Dictionary d = p_data;
	const String type = d.get("type", "");

	if (type == "script_list_element") {
		Node *node = Object::cast_to<Node>(d["script_list_element"]);

		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(node);
		EditorHelp *eh = Object::cast_to<EditorHelp>(node);
		if (seb || eh) {
			int new_index = 0;
			if (item_list->get_item_count() > 0) {
				int pos = 0;
				if (p_point == Vector2(Math::INF, Math::INF)) {
					if (item_list->is_anything_selected()) {
						pos = item_list->get_selected_items()[0];
					}
				} else {
					pos = item_list->get_item_at_position(p_point);
				}
				new_index = item_list->get_item_metadata(pos);
			}
			TabContainer *tab_container = document_editor_container->tab_container;
			tab_container->move_child(node, new_index);
			tab_container->set_current_tab(new_index);
			update_list();
		}
	}

	if (type == "files") {
		Vector<String> files = d["files"];

		int new_index = 0;
		if (item_list->get_item_count() > 0) {
			int pos = 0;
			if (p_point == Vector2(Math::INF, Math::INF)) {
				if (item_list->is_anything_selected()) {
					pos = item_list->get_selected_items()[0];
				}
			} else {
				pos = item_list->get_item_at_position(p_point);
			}
			new_index = item_list->get_item_metadata(pos);
		}
		TabContainer *tab_container = document_editor_container->tab_container;
		int num_tabs_before = tab_container->get_tab_count();
		for (const String &file : files) {
			if (!document_editor_container->can_open_file(file)) {
				continue;
			}

			Ref<Resource> res = document_editor_container->open_file(file);
			if (res.is_valid()) {
				const int num_tabs = tab_container->get_tab_count();
				if (num_tabs > num_tabs_before) {
					tab_container->move_child(tab_container->get_tab_control(tab_container->get_tab_count() - 1), new_index);
					num_tabs_before = num_tabs;
				} else if (num_tabs > 0) { // Maybe script was already open.
					tab_container->move_child(tab_container->get_current_tab_control(), new_index);
				}
			}
		}
		if (tab_container->get_tab_count() > 0) {
			tab_container->set_current_tab(new_index);
		}
		update_list();
	}
}

void DocumentList::_document_selected(int p_index) {
	document_editor_container->_go_to_tab(item_list->get_item_metadata(p_index), true);
}

void DocumentList::_document_clicked(int p_index, Vector2 p_local_mouse_pos, MouseButton p_mouse_button_index) {
	if (p_mouse_button_index == MouseButton::MIDDLE) {
		_document_selected(p_index);
		document_editor_container->_menu_option(DocumentEditorContainer::FILE_MENU_CLOSE);
	}

	if (p_mouse_button_index == MouseButton::RIGHT) {
		_show_context_menu();
	}
}

void DocumentList::_show_context_menu() {
	context_menu->clear(false);

	int selected = document_editor_container->tab_container->get_current_tab();
	if (selected < 0) {
		return;
	}

	ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(document_editor_container->tab_container->get_tab_control(selected));
	const Ref<Resource> res = seb ? seb->get_edited_resource() : Ref<Resource>();
	const Ref<Script> script = res;
	{
		if (seb) {
			context_menu->add_icon_shortcut(get_editor_theme_icon(SNAME("Save")), ED_GET_SHORTCUT("script_editor/save"), DocumentEditorContainer::FILE_MENU_SAVE);
			context_menu->add_separator();
		}
		context_menu->add_icon_shortcut(get_editor_theme_icon(SNAME("Close")), ED_GET_SHORTCUT("script_editor/close_file"), DocumentEditorContainer::FILE_MENU_CLOSE);
		context_menu->add_shortcut(ED_GET_SHORTCUT("script_editor/close_other_tabs"), DocumentEditorContainer::FILE_MENU_CLOSE_OTHER_TABS);
		context_menu->add_shortcut(ED_GET_SHORTCUT("script_editor/close_tabs_below"), DocumentEditorContainer::FILE_MENU_CLOSE_TABS_BELOW);
		context_menu->add_shortcut(ED_GET_SHORTCUT("script_editor/close_all"), DocumentEditorContainer::FILE_MENU_CLOSE_ALL);
		if (document_editor_container->is_main_editor) {
			context_menu->add_shortcut(ED_GET_SHORTCUT("script_editor/close_docs"), DocumentEditorContainer::FILE_MENU_CLOSE_DOCS);
		}
		context_menu->add_separator();

		if (document_editor_container->is_main_editor && script.is_valid() && script->is_tool()) {
			context_menu->add_shortcut(ED_GET_SHORTCUT("script_editor/reload_script_soft"), DocumentEditorContainer::FILE_MENU_SOFT_RELOAD_TOOL);
			context_menu->add_icon_shortcut(get_editor_theme_icon(SNAME("Play")), ED_GET_SHORTCUT("script_editor/run_file"), DocumentEditorContainer::FILE_MENU_RUN);
			context_menu->add_separator();
		}

		if (seb) {
			context_menu->add_shortcut(ED_GET_SHORTCUT("script_editor/copy_path"), DocumentEditorContainer::FILE_MENU_COPY_PATH);
			context_menu->add_shortcut(ED_GET_SHORTCUT("script_editor/copy_uid"), DocumentEditorContainer::FILE_MENU_COPY_UID);
			context_menu->add_icon_shortcut(get_editor_theme_icon(SNAME("ShowInFileSystem")), ED_GET_SHORTCUT("script_editor/show_in_file_system"), DocumentEditorContainer::FILE_MENU_SHOW_IN_FILE_SYSTEM);
			if (document_editor_container->is_main_editor) {
				if (script.is_valid()) {
					const PackedStringArray doc_list = _get_script_docs(script);
					if (doc_list.is_empty()) {
						context_menu->add_item(TTRC("Open Generated Documentation"));
						context_menu->set_item_disabled(-1, true);
						context_menu->set_item_tooltip(-1, TTRC("No generated documentation."));
					} else if (doc_list.size() == 1) {
						context_menu->add_item(TTRC("Open Generated Documentation"), DocumentEditorContainer::FILE_MENU_OPEN_GENERATED_DOCUMENTATION);
						context_menu->set_item_metadata(-1, doc_list[0]);
					} else {
						context_menu->add_submenu_node_item(TTRC("Open Generated Documentation"), context_docs_submenu, DocumentEditorContainer::FILE_MENU_OPEN_GENERATED_DOCUMENTATION);
						_add_docs_to_menu(context_docs_submenu, doc_list);
					}
				}
			} else {
				context_menu->add_shortcut(ED_SHORTCUT("script_editor/open_in_inspector", TTRC("Open File in Inspector")), DocumentEditorContainer::FILE_MENU_INSPECT);
				context_menu->add_shortcut(ED_SHORTCUT("script_editor/inspect_native_code", TTRC("Inspect Native Shader Code...")), DocumentEditorContainer::FILE_MENU_INSPECT_NATIVE_SHADER_CODE);
			}
			context_menu->add_separator();
		}

		context_menu->add_shortcut(ED_GET_SHORTCUT("script_editor/move_document_up"), DocumentEditorContainer::FILE_MENU_MOVE_UP);
		context_menu->add_shortcut(ED_GET_SHORTCUT("script_editor/move_document_down"), DocumentEditorContainer::FILE_MENU_MOVE_DOWN);
		context_menu->add_shortcut(ED_GET_SHORTCUT("script_editor/sort_documents"), DocumentEditorContainer::FILE_MENU_SORT);
	}

	{
		context_menu->set_item_disabled(context_menu->get_item_index(DocumentEditorContainer::FILE_MENU_SAVE), !seb);
		context_menu->set_item_disabled(context_menu->get_item_index(DocumentEditorContainer::FILE_MENU_CLOSE), document_editor_container->tab_container->get_tab_count() < 1);
		context_menu->set_item_disabled(context_menu->get_item_index(DocumentEditorContainer::FILE_MENU_CLOSE_OTHER_TABS), document_editor_container->tab_container->get_tab_count() <= 1);
		context_menu->set_item_disabled(context_menu->get_item_index(DocumentEditorContainer::FILE_MENU_CLOSE_TABS_BELOW), document_editor_container->tab_container->get_current_tab() >= document_editor_container->tab_container->get_tab_count() - 1);
		context_menu->set_item_disabled(context_menu->get_item_index(DocumentEditorContainer::FILE_MENU_CLOSE_ALL), document_editor_container->tab_container->get_tab_count() < 1);
		if (document_editor_container->is_main_editor) {
			context_menu->set_item_disabled(context_menu->get_item_index(DocumentEditorContainer::FILE_MENU_CLOSE_DOCS), !document_editor_container->_has_docs_tab());
			context_menu->set_item_disabled(context_menu->get_item_index(DocumentEditorContainer::FILE_MENU_SOFT_RELOAD_TOOL), script.is_null() || !script->is_tool());
			context_menu->set_item_disabled(context_menu->get_item_index(DocumentEditorContainer::FILE_MENU_RUN), script.is_null());
		}
		context_menu->set_item_disabled(context_menu->get_item_index(DocumentEditorContainer::FILE_MENU_COPY_PATH), res.is_null() || res->get_path().is_empty());
		context_menu->set_item_disabled(context_menu->get_item_index(DocumentEditorContainer::FILE_MENU_COPY_UID), res.is_null() || ResourceLoader::get_resource_uid(res->get_path()) == ResourceUID::INVALID_ID);
		context_menu->set_item_disabled(context_menu->get_item_index(DocumentEditorContainer::FILE_MENU_SHOW_IN_FILE_SYSTEM), res.is_null() || res->get_path().is_empty());
		if (!document_editor_container->is_main_editor) {
			context_menu->set_item_disabled(context_menu->get_item_index(DocumentEditorContainer::FILE_MENU_INSPECT), !seb);
			context_menu->set_item_disabled(context_menu->get_item_index(DocumentEditorContainer::FILE_MENU_INSPECT_NATIVE_SHADER_CODE), !seb);
		}
		context_menu->set_item_disabled(context_menu->get_item_index(DocumentEditorContainer::FILE_MENU_MOVE_UP), document_editor_container->tab_container->get_current_tab() <= 0);
		context_menu->set_item_disabled(context_menu->get_item_index(DocumentEditorContainer::FILE_MENU_MOVE_DOWN), document_editor_container->tab_container->get_current_tab() >= document_editor_container->tab_container->get_tab_count() - 1);
		context_menu->set_item_disabled(context_menu->get_item_index(DocumentEditorContainer::FILE_MENU_SORT), document_editor_container->tab_container->get_tab_count() <= 1);
	}

	// Context menu plugin.
	if (EditorContextMenuPluginManager::get_singleton()->has_plugins_for_slot(EditorContextMenuPlugin::CONTEXT_SLOT_SCRIPT_EDITOR)) {
		EditorContextMenuPlugin::OptionsData context_data = DocumentEditorContainer::get_context_data(document_editor_container->tab_container->get_tab_control(selected));
		EditorContextMenuPluginManager::get_singleton()->add_options_from_plugins(context_menu, EditorContextMenuPlugin::CONTEXT_SLOT_SCRIPT_EDITOR, context_data);

#ifndef DISABLE_DEPRECATED
		Vector<String> selected_paths;
		Ref<Resource> current_resource = context_data["selected_resource"];
		if (current_resource.is_valid()) {
			selected_paths.push_back(current_resource->get_path());
		}
		EditorContextMenuPluginManager::get_singleton()->add_options_from_plugins(context_menu, EditorContextMenuPlugin::CONTEXT_SLOT_SCRIPT_EDITOR, selected_paths, current_resource, 500);
#endif
	}

	context_menu->set_position(get_screen_position() + get_local_mouse_position());
	context_menu->reset_size();
	context_menu->popup();
}

PackedStringArray DocumentList::_get_script_docs(const Ref<Script> &p_script) const {
	PackedStringArray ret;
	if (p_script.is_null()) {
		return ret;
	}

	const Vector<DocData::ClassDoc> docs = p_script->get_documentation();
	if (docs.is_empty()) {
		return ret;
	}

	const DocTools *doc_data = EditorHelp::get_doc_data();
	for (const DocData::ClassDoc &doc : docs) {
		if (!doc.name.is_empty() && doc_data->class_list.has(doc.name)) {
			ret.append(doc.name);
		}
	}

	if (ret.size() > 1) {
		// Inner classes are listed before the main class, so shift it to the beginning.
		const String main_script = ret[ret.size() - 1];
		ret.resize(ret.size() - 1);
		ret.insert(0, main_script);
	}
	return ret;
}

void DocumentList::_add_docs_to_menu(PopupMenu *p_menu, const PackedStringArray &p_doc_list) const {
	p_menu->clear();
	for (const String &doc_name : p_doc_list) {
		p_menu->add_item(doc_name);
		p_menu->set_item_auto_translate_mode(-1, AutoTranslateMode::AUTO_TRANSLATE_MODE_DISABLED);
	}
}

static void _find_scripts(Node *p_base, Node *p_current, HashSet<Ref<Script>> &r_used_scripts) {
	if (p_current != p_base && p_current->get_owner() != p_base) {
		return;
	}

	if (p_current->get_script_instance()) {
		Ref<Script> scr = p_current->get_script();
		if (scr.is_valid()) {
			r_used_scripts.insert(scr);
		}
	}

	for (Node *child : p_current->iterate_children()) {
		_find_scripts(p_base, child, r_used_scripts);
	}
}

void DocumentList::update_list() {
	TabContainer *tab_container = document_editor_container->tab_container;
	const int num_open_editors = tab_container->get_tab_count();
	const Ref<Texture2D> &help_icon = get_editor_theme_icon(SNAME("Help"));

	HashSet<Ref<Script>> scripts_in_scene;
	if (document_editor_container->highlight_scene_scripts && num_open_editors > 0) {
		Node *edited = EditorNode::get_singleton()->get_edited_scene();
		if (edited) {
			_find_scripts(edited, edited, scripts_in_scene);
		}
	}

	items.clear();
	items.reserve(num_open_editors);

	for (int i = 0; i < num_open_editors; i++) {
		ItemData item;
		item.index = i;
		item.display_name = tab_container->get_tab_title(i);

		Control *editor = tab_container->get_tab_control(i);
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(editor);
		EditorHelp *eh = Object::cast_to<EditorHelp>(editor);
		if (seb) {
			const String &path = seb->get_edited_resource()->get_path();

			item.tooltip = path.is_empty() ? TTR("Unsaved file.") : path;
			item.icon = seb->get_theme_icon();

			TextEditorBase *teb = Object::cast_to<TextEditorBase>(seb);
			if (teb) {
				item.has_error = !teb->get_validation_success();
			}

			const Ref<Script> &scr = seb->get_edited_resource();
			if (scr.is_valid()) {
				item.used_in_scene = scripts_in_scene.has(scr);
				item.tool = scr->is_tool();
			}
		}
		if (eh) {
			const String name = eh->get_class().is_empty() ? TTR("Unknown Help Class") : eh->get_class().unquote();
			const String tooltip = vformat(TTR("%s Class Reference"), name);

			item.tooltip = tooltip;
			item.icon = help_icon;
		}

		items.push_back(item);
	}

	const String &filter_text = filter->get_text();
	if (!filter_text.is_empty()) {
		PackedStringArray search_names;
		for (ItemData &item : items) {
			item.hidden = true;
			search_names.append(item.display_name);
		}

		FuzzySearch fuzzy;
		fuzzy.set_case_sensitive(false);
		Vector<Ref<FuzzySearchMatch>> results = fuzzy.search_all(filter_text, search_names);

		for (const Ref<FuzzySearchMatch> &res : results) {
			items[res->get_original_index()].hidden = false;
		}
	}

	_update_item_list();
}

void DocumentList::_update_item_list() {
	item_list->clear();
	if (items.is_empty()) {
		return;
	}

	TabContainer *tab_container = document_editor_container->tab_container;
	const int current_index = tab_container->get_current_tab();

	Color tool_color = get_theme_color(SNAME("accent_color"), EditorStringName(Editor));
	tool_color.set_s(tool_color.get_s() * 1.5);
	Color used_item_bg_color = Color(0.5, 0.5, 0.5, 0.125);
	const Ref<Texture2D> &error_icon = get_editor_theme_icon(SNAME("Error"));

	for (const ItemData &item : items) {
		if (item.hidden) {
			continue;
		}
		item_list->add_item(item.display_name, item.icon);
		if (item.tool) {
			item_list->set_item_icon_modulate(-1, tool_color);
		}

		item_list->set_item_tooltip(-1, item.tooltip);
		item_list->set_item_metadata(-1, item.index); // Save the script's index in the tab container and not the filtered one.
		if (item.used_in_scene) {
			item_list->set_item_custom_bg_color(-1, used_item_bg_color);
		}
		if (item.has_error) {
			item_list->set_item_tag_icon(-1, error_icon);
		}
		if (item.index == current_index) {
			item_list->select(item_list->get_item_count() - 1);
		}
	}
	item_list->ensure_current_is_visible();

	// Update colors.
	if (!script_temperature_enabled) {
		return;
	}

	Color hot_color = get_theme_color(SNAME("accent_color"), EditorStringName(Editor));
	hot_color.set_s(hot_color.get_s() * 0.9);
	Color cold_color = get_theme_color(SceneStringName(font_color), EditorStringName(Editor));

	int edit_pass = document_editor_container->edit_pass;

	for (int i = 0; i < item_list->get_item_count(); i++) {
		int index = item_list->get_item_metadata(i);
		Node *open_editor = tab_container->get_tab_control(index);
		if (!open_editor) {
			continue;
		}

		int pass = open_editor->get_meta("__editor_pass", -1);
		if (pass < 0) {
			continue;
		}

		int h = edit_pass - pass;
		if (h > temperature_history_size) {
			continue;
		}
		int non_zero_hist_size = (temperature_history_size == 0) ? 1 : temperature_history_size;
		float v = Math::ease(h / float(non_zero_hist_size), 0.4);

		item_list->set_item_custom_fg_color(i, hot_color.lerp(cold_color, v));
	}
}

void DocumentList::ensure_current_is_visible() {
	item_list->ensure_current_is_visible();
}

void DocumentList::goto_next_document(bool p_previous) {
	if (item_list->get_item_count() == 0) {
		return;
	}
	int next_tab = item_list->get_current() + (p_previous ? -1 : 1);
	next_tab = Math::wrapi(next_tab, 0, item_list->get_item_count());
	document_editor_container->_go_to_tab(item_list->get_item_metadata(next_tab), true);
}

void DocumentList::update_editor_settings() {
	script_temperature_enabled = EDITOR_GET("text_editor/script_list/script_temperature_enabled");
	temperature_history_size = EDITOR_GET("text_editor/script_list/script_temperature_history_size");

	update_list();
}

String DocumentList::get_current_script_documentation() const {
	return context_menu->get_item_metadata(context_menu->get_item_index(DocumentEditorContainer::FILE_MENU_OPEN_GENERATED_DOCUMENTATION));
}

DocumentList::DocumentList(DocumentEditorContainer *p_document_editor_container) {
	document_editor_container = p_document_editor_container;
	set_v_size_flags(SIZE_EXPAND_FILL);

	filter = memnew(LineEdit);
	filter->set_clear_button_enabled(true);
	filter->set_placeholder(TTRC("Filter Documents"));
	filter->set_accessibility_name(TTRC("Filter Documents"));
	filter->connect(SceneStringName(text_changed), callable_mp(this, &DocumentList::update_list).unbind(1));
	add_child(filter);

	item_list = memnew(ItemList);
	item_list->set_auto_translate_mode(AUTO_TRANSLATE_MODE_DISABLED);
	item_list->set_custom_minimum_size(Size2(60, 40) * EDSCALE);
	item_list->set_v_size_flags(SIZE_EXPAND_FILL);
	item_list->set_theme_type_variation("ItemListSecondary");
	item_list->set_allow_rmb_select(true);
	item_list->connect("item_clicked", callable_mp(this, &DocumentList::_document_clicked));
	item_list->connect(SceneStringName(item_selected), callable_mp(this, &DocumentList::_document_selected));
	add_child(item_list);
	SET_DRAG_FORWARDING_GCD(item_list, DocumentList);

	context_menu = memnew(PopupMenu);
	add_child(context_menu);
	context_menu->connect(SceneStringName(id_pressed), callable_mp(document_editor_container, &DocumentEditorContainer::_menu_option));

	context_docs_submenu = memnew(PopupMenu);
	context_menu->add_child(context_docs_submenu);
	context_docs_submenu->connect("index_pressed", callable_mp(document_editor_container, &DocumentEditorContainer::_open_generated_doc).bind(context_docs_submenu));
}

/////////////////////////////////

void DocumentOutline::_notification(int p_what) {
	switch (p_what) {
		case NOTIFICATION_THEME_CHANGED: {
			sort_button->set_button_icon(get_editor_theme_icon(SNAME("Sort")));

			update_visibility();
		} break;
	}
}

void DocumentOutline::_tree_selected() {
	if (updating_outline) {
		return;
	}
	Control *active_editor = document_editor_container->get_active_editor();
	int line = tree->get_selected()->get_metadata(0);
	if (TextEditorBase *teb = Object::cast_to<TextEditorBase>(active_editor)) {
		teb->goto_line_centered(line);
	} else if (EditorHelp *eh = Object::cast_to<EditorHelp>(active_editor)) {
		eh->scroll_to_section(line);
	}
}

void DocumentOutline::_tree_deselected(const Vector2 &p_pos, MouseButton p_mouse_button_index) {
	tree->deselect_all();
}

int DocumentOutline::_find_region_for_line(const Vector<CodeRegion> &p_regions, int p_line) const {
	int idx = -1;
	for (int j = 0; j < p_regions.size(); j++) {
		if (p_regions[j].contains_line(p_line)) {
			if (idx == -1 || p_regions[j].is_nested_in(p_regions[idx])) {
				idx = j;
			}
		}
	}
	return idx;
}

void DocumentOutline::_create_region_item(Vector<CodeRegion> &p_regions, int p_idx, const PackedStringArray &p_functions, HashMap<String, TreeItem *> &p_parents, const Color &p_disabled_color, const String &p_selected, const CodeEdit *p_te) {
	CodeRegion &r = p_regions.write[p_idx];
	TreeItem *parent = tree->get_root();
	int pidx = -1;
	for (int j = 0; j < p_regions.size(); j++) {
		if (j != p_idx && p_regions[j].is_valid_parent_for(r)) {
			if (pidx == -1 || p_regions[j].is_nested_in(p_regions[pidx])) {
				pidx = j;
			}
		}
	}
	if (pidx != -1) {
		parent = p_regions[pidx].item;
		r.subclass_chain = p_regions[pidx].subclass_chain;
	}

	for (int i = 0; i < p_functions.size(); i++) {
		int line = p_functions[i].get_slicec(':', 1).to_int() - 1;
		if (line <= r.start_line || line >= r.end_line) {
			continue;
		}
		Vector<String> subclasses = p_functions[i].get_slicec(':', 0).split(".");
		if (subclasses.size() > 1) {
			subclasses.remove_at(subclasses.size() - 1);

			bool wraps_class = false;
			for (int l = r.start_line + 1; l < line; l++) {
				String stripped = p_te->get_line(l).strip_edges();
				if (stripped.begins_with("class ")) {
					String class_name = stripped.substr(6).get_slice(":", 0).strip_edges().get_slice(" ", 0);
					if (class_name == subclasses[0]) {
						wraps_class = true;
						break;
					}
				}
			}
			if (wraps_class) {
				break;
			}

			r.subclass_chain = subclasses;
			for (const String &subclass : subclasses) {
				String key = itos(pidx) + ":" + subclass;
				if (p_parents.has(key)) {
					parent = p_parents[key];
				} else {
					parent = tree->create_item(parent);
					parent->set_text(0, subclass);
					parent->set_selectable(0, false);
					parent->set_custom_color(0, p_disabled_color);
					p_parents[key] = parent;
				}
			}
		}
		break;
	}

	TreeItem *ti = tree->create_item(parent);
	ti->set_text(0, r.name);
	ti->set_metadata(0, r.start_line);
	ti->set_meta("function", r.name);
	if (p_selected == r.name) {
		ti->select(0);
	}
	r.item = ti;
}

void DocumentOutline::_add_function_item(const PackedStringArray &p_functions, int p_func_idx, Vector<CodeRegion> &p_regions, HashMap<String, TreeItem *> &p_parents, const Color &p_disabled_color, const String &p_selected) {
	const String &function_name = p_functions[p_func_idx];
	String name = function_name.get_slicec(':', 0);
	int line = function_name.get_slicec(':', 1).to_int() - 1;

	TreeItem *parent = tree->get_root();
	int region_idx = _find_region_for_line(p_regions, line);
	if (region_idx != -1) {
		parent = p_regions[region_idx].item;
	}

	Vector<String> subclasses = name.split(".");
	if (!subclasses.is_empty()) {
		int last = subclasses.size() - 1;
		name = subclasses[last];
		subclasses.remove_at(last);

		if (region_idx != -1) {
			const Vector<String> &chain = p_regions[region_idx].subclass_chain;
			bool matches = subclasses.size() >= chain.size();
			for (int k = 0; matches && k < chain.size(); k++) {
				matches = subclasses[k] == chain[k];
			}
			if (matches) {
				for (int k = 0; k < chain.size(); k++) {
					subclasses.remove_at(0);
				}
			}
		}

		for (const String &subclass : subclasses) {
			String key = itos(region_idx) + ":" + subclass;
			if (p_parents.has(key)) {
				parent = p_parents[key];
			} else {
				parent = tree->create_item(parent);
				parent->set_text(0, subclass);
				parent->set_selectable(0, false);
				parent->set_custom_color(0, p_disabled_color);
				p_parents[key] = parent;
			}
		}
	}

	TreeItem *ti = tree->create_item(parent);
	ti->set_text(0, name);
	ti->set_metadata(0, line);
	ti->set_meta("function", function_name);
	if (p_selected == function_name) {
		ti->select(0);
	}
}

void DocumentOutline::_toggle_sort(bool p_alphabetic_sort) {
	EditorSettings::get_singleton()->set("text_editor/script_list/sort_members_outline_alphabetically", p_alphabetic_sort);
	update_outline();
}

void DocumentOutline::_sort_children_alphabetically(TreeItem *p_parent) {
	Vector<TreeItem *> children;
	for (TreeItem *c = p_parent->get_first_child(); c; c = c->get_next()) {
		children.push_back(c);
	}

	struct TreeItemComparator {
		bool operator()(TreeItem *a, TreeItem *b) const {
			return a->get_text(0).naturalnocasecmp_to(b->get_text(0)) < 0;
		}
	};
	children.sort_custom<TreeItemComparator>();

	TreeItem *prev = nullptr;
	for (TreeItem *c : children) {
		if (prev == nullptr) {
			c->move_before(p_parent->get_first_child());
		} else {
			c->move_after(prev);
		}
		prev = c;
	}

	for (TreeItem *c : children) {
		_sort_children_alphabetically(c);
	}
}

void DocumentOutline::update_editor_settings() {
	members_overview_enabled = EDITOR_GET("text_editor/script_list/show_members_overview");
	help_overview_enabled = EDITOR_GET("text_editor/help/show_help_index");
	update_visibility();
}

void DocumentOutline::update_outline() {
	bool sort_alphabetically = EDITOR_GET("text_editor/script_list/sort_members_outline_alphabetically");
	String selected;
	if (tree->is_anything_selected()) {
		selected = tree->get_selected()->get_meta("function");
	}

	Control *active_editor = document_editor_container->get_active_editor();
	if (current_editor != active_editor) {
		selected = ""; // Script/doc changed, forget the last selection.
	}
	current_editor = active_editor;

	updating_outline = true;

	tree->clear();
	tree->create_item();

	if (CodeEditorBase *ceb = Object::cast_to<CodeEditorBase>(active_editor)) {
		PackedStringArray functions = ceb->get_functions();
		CodeEdit *te = ceb->get_code_editor()->get_text_editor();
		Vector<CodeRegion> regions;
		Vector<int> region_stack;
		for (int i = 0; i < te->get_line_count(); i++) {
			if (te->is_line_code_region_start(i)) {
				String line = te->get_line(i).strip_edges();
				String tag = te->get_code_region_start_tag();
				int tag_pos = line.find(tag);
				String name = "Region";
				if (tag_pos != -1) {
					name = line.substr(tag_pos + tag.length()).strip_edges();
				}
				if (name.is_empty()) {
					name = "Region";
				}
				CodeRegion r;
				r.start_line = i;
				r.name = name;
				regions.push_back(r);
				region_stack.push_back(regions.size() - 1);
			} else if (te->is_line_code_region_end(i) && !region_stack.is_empty()) {
				regions.write[region_stack[region_stack.size() - 1]].end_line = i;
				region_stack.remove_at(region_stack.size() - 1);
			}
		}

		const String &filter_text = filter->get_text();
		HashMap<String, TreeItem *> parents;
		Color disabled_color = get_theme_color(SNAME("font_disabled_color"), EditorStringName(Editor));

		struct OutlineEntryLineComparator {
			bool operator()(const OutlineEntry &a, const OutlineEntry &b) const {
				return a.line < b.line;
			}
		};

		if (filter_text.is_empty()) {
			// Build a merged list of regions and functions, sorted by line.
			Vector<OutlineEntry> entries;
			for (int i = 0; i < regions.size(); i++) {
				if (regions[i].end_line != -1) {
					OutlineEntry e;
					e.line = regions[i].start_line;
					e.end_line = regions[i].end_line;
					e.region_idx = i;
					entries.push_back(e);
				}
			}
			for (int i = 0; i < functions.size(); i++) {
				OutlineEntry e;
				e.line = functions[i].get_slicec(':', 1).to_int() - 1;
				e.end_line = e.line;
				e.function_idx = i;
				entries.push_back(e);
			}
			entries.sort_custom<OutlineEntryLineComparator>();

			for (const OutlineEntry &e : entries) {
				if (e.region_idx != -1) {
					_create_region_item(regions, e.region_idx, functions, parents, disabled_color, selected, te);
				} else {
					_add_function_item(functions, e.function_idx, regions, parents, disabled_color, selected);
				}
			}
		} else {
			FuzzySearch fuzzy;
			fuzzy.set_case_sensitive(false);
			Vector<Ref<FuzzySearchMatch>> results = fuzzy.search_all(filter_text, functions);

			Vector<OutlineEntry> entries;
			for (int i = 0; i < regions.size(); i++) {
				if (regions[i].end_line != -1) {
					OutlineEntry e;
					e.line = regions[i].start_line;
					e.end_line = regions[i].end_line;
					e.region_idx = i;
					entries.push_back(e);
				}
			}
			for (int i = 0; i < results.size(); i++) {
				OutlineEntry e;
				int func_idx = results[i]->get_original_index();
				e.line = functions[func_idx].get_slicec(':', 1).to_int() - 1;
				e.end_line = e.line;
				e.function_idx = func_idx;
				entries.push_back(e);
			}
			entries.sort_custom<OutlineEntryLineComparator>();

			for (const OutlineEntry &e : entries) {
				if (e.region_idx != -1) {
					_create_region_item(regions, e.region_idx, functions, parents, disabled_color, selected, te);
				} else {
					_add_function_item(functions, e.function_idx, regions, parents, disabled_color, selected);
				}
			}
		}
	}

	if (sort_alphabetically) {
		_sort_children_alphabetically(tree->get_root());
	}

	updating_outline = false;
}

void DocumentOutline::update_visibility() {
	Control *active_editor = document_editor_container->get_active_editor();
	ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(active_editor);
	EditorHelp *eh = Object::cast_to<EditorHelp>(active_editor);

	bool members_overview_visible = members_overview_enabled && seb && seb->show_members_overview();
	bool help_overview_visible = help_overview_enabled && eh;

	buttons_hbox->set_visible(members_overview_visible);
	set_visible(members_overview_visible || help_overview_visible);

	bool use_monospace_font = members_overview_visible && EDITOR_GET("interface/theme/use_monospace_font_for_editor_symbols");
	if (use_monospace_font) {
		Ref<Font> monospace_font = get_theme_font(SNAME("source"), EditorStringName(EditorFonts));
		if (tree->get_theme_font(SceneStringName(font)) != monospace_font) {
			tree->add_theme_font_override(SceneStringName(font), monospace_font);
		}
	} else if (tree->has_theme_font_override(SceneStringName(font))) {
		tree->remove_theme_font_override(SceneStringName(font));
	}
}

DocumentOutline::DocumentOutline(DocumentEditorContainer *p_document_editor_container) {
	document_editor_container = p_document_editor_container;
	buttons_hbox = memnew(HBoxContainer);

	filter = memnew(FilterLineEdit);
	filter->set_placeholder(TTRC("Filter Methods"));
	filter->set_accessibility_name(TTRC("Filter Methods"));
	filter->set_clear_button_enabled(true);
	filter->set_h_size_flags(SIZE_EXPAND_FILL);
	filter->connect(SceneStringName(text_changed), callable_mp(this, &DocumentOutline::update_outline).unbind(1));
	buttons_hbox->add_child(filter);

	sort_button = memnew(Button);
	sort_button->set_theme_type_variation(SceneStringName(FlatButton));
	sort_button->set_tooltip_text(TTRC("Toggle alphabetical sorting of the method list."));
	sort_button->set_toggle_mode(true);
	sort_button->set_pressed(EDITOR_GET("text_editor/script_list/sort_members_outline_alphabetically"));
	sort_button->connect(SceneStringName(toggled), callable_mp(this, &DocumentOutline::_toggle_sort));
	buttons_hbox->add_child(sort_button);

	add_child(buttons_hbox);

	tree = memnew(Tree);
	filter->set_forward_control(tree);
	tree->set_auto_translate_mode(AUTO_TRANSLATE_MODE_DISABLED);
	tree->set_theme_type_variation("TreeSecondary");
	tree->add_theme_constant_override("h_separation", 0);
	tree->set_allow_reselect(true);
	tree->set_allow_rmb_select(true);
	tree->set_hide_root(true);
	tree->set_hide_folding(false);
	tree->set_custom_minimum_size(Size2(0, 40 * EDSCALE));
	tree->set_v_size_flags(SIZE_EXPAND_FILL);
	tree->connect(SceneStringName(item_selected), callable_mp(this, &DocumentOutline::_tree_selected));
	tree->connect("empty_clicked", callable_mp(this, &DocumentOutline::_tree_deselected));
	add_child(tree);
}

/*** SCRIPT EDITOR ******/

String DocumentEditorContainer::_get_debug_tooltip(const String &p_text, Node *p_se) {
	if (EDITOR_GET("text_editor/behavior/documentation/enable_tooltips")) {
		return String();
	}

	// NOTE: See also `ScriptTextEditor::_show_symbol_tooltip()` for documentation tooltips enabled.
	String debug_value = EditorDebuggerNode::get_singleton()->get_var_value(p_text);
	if (!debug_value.is_empty()) {
		constexpr int DISPLAY_LIMIT = 1024;
		if (debug_value.size() > DISPLAY_LIMIT) {
			debug_value = debug_value.left(DISPLAY_LIMIT) + "... " + TTR("(truncated)");
		}
		debug_value = TTR("Current value: ") + debug_value;
	}

	return debug_value;
}

void DocumentEditorContainer::_resource_created(Ref<Resource> p_res) {
	EditorNode::get_singleton()->push_item(p_res.ptr());
}

void DocumentEditorContainer::_goto_script_line(Ref<RefCounted> p_script, int p_line) {
	Ref<Script> scr = Object::cast_to<Script>(*p_script);
	if (scr.is_valid() && (scr->has_source_code() || scr->get_path().is_resource_file())) {
		if (edit(p_script, p_line, 0)) {
			EditorNode::get_singleton()->push_item(p_script.ptr());
		}
	}
}

void DocumentEditorContainer::_change_execution(Ref<RefCounted> p_script, int p_line, bool p_set) {
	Ref<Script> scr = Object::cast_to<Script>(*p_script);
	if (scr.is_valid() && (scr->has_source_code() || scr->get_path().is_resource_file())) {
		for (int i = 0; i < tab_container->get_tab_count(); i++) {
			if (TextEditorBase *teb = Object::cast_to<TextEditorBase>(tab_container->get_tab_control(i))) {
				if ((scr.is_valid() && teb->get_edited_resource() == p_script) || teb->get_edited_resource()->get_path() == scr->get_path()) {
					if (p_set) {
						teb->set_executing_line(p_line);
					} else {
						teb->clear_executing_line();
					}
				}
			}
		}
	}
}

void DocumentEditorContainer::_set_breakpoint(Ref<RefCounted> p_script, int p_line, bool p_enabled) {
	Ref<Script> scr = Object::cast_to<Script>(*p_script);
	if (scr.is_valid() && (scr->has_source_code() || scr->get_path().is_resource_file())) {
		// Update if open.
		for (int i = 0; i < tab_container->get_tab_count(); i++) {
			CodeEditorBase *ceb = Object::cast_to<CodeEditorBase>(tab_container->get_tab_control(i));
			if (ceb && ceb->get_edited_resource()->get_path() == scr->get_path()) {
				ceb->set_breakpoint(p_line, p_enabled);
				return;
			}
		}

		// Handle closed.
		Dictionary state = script_editor_cache->get_value(scr->get_path(), "state");
		Array breakpoints;
		if (state.has("breakpoints")) {
			breakpoints = state["breakpoints"];
		}

		if (breakpoints.has(p_line)) {
			if (!p_enabled) {
				breakpoints.erase(p_line);
			}
		} else if (p_enabled) {
			breakpoints.push_back(p_line);
		}
		state["breakpoints"] = breakpoints;
		script_editor_cache->set_value(scr->get_path(), "state", state);
		EditorDebuggerNode::get_singleton()->set_breakpoint(scr->get_path(), p_line + 1, p_enabled);
	}
}

void DocumentEditorContainer::_clear_breakpoints() {
	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		if (CodeEditorBase *ceb = Object::cast_to<CodeEditorBase>(tab_container->get_tab_control(i))) {
			ceb->clear_breakpoints();
		}
	}

	// Clear from closed scripts.
	Vector<String> cached_editors = script_editor_cache->get_sections();
	for (const String &E : cached_editors) {
		Array breakpoints = _get_cached_breakpoints_for_script(E);
		for (int breakpoint : breakpoints) {
			EditorDebuggerNode::get_singleton()->set_breakpoint(E, (int)breakpoint + 1, false);
		}

		if (breakpoints.size() > 0) {
			Dictionary state = script_editor_cache->get_value(E, "state");
			state["breakpoints"] = Array();
			script_editor_cache->set_value(E, "state", state);
		}
	}
}

Array DocumentEditorContainer::_get_cached_breakpoints_for_script(const String &p_path) const {
	if (!ResourceLoader::exists(p_path, "Script") || p_path.begins_with("local://") || !script_editor_cache->has_section_key(p_path, "state")) {
		return Array();
	}

	Dictionary state = script_editor_cache->get_value(p_path, "state");
	if (!state.has("breakpoints")) {
		return Array();
	}
	return state["breakpoints"];
}

ScriptEditorBase *DocumentEditorContainer::_get_current_editor() const {
	return Object::cast_to<ScriptEditorBase>(tab_container->get_current_tab_control());
}

void DocumentEditorContainer::_update_history_arrows() {
	script_back->set_disabled(history_pos <= 0);
	script_forward->set_disabled(history_pos >= history.size() - 1);
}

void DocumentEditorContainer::_save_new_history(const Dictionary &p_state, Control *p_control) {
	if (restoring_layout) {
		return;
	}

	if (history_pos >= 0 && history_pos < history.size()) {
		if (history[history_pos].control == p_control) {
			if (history[history_pos].state == p_state) {
				return;
			}
			if (p_state["row"] == history[history_pos].state["row"]) {
				_save_previous_state(p_state, p_control);
				return;
			}
		}
	}

	ScriptHistory sh;
	sh.control = p_control;
	sh.state = p_state;

	history.resize(history_pos + 1);
	history.push_back(sh);
	_compress_history_patterns(true);

	for (int i = history.size() - 1; i >= 0; i--) {
		if (history[i].control == tab_container->get_current_tab_control()) {
			history_pos = i;
			break;
		}
	}

	_update_history_arrows();
}

void DocumentEditorContainer::_save_previous_state(const Dictionary &p_state, Control *p_control) {
	if (history_pos < 0 || history_pos >= history.size()) {
		return;
	}
	ScriptHistory sh = history[history_pos];
	if (sh.control != p_control) {
		return;
	}
	history.write[history_pos].state = p_state;
}

// Compress the history and remove duplicate patterns.
// Example 1: If the history is ...ABAB..., it will be compressed to ...AB....
// Example 2: If the history is ...ABCABC..., it will be compressed to ...ABC....
void DocumentEditorContainer::_compress_history_patterns(bool p_once) {
	bool stop = false;
	bool changed = true;
	int iterations = 0;

	while (!stop && changed && history.size() > 1 && iterations++ < 100) {
		changed = false;
		for (int end_idx = history.size() - 1; end_idx >= 1; end_idx--) {
			bool found_duplicate = false;
			int max_possible_len = (end_idx + 1) / 2;

			for (int len = 1; len <= max_possible_len; len++) {
				// Compare [first_start, first_start + len) and [second_start, second_start + len)
				int second_start = end_idx - len + 1;
				int first_start = second_start - len;

				if (first_start < 0) {
					continue;
				}

				bool is_match = true;

				for (int k = 0; k < len; k++) {
					const ScriptHistory &h1 = history[first_start + k];
					const ScriptHistory &h2 = history[second_start + k];

					if (h1.control != h2.control || h1.state["row"] != h2.state["row"]) {
						is_match = false;
						break;
					}
				}

				if (is_match) {
					for (int r = 0; r < len; r++) {
						history.remove_at(first_start);
					}

					if (history_pos >= second_start) {
						history_pos -= len;
					} else if (first_start <= history_pos && history_pos < second_start) {
						history_pos = first_start;
					}

					found_duplicate = true;
					changed = true;
					stop = p_once;
					break;
				}
			}

			if (found_duplicate) {
				break;
			}
		}
	}

	if (history.is_empty()) {
		history_pos = -1;
	} else {
		if (history_pos >= history.size()) {
			history_pos = history.size() - 1;
		}
		if (history_pos < -1) {
			history_pos = -1;
		}
	}
}

void DocumentEditorContainer::_go_to_tab(int p_idx, bool p_save_history) {
	if (restoring_layout) {
		return;
	}
	if (ScriptEditorBase *current = _get_current_editor()) {
		if (current->is_unsaved()) {
			current->apply_code();
		}
	}

	Control *c = tab_container->get_tab_control(p_idx);
	if (!c) {
		return;
	}

	tab_container->set_current_tab(p_idx);

	c = tab_container->get_current_tab_control();

	if (ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(c)) {
		if (is_visible_in_tree() && !grab_focus_block) {
			seb->ensure_focus();
		}

		TextEditorBase *teb = Object::cast_to<TextEditorBase>(c);
		if (p_save_history && teb) {
			ScriptEditorNavigationMarker::get_singleton()->locate_begin();
			teb->trigger_history_save_on_navigate();
			ScriptEditorNavigationMarker::get_singleton()->locate_end();
		}

		Ref<Script> scr = seb->get_edited_resource();
		if (scr.is_valid()) {
			ScriptEditor::get_singleton()->notify_script_changed(scr);
		}

		seb->validate_script();
	}

	if (EditorHelp *eh = Object::cast_to<EditorHelp>(c)) {
		if (is_visible_in_tree()) {
			eh->set_focused();
		}

		if (p_save_history) {
			ScriptEditorNavigationMarker::get_singleton()->locate_begin();
			eh->trigger_history_save_on_navigate();
			ScriptEditorNavigationMarker::get_singleton()->locate_end();
		}
	}

	c->set_meta("__editor_pass", ++edit_pass);
	_update_history_arrows();
}

void DocumentEditorContainer::_add_recent_script(const String &p_path) {
	if (p_path.is_empty()) {
		return;
	}

	Array rc = EditorSettings::get_singleton()->get_project_metadata("recent_files", config_section, Array());
	if (rc.has(p_path)) {
		rc.erase(p_path);
	}
	rc.push_front(p_path);
	if (rc.size() > 10) {
		rc.resize(10);
	}

	EditorSettings::get_singleton()->set_project_metadata("recent_files", config_section, rc);
	_update_recent_scripts();
}

void DocumentEditorContainer::_update_recent_scripts() {
	Array rc = EditorSettings::get_singleton()->get_project_metadata("recent_files", config_section, Array());
	recent_scripts->clear();

	if (rc.is_empty()) {
		recent_scripts->add_item(TTRC("No Recent Documents"), -1);
		recent_scripts->set_item_disabled(-1, true);
	} else {
		for (const String path : rc) {
			recent_scripts->add_item(path.replace("res://", ""));
		}

		recent_scripts->add_separator();
		recent_scripts->add_shortcut(ED_GET_SHORTCUT("script_editor/clear_recent"));
	}

	recent_scripts->set_item_auto_translate_mode(-1, AUTO_TRANSLATE_MODE_ALWAYS);
	recent_scripts->reset_size();
}

void DocumentEditorContainer::_open_recent_script(int p_idx) {
	// clear button
	if (p_idx == recent_scripts->get_item_count() - 1) {
		EditorSettings::get_singleton()->set_project_metadata("recent_files", config_section, Array());
		callable_mp(this, &DocumentEditorContainer::_update_recent_scripts).call_deferred();
		return;
	}

	Array rc = EditorSettings::get_singleton()->get_project_metadata("recent_files", config_section, Array());
	ERR_FAIL_INDEX(p_idx, rc.size());

	String path = rc[p_idx];
	// if its not on disk its a help file or deleted
	if (FileAccess::exists(path)) {
		if (_get_recognized_extensions().find(path.get_extension())) {
			Ref<Resource> scr = ResourceLoader::load(path);
			if (scr.is_valid()) {
				edit(scr, true);
				return;
			}
		}

		Error err;
		Ref<TextFile> text_file = _load_text_file(path, &err);
		if (text_file.is_valid()) {
			edit(text_file, true);
			return;
		}
		// if it's a path then it's most likely a deleted file not help
	} else if (path.contains("::")) {
		// built-in script
		String res_path = path.get_slice("::", 0);
		EditorNode::get_singleton()->load_scene_or_resource(res_path, false, false);

		Ref<Script> scr = ResourceLoader::load(path);
		if (scr.is_valid()) {
			edit(scr, true);
			return;
		}
	} else if (!path.is_resource_file()) {
		_help_class_open(path);
		return;
	}

	rc.remove_at(p_idx);
	EditorSettings::get_singleton()->set_project_metadata("recent_files", config_section, rc);
	_update_recent_scripts();
	_show_error_dialog(path);
}

void DocumentEditorContainer::_show_error_dialog(const String &p_path) {
	error_dialog->set_text(vformat(TTR("Can't open '%s'. The file could have been moved or deleted."), p_path));
	error_dialog->popup_centered();
}

void DocumentEditorContainer::_close_tab(int p_idx, bool p_save) {
	int selected = p_idx;
	if (selected < 0 || selected >= tab_container->get_tab_count()) {
		return;
	}

	Node *tselected = tab_container->get_tab_control(selected);

	if (ScriptEditorBase *current = Object::cast_to<ScriptEditorBase>(tselected)) {
		Ref<Resource> file = current->get_edited_resource();
		if (p_save && file.is_valid()) {
			// Do not try to save internal scripts, but prompt to save in-memory
			// scripts which are not saved to disk yet (have empty path).
			if (!file->is_built_in()) {
				save_current_script();
			}
		}
		if (file.is_valid()) {
			if (!file->get_path().is_empty()) {
				// Only saved scripts can be restored.
				previous_scripts.push_back(file->get_path());
			}

			Ref<Script> scr = file;
			if (scr.is_valid()) {
				ScriptEditor::get_singleton()->notify_script_close(scr);
			}
		}
	}

	// Roll back to previous tab instead of just previous history state
	_roll_back_to_pre_tab();

	// Remove all history states related to the closed tab.
	for (int i = 0; i < history.size(); i++) {
		if (history[i].control == tselected) {
			history.remove_at(i);
			i--;
			history_pos--;
		}
	}

	_compress_history_patterns(false);

	int idx = tab_container->get_current_tab();
	if (TextEditorBase *current = Object::cast_to<TextEditorBase>(tselected)) {
		_save_editor_state(current);
	}
	memdelete(tselected);

	if (script_close_queue.is_empty()) {
		if (idx >= tab_container->get_tab_count()) {
			idx = tab_container->get_tab_count() - 1;
		}
		if (idx >= 0) {
			if (history_pos >= 0) {
				idx = tab_container->get_tab_idx_from_control(history[history_pos].control);
			}
			_go_to_tab(idx, true);
		} else {
			_update_history_arrows();
		}

		_update_filenames();
		_save_layout();
		_update_find_replace_bar();
	}
}

void DocumentEditorContainer::_close_current_tab(bool p_save) {
	_close_tab(tab_container->get_current_tab(), p_save);
}

void DocumentEditorContainer::_close_discard_current_tab(const String &p_str) {
	ScriptEditorBase *seb = _get_current_editor();
	if (seb) {
		Ref<Script> scr = seb->get_edited_resource();
		if (scr.is_valid()) {
			scr->reload_from_file();
		}
	}
	_close_tab(tab_container->get_current_tab(), false);
	erase_tab_confirm->hide();
}

void DocumentEditorContainer::_close_docs_tab() {
	int child_count = tab_container->get_tab_count();
	for (int i = child_count - 1; i >= 0; i--) {
		if (Object::cast_to<EditorHelp>(tab_container->get_tab_control(i))) {
			_close_tab(i, true);
		}
	}
}

void DocumentEditorContainer::_copy_script_path() {
	if (ScriptEditorBase *seb = _get_current_editor()) {
		Ref<Resource> scr = seb->get_edited_resource();
		DisplayServer::get_singleton()->clipboard_set(scr->get_path());
	}
}

void DocumentEditorContainer::_copy_script_uid() {
	if (ScriptEditorBase *seb = _get_current_editor()) {
		Ref<Resource> scr = seb->get_edited_resource();
		ResourceUID::ID uid = ResourceLoader::get_resource_uid(scr->get_path());
		DisplayServer::get_singleton()->clipboard_set(ResourceUID::get_singleton()->id_to_text(uid));
	}
}

void DocumentEditorContainer::_open_generated_doc(int p_idx, PopupMenu *p_from_menu) {
	_help_class_open(p_from_menu->get_item_text(p_idx));
}

void DocumentEditorContainer::_close_other_tabs() {
	int current_idx = tab_container->get_current_tab();
	for (int i = tab_container->get_tab_count() - 1; i >= 0; i--) {
		if (i != current_idx) {
			script_close_queue.push_back(i);
		}
	}
	_queue_close_tabs();
}

void DocumentEditorContainer::_close_tabs_below() {
	int current_idx = tab_container->get_current_tab();
	for (int i = tab_container->get_tab_count() - 1; i > current_idx; i--) {
		script_close_queue.push_back(i);
	}
	_go_to_tab(current_idx, true);
	_queue_close_tabs();
}

void DocumentEditorContainer::_close_all_tabs() {
	for (int i = tab_container->get_tab_count() - 1; i >= 0; i--) {
		script_close_queue.push_back(i);
	}
	_queue_close_tabs();
}

void DocumentEditorContainer::_queue_close_tabs() {
	while (!script_close_queue.is_empty()) {
		int idx = script_close_queue.front()->get();
		script_close_queue.pop_front();

		tab_container->set_current_tab(idx);
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(idx));
		if (seb) {
			// Maybe there are unsaved changes.
			if (seb->is_unsaved()) {
				_ask_close_current_unsaved_tab(seb);
				erase_tab_confirm->connect(SceneStringName(visibility_changed), callable_mp(this, &DocumentEditorContainer::_queue_close_tabs), CONNECT_ONE_SHOT);
				break;
			}
		}

		_close_current_tab(false);
	}
	_update_find_replace_bar();
}

void DocumentEditorContainer::_ask_close_current_unsaved_tab(ScriptEditorBase *p_seb) {
	erase_tab_confirm->set_text(TTR("Close and save changes?") + "\n\"" + p_seb->get_document_name() + "\"");
	erase_tab_confirm->popup_centered();
}

void DocumentEditorContainer::_resave_scripts(const String &p_str) {
	apply_scripts();

	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i));
		if (!seb) {
			continue;
		}

		Ref<Resource> scr = seb->get_edited_resource();

		if (scr->is_built_in()) {
			continue; // Internal script, who cares.
		}

		Ref<TextFile> text_file = scr;
		if (text_file.is_valid()) {
			seb->apply_code();
			_save_text_file(text_file, text_file->get_path());
			break;
		} else {
			EditorNode::get_singleton()->save_resource(scr);
		}
		seb->tag_saved_version();
	}

	disk_changed->hide();
}

void DocumentEditorContainer::_res_saved_callback(const Ref<Resource> &p_res) {
	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		if (ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i))) {
			if (seb->get_edited_resource() == p_res) {
				seb->tag_saved_version();
			}
		}
	}

	if (p_res.is_valid()) {
		// In case the Resource has built-in scripts.
		_mark_built_in_scripts_as_saved(p_res->get_path());
	}

	_update_filenames();
	Ref<Script> scr = p_res;
	if (scr.is_valid()) {
		trigger_live_script_reload(scr->get_path());
	}
}

void DocumentEditorContainer::_scene_saved_callback(const String &p_path) {
	// If scene was saved, mark all built-in scripts from that scene as saved.
	_mark_built_in_scripts_as_saved(p_path);
}

void DocumentEditorContainer::_mark_built_in_scripts_as_saved(const String &p_parent_path) {
	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i));
		if (!seb || !seb->is_unsaved()) {
			continue;
		}

		Ref<Resource> edited_res = seb->get_edited_resource();
		if (!edited_res->is_built_in()) {
			continue; // External script, who cares.
		}

		if (edited_res->get_path().get_slice("::", 0) != p_parent_path) {
			continue; // Wrong scene.
		}
		seb->tag_saved_version();

		Ref<Script> scr = edited_res;
		if (scr.is_valid()) {
			trigger_live_script_reload(scr->get_path());
			clear_docs_from_script(scr);
			if (scr->is_tool()) {
				scr->get_language()->reload_tool_script(edited_res);
			} else {
				scr->get_language()->reload_scripts({ scr });
			}
			update_docs_from_script(scr);
		}
	}
}

void DocumentEditorContainer::trigger_live_script_reload(const String &p_script_path) {
	if (!script_paths_to_reload.has(p_script_path)) {
		Ref<Script> reloaded_script = ResourceCache::get_ref(p_script_path);
		if (reloaded_script.is_null()) {
			reloaded_script = ResourceLoader::load(p_script_path);
		}
		if (reloaded_script.is_valid()) {
			if (!reloaded_script->get_language()->get_editor_language()->validate(reloaded_script->get_source_code(), p_script_path, nullptr, nullptr, nullptr)) {
				// Script has errors, don't live reload.
				return;
			}
		}

		script_paths_to_reload.append(p_script_path);
	}
	if (!pending_auto_reload && auto_reload_running_scripts) {
		callable_mp(this, &DocumentEditorContainer::_live_auto_reload_running_scripts).call_deferred();
		pending_auto_reload = true;
	}
}

void DocumentEditorContainer::_live_auto_reload_running_scripts() {
	pending_auto_reload = false;
	EditorDebuggerNode::get_singleton()->reload_scripts(script_paths_to_reload);
	script_paths_to_reload.clear();
}

bool DocumentEditorContainer::_test_script_times_on_disk(Ref<Resource> p_for_script) {
	disk_changed_list->clear();
	TreeItem *r = disk_changed_list->create_item();

	bool need_ask = false;
	bool need_reload = false;
	bool use_autoreload = EDITOR_GET("text_editor/behavior/files/auto_reload_scripts_on_external_change");

	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i));
		if (!seb) {
			continue;
		}

		Ref<Resource> edited_res = seb->get_edited_resource();
		if (p_for_script.is_valid() && edited_res.is_valid() && p_for_script != edited_res) {
			continue;
		}

		if (edited_res->is_built_in()) {
			continue; // Internal script, who cares.
		}

		uint64_t last_date = seb->edited_file_data.last_modified_time;
		uint64_t date = FileAccess::get_modified_time(seb->edited_file_data.path);

		if (last_date != date) {
			TreeItem *ti = disk_changed_list->create_item(r);
			ti->set_text(0, seb->edited_file_data.path.get_file());

			if (!use_autoreload || seb->is_unsaved()) {
				need_ask = true;
			}
			need_reload = true;
		}
	}

	if (need_reload) {
		if (!need_ask) {
			reload_scripts();
			need_reload = false;
		} else {
			callable_mp((Window *)disk_changed, &Window::popup_centered_ratio).call_deferred(0.3);
		}
	}

	return need_reload;
}

static void _find_changed_scripts_for_external_editor(Node *p_base, Node *p_current, HashSet<Ref<Script>> &r_scripts) {
	if (p_current->get_owner() != p_base && p_base != p_current) {
		return;
	}
	Ref<Script> c = p_current->get_script();

	if (c.is_valid()) {
		r_scripts.insert(c);
	}

	for (int i = 0; i < p_current->get_child_count(); i++) {
		_find_changed_scripts_for_external_editor(p_base, p_current->get_child(i), r_scripts);
	}
}

void DocumentEditorContainer::_update_modified_scripts_for_external_editor(Ref<Script> p_for_script) {
	bool use_external_editor = bool(EDITOR_GET("text_editor/external/use_external_editor"));

	ERR_FAIL_NULL(get_tree());

	HashSet<Ref<Script>> scripts;

	Node *base = get_tree()->get_edited_scene_root();
	if (base) {
		_find_changed_scripts_for_external_editor(base, base, scripts);
	}

	for (const Ref<Script> &E : scripts) {
		Ref<Script> scr = E;

		if (!use_external_editor && !scr->get_language()->overrides_external_editor()) {
			continue; // We're not using an external editor for this script.
		}

		if (p_for_script.is_valid() && p_for_script != scr) {
			continue;
		}

		if (scr->is_built_in()) {
			continue; //internal script, who cares, though weird
		}

		uint64_t last_date = scr->get_last_modified_time();
		uint64_t date = FileAccess::get_modified_time(scr->get_path());

		if (last_date != date) {
			Ref<Script> rel_scr = ResourceLoader::load(scr->get_path(), scr->get_class(), ResourceFormatLoader::CACHE_MODE_IGNORE);
			ERR_CONTINUE(rel_scr.is_null());
			scr->set_source_code(rel_scr->get_source_code());
			scr->set_last_modified_time(rel_scr->get_last_modified_time());
			scr->update_exports();

			trigger_live_script_reload(scr->get_path());
		}
	}
}

void _import_text_editor_theme(const String &p_file) {
	if (p_file.get_extension() != "tet") {
		EditorToaster::get_singleton()->popup_str(TTR("Importing theme failed. File is not a text editor theme file (.tet)."), EditorToaster::SEVERITY_ERROR);
		return;
	}
	const String theme_name = p_file.get_file().get_basename();
	if (EditorSettings::is_default_text_editor_theme(theme_name.to_lower())) {
		EditorToaster::get_singleton()->popup_str(TTR("Importing theme failed. File name cannot be 'Default', 'Custom', or 'Godot 2'."), EditorToaster::SEVERITY_ERROR);
		return;
	}

	const String theme_dir = EditorPaths::get_singleton()->get_text_editor_themes_dir();
	Ref<DirAccess> d = DirAccess::open(theme_dir);
	Error err = FAILED;
	if (d.is_valid()) {
		err = d->copy(p_file, theme_dir.path_join(p_file.get_file()));
	}

	if (err != OK) {
		EditorToaster::get_singleton()->popup_str(TTR("Importing theme failed. Failed to copy theme file."), EditorToaster::SEVERITY_ERROR);
		return;
	}

	// Reload themes and switch to new theme.
	EditorSettings::get_singleton()->update_text_editor_themes_list();
	EditorSettings::get_singleton()->set_manually("text_editor/theme/color_theme", theme_name, true);
	EditorSettings::get_singleton()->notify_changes();
}

void _save_text_editor_theme_as(const String &p_file) {
	String file = p_file;
	if (p_file.get_extension() != "tet") {
		file += ".tet";
	}

	const String theme_name = file.get_file().get_basename();
	if (EditorSettings::is_default_text_editor_theme(theme_name.to_lower())) {
		EditorToaster::get_singleton()->popup_str(TTR("Saving theme failed. File name cannot be 'Default', 'Custom', or 'Godot 2'."), EditorToaster::SEVERITY_ERROR);
		return;
	}

	const String theme_section = "color_theme";
	const Ref<ConfigFile> cf = memnew(ConfigFile);

	// Use the keys from the Godot 2 theme to know which settings to save.
	HashMap<StringName, Color> text_colors = EditorSettings::get_godot2_text_editor_theme();
	text_colors.sort();
	for (const KeyValue<StringName, Color> &text_color : text_colors) {
		const Color val = EditorSettings::get_singleton()->get_setting(text_color.key);
		const String &key = text_color.key.string().replace("text_editor/theme/highlighting/", "");
		cf->set_value(theme_section, key, val.to_html());
	}

	const Error err = cf->save(file);
	if (err != OK) {
		EditorToaster::get_singleton()->popup_str(TTR("Saving theme failed."), EditorToaster::SEVERITY_ERROR);
		return;
	}

	// Reload themes and switch to saved theme.
	EditorSettings::get_singleton()->update_text_editor_themes_list();
	if (p_file.get_base_dir() == EditorPaths::get_singleton()->get_text_editor_themes_dir()) {
		// Don't need to emit signal or notify changes as the colors are already set.
		EditorSettings::get_singleton()->set_manually("text_editor/theme/color_theme", theme_name, false);
	}
}

bool DocumentEditorContainer::_script_exists(const String &p_path) const {
	if (p_path.is_empty()) {
		return false;
	} else if (p_path.is_resource_file()) {
		return FileAccess::exists(p_path);
	} else {
		return FileAccess::exists(p_path.get_slice("::", 0));
	}
}

void DocumentEditorContainer::_file_dialog_action(const String &p_file) {
	switch (file_dialog_option) {
		case FILE_MENU_NEW_TEXTFILE: {
			Error err;
			{
				Ref<FileAccess> file = FileAccess::open(p_file, FileAccess::WRITE, &err);
				if (err) {
					EditorNode::get_singleton()->show_warning(TTR("Error writing TextFile:") + "\n" + p_file, TTR("Error!"));
					break;
				}
			}

			if (EditorFileSystem::get_singleton()) {
				if (textfile_extensions.has(p_file.get_extension())) {
					EditorFileSystem::get_singleton()->update_file(p_file);
				}
			}
			[[fallthrough]];
		}
		case FILE_MENU_OPEN: {
			open_file(p_file);
		} break;
		case FILE_MENU_SAVE_AS: {
			if (ScriptEditorBase *current = _get_current_editor()) {
				Ref<Resource> resource = current->get_edited_resource();
				String path = ProjectSettings::get_singleton()->localize_path(p_file);
				Error err = _save_text_file(resource, path);

				if (err != OK) {
					EditorNode::get_singleton()->show_warning(TTR("Error saving file!"));
					return;
				}

				resource->set_path(path);
				_update_filenames();
			}
		} break;
		case THEME_SAVE_AS: {
			_save_text_editor_theme_as(p_file);
		} break;
		case THEME_IMPORT: {
			_import_text_editor_theme(p_file);
		} break;
	}
	file_dialog_option = -1;
}

Dictionary DocumentEditorContainer::get_context_data(Control *p_tab_control) {
	Ref<Resource> current_resource;
	String res_path;
	ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(p_tab_control);
	if (seb) {
		current_resource = seb->get_edited_resource();
		if (current_resource.is_valid()) {
			res_path = current_resource->get_path();
		}
	} else {
		EditorHelp *help = Object::cast_to<EditorHelp>(p_tab_control);
		if (help) {
			res_path = "help:" + help->get_class().unquote();
		}
	}
	EditorContextMenuPlugin::OptionsData context_data;
	context_data["selected_resource"] = current_resource;
	context_data["path"] = res_path;
	return context_data;
}

List<String> DocumentEditorContainer::_get_recognized_extensions() {
	List<String> extensions;
	for (const String &type : handled_resource_types) {
		ResourceLoader::get_recognized_extensions_for_type(type, &extensions);
	}
	return extensions;
}

void DocumentEditorContainer::_menu_option(int p_option) {
	Node *current_editor = tab_container->get_current_tab_control();
	ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(current_editor);
	EditorHelp *eh = Object::cast_to<EditorHelp>(current_editor);
	switch (p_option) {
		case FILE_MENU_NEW_SCRIPT: {
			script_create_dialog->config("Node", "new_script", false, false);
			script_create_dialog->popup_centered();
		} break;
		case FILE_MENU_NEW_TEXTFILE: {
			file_dialog->set_file_mode(EditorFileDialog::FILE_MODE_SAVE_FILE);
			file_dialog->set_access(EditorFileDialog::ACCESS_FILESYSTEM);
			file_dialog_option = FILE_MENU_NEW_TEXTFILE;

			file_dialog->clear_filters();
			for (const String &E : textfile_extensions) {
				file_dialog->add_filter("*." + E, E.to_upper());
			}
			file_dialog->set_title(TTRC("New Text File..."));
			file_dialog->popup_file_dialog();
		} break;
		case FILE_MENU_NEW_SHADER: {
			String base_path = FileSystemDock::get_singleton()->get_current_path().get_base_dir();
			shader_create_dialog->config(base_path.path_join("new_shader"), false, false, "Shader");
			shader_create_dialog->popup_centered();
		} break;
		case FILE_MENU_NEW_INCLUDE: {
			String base_path = FileSystemDock::get_singleton()->get_current_path().get_base_dir();
			shader_create_dialog->config(base_path.path_join("new_shader"), false, false, "ShaderInclude");
			shader_create_dialog->popup_centered();
		} break;
		case FILE_MENU_OPEN: {
			file_dialog->set_file_mode(EditorFileDialog::FILE_MODE_OPEN_FILE);
			file_dialog->set_access(EditorFileDialog::ACCESS_FILESYSTEM);
			file_dialog_option = FILE_MENU_OPEN;

			List<String> extensions;
			ResourceLoader::get_recognized_extensions_for_type("Script", &extensions);
			file_dialog->clear_filters();
			for (const String &extension : extensions) {
				file_dialog->add_filter("*." + extension, extension.to_upper());
			}

			for (const String &E : textfile_extensions) {
				file_dialog->add_filter("*." + E, E.to_upper());
			}

			file_dialog->set_title(TTRC("Open File"));
			file_dialog->popup_file_dialog();
			return;
		} break;
		case FILE_MENU_OPEN_SHADER: {
			InspectorDock::get_singleton()->open_resource("Shader");
		} break;
		case FILE_MENU_OPEN_INCLUDE: {
			InspectorDock::get_singleton()->open_resource("ShaderInclude");
		} break;
		case FILE_MENU_REOPEN_CLOSED: {
			if (previous_scripts.is_empty()) {
				return;
			}

			String path = previous_scripts.back()->get();
			previous_scripts.pop_back();

			bool built_in = !path.is_resource_file();

			if (_get_recognized_extensions().find(path.get_extension()) || built_in) {
				if (built_in) {
					String res_path = path.get_slice("::", 0);
					EditorNode::get_singleton()->load_scene_or_resource(res_path, false, false);
				}

				Ref<Resource> scr = ResourceLoader::load(path);
				if (scr.is_null()) {
					EditorNode::get_singleton()->show_warning(TTR("Could not load file at:") + "\n\n" + path, TTR("Error!"));
					file_dialog_option = -1;
					return;
				}

				edit(scr);
				file_dialog_option = -1;
			} else {
				Error error;
				Ref<TextFile> text_file = _load_text_file(path, &error);
				if (error != OK) {
					EditorNode::get_singleton()->show_warning(TTR("Could not load file at:") + "\n\n" + path, TTR("Error!"));
				}

				if (text_file.is_valid()) {
					edit(text_file);
					file_dialog_option = -1;
				}
			}
		} break;
		case FILE_MENU_SAVE_ALL: {
			if (_test_script_times_on_disk()) {
				return;
			}

			save_all_scripts();
		} break;
		case FILE_MENU_INSPECT: {
			if (seb && seb->get_edited_resource().is_valid()) {
				EditorNode::get_singleton()->push_item(seb->get_edited_resource().ptr());
			}
		} break;
		case FILE_MENU_INSPECT_NATIVE_SHADER_CODE: {
			if (seb) {
				Ref<Shader> shader = seb->get_edited_resource();
				if (shader.is_valid()) {
					shader->inspect_native_shader_code();
				}
			}
		} break;
		case SEARCH_IN_FILES:
		case REPLACE_IN_FILES: {
			FindInFiles::get_singleton()->open_dock("", REPLACE_IN_FILES == p_option);
		}; break;
		case SEARCH_HELP: {
			_help_search();
		} break;
		case SEARCH_WEBSITE: {
			bool native_class_doc = false;
			if (eh) {
				const HashMap<String, DocData::ClassDoc>::ConstIterator E = EditorHelp::get_doc_data()->class_list.find(eh->get_class());
				native_class_doc = E && !E->value.is_script_doc;
			}
			if (native_class_doc) {
				String name = eh->get_class().to_lower();
				String doc_url = vformat(GODOT_VERSION_DOCS_URL "/classes/class_%s.html", name);
				OS::get_singleton()->shell_open(doc_url);
			} else if (seb) {
				String doc_url = vformat(GODOT_VERSION_DOCS_URL "%s", seb->get_doc_url_path());
				OS::get_singleton()->shell_open(doc_url);
			} else {
				OS::get_singleton()->shell_open(GODOT_VERSION_DOCS_URL "/");
			}
		} break;
		case FILE_MENU_HISTORY_NEXT: {
			_history_forward();
		} break;
		case FILE_MENU_HISTORY_PREV: {
			_history_back();
		} break;
		case FILE_MENU_SORT: {
			sort_document_editors();
		} break;
		case FILE_MENU_CLOSE: {
			if (seb && seb->is_unsaved()) {
				_ask_close_current_unsaved_tab(seb);
			} else {
				_close_current_tab(false);
			}
		} break;
		case FILE_MENU_CLOSE_DOCS: {
			_close_docs_tab();
		} break;
		case FILE_MENU_CLOSE_OTHER_TABS: {
			_close_other_tabs();
		} break;
		case FILE_MENU_CLOSE_TABS_BELOW: {
			_close_tabs_below();
		} break;
		case FILE_MENU_CLOSE_ALL: {
			_close_all_tabs();
		} break;
		case FILE_MENU_MOVE_UP: {
			if (tab_container->get_current_tab() > 0) {
				tab_container->move_child(current_editor, tab_container->get_current_tab() - 1);
				document_list->update_list();
			}
		} break;
		case FILE_MENU_MOVE_DOWN: {
			if (tab_container->get_current_tab() < tab_container->get_tab_count() - 1) {
				tab_container->move_child(current_editor, tab_container->get_current_tab() + 1);
				document_list->update_list();
			}
		} break;
	}

	if (p_option >= EditorContextMenuPlugin::BASE_ID) {
		EditorContextMenuPluginManager::get_singleton()->activate_custom_option(EditorContextMenuPlugin::CONTEXT_SLOT_SCRIPT_EDITOR, p_option);
		return;
	}

	if (seb) {
		switch (p_option) {
			case FILE_MENU_SAVE: {
				save_current_script();
			} break;
			case FILE_MENU_SAVE_AS: {
				_auto_format_text(seb);

				Ref<Resource> resource = seb->get_edited_resource();
				Ref<TextFile> text_file = resource;
				Ref<Script> scr = resource;

				if (text_file.is_valid()) {
					file_dialog->set_file_mode(EditorFileDialog::FILE_MODE_SAVE_FILE);
					file_dialog->set_access(EditorFileDialog::ACCESS_FILESYSTEM);
					file_dialog_option = FILE_MENU_SAVE_AS;

					List<String> extensions;
					ResourceLoader::get_recognized_extensions_for_type("Script", &extensions);
					file_dialog->clear_filters();
					file_dialog->set_current_dir(text_file->get_path().get_base_dir());
					file_dialog->set_current_file(text_file->get_path().get_file());
					file_dialog->set_title(TTRC("Save File As..."));
					file_dialog->popup_file_dialog();
					break;
				}

				if (scr.is_valid()) {
					clear_docs_from_script(scr);
				}

				EditorNode::get_singleton()->push_item(resource.ptr());
				EditorNode::get_singleton()->save_resource_as(resource);

				if (scr.is_valid()) {
					update_docs_from_script(scr);
				}
			} break;

			case FILE_MENU_SOFT_RELOAD_TOOL: {
				Ref<Script> scr = seb->get_edited_resource();
				if (scr.is_null()) {
					EditorNode::get_singleton()->show_warning(TTR("Can't obtain the script for reloading."));
					break;
				}
				if (!scr->is_tool()) {
					EditorNode::get_singleton()->show_warning(TTR("Reload only takes effect on tool scripts."));
					return;
				}
				scr->reload(true);

			} break;

			case FILE_MENU_RUN: {
				Ref<Script> scr = seb->get_edited_resource();
				if (scr.is_null()) {
					EditorToaster::get_singleton()->popup_str(TTR("Cannot run the edited file because it's not a script."), EditorToaster::SEVERITY_WARNING);
					break;
				}

				seb->apply_code();

				EditorNode::get_singleton()->run_editor_script(scr);
			} break;
			case FILE_MENU_COPY_PATH: {
				_copy_script_path();
			} break;
			case FILE_MENU_COPY_UID: {
				_copy_script_uid();
			} break;
			case FILE_MENU_SHOW_IN_FILE_SYSTEM: {
				const Ref<Resource> res = seb->get_edited_resource();
				String path = res->get_path();
				if (!path.is_empty()) {
					if (res->is_built_in()) {
						path = path.get_slice("::", 0); // Show the scene instead.
					}

					FileSystemDock::get_singleton()->navigate_to_path(path);
				}
			} break;
			case FILE_MENU_OPEN_GENERATED_DOCUMENTATION: {
				const String doc_class = document_list->get_current_script_documentation();
				if (!doc_class.is_empty()) {
					_help_class_open(doc_class);
				}
			} break;
		}
	} else if (eh) {
		switch (p_option) {
			case HELP_SEARCH_FIND: {
				eh->popup_search();
			} break;
			case HELP_SEARCH_FIND_NEXT: {
				eh->search_again();
			} break;
			case HELP_SEARCH_FIND_PREVIOUS: {
				eh->search_again(true);
			} break;
		}
	}
}

void DocumentEditorContainer::_theme_option(int p_option) {
	switch (p_option) {
		case THEME_IMPORT: {
			file_dialog->set_file_mode(EditorFileDialog::FILE_MODE_OPEN_FILE);
			file_dialog->set_access(EditorFileDialog::ACCESS_FILESYSTEM);
			file_dialog_option = THEME_IMPORT;
			file_dialog->clear_filters();
			file_dialog->add_filter("*.tet");
			file_dialog->set_title(TTRC("Import Theme"));
			file_dialog->popup_file_dialog();
		} break;
		case THEME_RELOAD: {
			EditorSettings::get_singleton()->mark_setting_changed("text_editor/theme/color_theme");
			EditorSettings::get_singleton()->notify_changes();
		} break;
		case THEME_SAVE_AS: {
			DocumentEditorContainer::_show_save_theme_as_dialog();
		} break;
	}
}

void DocumentEditorContainer::_show_save_theme_as_dialog() {
	file_dialog->set_file_mode(EditorFileDialog::FILE_MODE_SAVE_FILE);
	file_dialog->set_access(EditorFileDialog::ACCESS_FILESYSTEM);
	file_dialog_option = THEME_SAVE_AS;
	file_dialog->clear_filters();
	file_dialog->add_filter("*.tet");
	file_dialog->set_current_path(EditorPaths::get_singleton()->get_text_editor_themes_dir().path_join(EDITOR_GET("text_editor/theme/color_theme")) + " New");
	file_dialog->set_title(TTRC("Save Theme As..."));
	file_dialog->popup_file_dialog();
}

bool DocumentEditorContainer::_has_docs_tab() const {
	const int child_count = tab_container->get_tab_count();
	for (int i = 0; i < child_count; i++) {
		if (Object::cast_to<EditorHelp>(tab_container->get_tab_control(i))) {
			return true;
		}
	}
	return false;
}

bool DocumentEditorContainer::_has_script_tab() const {
	const int child_count = tab_container->get_tab_count();
	for (int i = 0; i < child_count; i++) {
		if (Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i))) {
			return true;
		}
	}
	return false;
}

void DocumentEditorContainer::_notification(int p_what) {
	switch (p_what) {
		case NOTIFICATION_ENTER_TREE: {
			_apply_editor_settings();
			[[fallthrough]];
		}

		case NOTIFICATION_TRANSLATION_CHANGED: {
			_update_filenames();
			_update_online_doc();
			[[fallthrough]];
		}
		case NOTIFICATION_LAYOUT_DIRECTION_CHANGED:
		case NOTIFICATION_THEME_CHANGED: {
			tab_container->add_theme_style_override(SceneStringName(panel), get_theme_stylebox(SNAME("ScriptEditor"), EditorStringName(EditorStyles)));

			_calculate_script_name_button_size();

			if (menu_button != nullptr) {
				menu_button->set_button_icon(get_editor_theme_icon(SNAME("TripleBar")));
			}

			if (is_main_editor) {
				help_search->set_button_icon(get_editor_theme_icon(SNAME("HelpSearch")));
			}
			site_search->set_button_icon(get_editor_theme_icon(SNAME("ExternalLink")));

			if (is_layout_rtl()) {
				script_forward->set_button_icon(get_editor_theme_icon(SNAME("Back")));
				script_back->set_button_icon(get_editor_theme_icon(SNAME("Forward")));
			} else {
				script_forward->set_button_icon(get_editor_theme_icon(SNAME("Forward")));
				script_back->set_button_icon(get_editor_theme_icon(SNAME("Back")));
			}

			recent_scripts->reset_size();

			toggle_files_button->set_button_icon(get_editor_theme_icon(SNAME("SidebarLeft")));
		} break;

		case EditorSettings::NOTIFICATION_EDITOR_SETTINGS_CHANGED: {
			if (EditorThemeManager::is_generated_theme_outdated() ||
					EditorSettings::get_singleton()->check_changed_settings_in_group("interface/editor/fonts") ||
					EditorSettings::get_singleton()->check_changed_settings_in_group("text_editor") ||
					EditorSettings::get_singleton()->check_changed_settings_in_group("docks/filesystem")) {
				_apply_editor_settings();
			}
		} break;

		case NOTIFICATION_READY: {
			if (is_main_editor) {
				InspectorDock::get_singleton()->connect("request_help", callable_mp(this, &DocumentEditorContainer::_help_class_open));
				EditorNode::get_singleton()->connect("request_help_search", callable_mp(this, &DocumentEditorContainer::_help_search));
				EditorNode::get_singleton()->connect("script_add_function_request", callable_mp(this, &DocumentEditorContainer::_add_callback));
			}
			EditorNode::get_singleton()->connect("scene_closed", callable_mp(this, &DocumentEditorContainer::_close_builtin_scripts_from_scene));
			EditorNode::get_singleton()->connect("resource_saved", callable_mp(this, &DocumentEditorContainer::_res_saved_callback));
			EditorNode::get_singleton()->connect("scene_saved", callable_mp(this, &DocumentEditorContainer::_scene_saved_callback));
			// Connect to scene_root child entered instead of scene_changed for new scenes.
			EditorNode::get_singleton()->get_scene_root()->connect("child_entered_tree", callable_mp(this, &DocumentEditorContainer::_connect_to_scene).unbind(1));
			FileSystemDock::get_singleton()->connect("files_moved", callable_mp(this, &DocumentEditorContainer::_files_moved));
			FileSystemDock::get_singleton()->connect("file_removed", callable_mp(this, &DocumentEditorContainer::_file_removed));

			script_split->connect("dragged", callable_mp(this, &DocumentEditorContainer::_split_dragged));
			list_split->connect("dragged", callable_mp(this, &DocumentEditorContainer::_split_dragged));

			EditorFileSystem::get_singleton()->connect("filesystem_changed", callable_mp(this, &DocumentEditorContainer::_update_filenames));
#ifdef ANDROID_ENABLED
			set_process(true);
#endif
		} break;

#ifdef ANDROID_ENABLED
		case NOTIFICATION_VISIBILITY_CHANGED: {
			set_process(is_visible_in_tree());
		} break;

		case NOTIFICATION_PROCESS: {
			if (!is_visible()) {
				break;
			}

			const int kb_height = DisplayServer::get_singleton()->virtual_keyboard_get_height();
			if (kb_height == last_kb_height) {
				break;
			}

			last_kb_height = kb_height;
			float spacer_height = 0.0f;

			if (EditorNode::get_singleton()->is_portrait()) {
				// Reset virtual_keyboard_spacer and let EditorNode handle resizing in portrait mode.
				virtual_keyboard_spacer->set_custom_minimum_size(Size2());
			} else {
				const float status_bar_height = 28 * EDSCALE;
				const float control_bottom = get_global_position().y + get_size().y;
				const float extra_bottom = get_viewport_rect().size.y - control_bottom;
				spacer_height = float(kb_height) - extra_bottom - status_bar_height;
				spacer_height = fmax(0, spacer_height);
				virtual_keyboard_spacer->set_custom_minimum_size(Size2(0, spacer_height));
				EditorSceneTabs::get_singleton()->set_visible(kb_height == 0);
			}

			// Make sure caret is visible after resize.
			if (TextEditorBase *editor = Object::cast_to<TextEditorBase>(_get_current_editor())) {
				if (CodeTextEditor *code_editor = editor->get_code_editor()) {
					if (CodeEdit *text_editor = code_editor->get_text_editor()) {
						if (text_editor->has_focus()) {
							text_editor->adjust_viewport_to_caret();
						}
					}
				}
			}
		} break;
#endif
		case NOTIFICATION_APPLICATION_FOCUS_IN: {
			if (is_inside_tree()) {
				_test_script_times_on_disk();
				_update_modified_scripts_for_external_editor();
			}
		} break;

		case NOTIFICATION_RESIZED: {
			if (!is_inside_tree()) {
				return;
			}
			float cur_size = get_size().x;
			float extra_size = 20 * EDSCALE;
			if (menu_bar) {
				float bar_min_size = menu_hb->get_minimum_size().x;
				if (cur_size < bar_min_size + extra_size) {
					_set_menu_type_compact(true);
				}
			} else if (menu_button) {
				float dead_zone_size = 10 * EDSCALE;
				if (cur_size > menu_bar_full_size + extra_size + dead_zone_size) {
					_set_menu_type_compact(false);
				}
			}
		} break;
	}
}

void DocumentEditorContainer::_close_builtin_scripts_from_scene(const String &p_scene) {
	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		if (ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i))) {
			Ref<Resource> res = seb->get_edited_resource();
			if (res.is_valid() && res->is_built_in() && res->get_path().begins_with(p_scene)) { // Is an internal script and belongs to scene being closed.
				_close_tab(i, false);
				i--;
			}
		}
	}
}

void DocumentEditorContainer::_toggle_files_pressed(bool p_pressed) {
	ERR_FAIL_NULL(list_split);
	list_split->set_visible(p_pressed);
	EditorSettings::get_singleton()->set_project_metadata("show_files_panel", config_section, list_split->is_visible());
}

void DocumentEditorContainer::edited_scene_changed() {
	_update_modified_scripts_for_external_editor();
}

Vector<String> DocumentEditorContainer::_get_breakpoints() {
	List<String> bpoints_list;
	get_breakpoints(&bpoints_list);

	Vector<String> ret;
	for (const String &E : bpoints_list) {
		ret.push_back(E);
	}

	return ret;
}

void DocumentEditorContainer::get_breakpoints(List<String> *p_breakpoints) {
	HashSet<String> loaded_scripts;
	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		CodeEditorBase *ceb = Object::cast_to<CodeEditorBase>(tab_container->get_tab_control(i));
		if (!ceb) {
			continue;
		}

		Ref<Script> scr = ceb->get_edited_resource();
		if (scr.is_null()) {
			continue;
		}

		String base = scr->get_path();
		loaded_scripts.insert(base);
		if (base.is_empty() || base.begins_with("local://")) {
			continue;
		}

		PackedInt32Array bpoints = ceb->get_breakpoints();
		for (int32_t bpoint : bpoints) {
			p_breakpoints->push_back(base + ":" + itos((int)bpoint + 1));
		}
	}

	// Load breakpoints that are in closed scripts.
	Vector<String> cached_editors = script_editor_cache->get_sections();
	for (const String &E : cached_editors) {
		if (loaded_scripts.has(E)) {
			continue;
		}

		Array breakpoints = _get_cached_breakpoints_for_script(E);
		for (int breakpoint : breakpoints) {
			p_breakpoints->push_back(E + ":" + itos((int)breakpoint + 1));
		}
	}
}

void DocumentEditorContainer::ensure_select_current() {
	if (restoring_layout) {
		return;
	}
	if (tab_container->get_current_tab() >= 0) {
		TextEditorBase *teb = Object::cast_to<TextEditorBase>(_get_current_editor());
		if (teb) {
			teb->enable_editor();
		}
		if (_get_current_editor() && !grab_focus_block && is_visible_in_tree()) {
			_get_current_editor()->ensure_focus();
		}
	}
	_update_find_replace_bar();

	_update_selected_editor_menu();

	document_list->update_list();

	document_outline->update_outline();
	document_outline->update_visibility();

	_update_document_name_button();
}

void DocumentEditorContainer::_connect_to_scene() {
	if (!highlight_scene_scripts) {
		return;
	}
	Node *edited_scene = EditorNode::get_singleton()->get_edited_scene();
	if (!edited_scene) {
		return;
	}
	_connect_to_scene_recursive(edited_scene);
}

void DocumentEditorContainer::_connect_to_scene_recursive(Node *p_current) {
	_queue_update_list();
	const Callable update_callable = callable_mp(this, &DocumentEditorContainer::_queue_update_list);
	if (p_current->is_connected(CoreStringName(script_changed), update_callable)) {
		return;
	}
	p_current->connect(CoreStringName(script_changed), update_callable);
	p_current->connect(SceneStringName(tree_exited), update_callable);
	// Use `child_entered_tree` to recursively connect to children.
	p_current->connect(SNAME("child_entered_tree"), callable_mp(this, &DocumentEditorContainer::_connect_to_scene_recursive));
}

void DocumentEditorContainer::_update_document_list() {
	document_list->update_list();
	list_update_queued = false;
}

void DocumentEditorContainer::_queue_update_list() {
	if (list_update_queued || !highlight_scene_scripts) {
		return;
	}
	list_update_queued = true;
	callable_mp(this, &DocumentEditorContainer::_update_document_list).call_deferred();
}

void DocumentEditorContainer::_update_online_doc() {
	Node *current = tab_container->get_current_tab_control();

	EditorHelp *eh = Object::cast_to<EditorHelp>(current);
	bool native_class_doc = false;
	if (eh) {
		const HashMap<String, DocData::ClassDoc>::ConstIterator E = EditorHelp::get_doc_data()->class_list.find(eh->get_class());
		native_class_doc = E && !E->value.is_script_doc;
	}
	if (native_class_doc) {
		String name = eh->get_class();
		String tooltip = vformat(TTR("Open '%s' in Godot online documentation."), name);
		site_search->set_text(TTRC("Open in Online Docs"));
		site_search->set_tooltip_text(tooltip);
	} else {
		site_search->set_text(TTRC("Online Docs"));
		site_search->set_tooltip_text(TTRC("Open Godot online documentation."));
	}

	if (menu_button) {
		int idx = menu_button->get_popup()->get_item_index(SEARCH_WEBSITE);
		menu_button->get_popup()->set_item_text(idx, site_search->get_text());
		menu_button->get_popup()->set_item_tooltip(idx, site_search->get_tooltip_text());
	}
}

Ref<TextFile> DocumentEditorContainer::_load_text_file(const String &p_path, Error *r_error) const {
	if (r_error) {
		*r_error = ERR_FILE_CANT_OPEN;
	}

	String local_path = ProjectSettings::get_singleton()->localize_path(p_path);
	String path = ResourceLoader::path_remap(local_path);

	// Reuse an already-open TextFile resource to avoid creating duplicates.
	// This prevents opening the same file multiple times as "unsaved" tabs.
	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i));
		if (!seb) {
			continue;
		}

		if (seb->edited_file_data.path == local_path) {
			Ref<TextFile> existing_text_file = seb->get_edited_resource();
			if (existing_text_file.is_valid()) {
				if (r_error) {
					*r_error = OK;
				}
				return existing_text_file;
			}
		}
	}

	Ref<TextFile> text_file;
	text_file.instantiate();
	Error err = text_file->load_text(path);

	ERR_FAIL_COND_V_MSG(err != OK, Ref<Resource>(), "Cannot load text file '" + path + "'.");

	text_file->set_file_path(local_path);
	text_file->set_path(local_path, true);

	if (ResourceLoader::get_timestamp_on_load()) {
		text_file->set_last_modified_time(FileAccess::get_modified_time(path));
	}

	if (r_error) {
		*r_error = OK;
	}

	return text_file;
}

Error DocumentEditorContainer::_save_text_file(Ref<TextFile> p_text_file, const String &p_path) {
	Ref<TextFile> sqscr = p_text_file;
	ERR_FAIL_COND_V(sqscr.is_null(), ERR_INVALID_PARAMETER);

	String source = sqscr->get_text();

	Error err;
	{
		Ref<FileAccess> file = FileAccess::open(p_path, FileAccess::WRITE, &err);

		ERR_FAIL_COND_V_MSG(err, err, "Cannot save text file '" + p_path + "'.");

		file->store_string(source);
		if (file->get_error() != OK && file->get_error() != ERR_FILE_EOF) {
			return ERR_CANT_CREATE;
		}
	}

	if (ResourceSaver::get_timestamp_on_save()) {
		p_text_file->set_last_modified_time(FileAccess::get_modified_time(p_path));
	}

	EditorFileSystem::get_singleton()->update_file(p_path);

	_res_saved_callback(sqscr);
	return OK;
}

bool DocumentEditorContainer::edit(const Ref<Resource> &p_resource, int p_line, int p_col, bool p_grab_focus) {
	if (p_resource.is_null()) {
		return false;
	}

	Ref<Script> scr = p_resource;

	// Don't open dominant script if using an external editor.
	bool use_external_editor = ScriptEditor::get_singleton()->should_use_external_editor(p_resource);
	const bool open_dominant = EDITOR_GET("text_editor/behavior/files/open_dominant_script_on_scene_change");

	const bool should_open = (open_dominant && !use_external_editor) || !EditorNode::get_singleton()->is_changing_scene();

	if (scr.is_valid() && scr->get_language()->overrides_external_editor()) {
		if (should_open) {
			Error err = scr->get_language()->open_in_external_editor(scr, p_line >= 0 ? p_line : 0, p_col);
			if (err != OK) {
				ERR_PRINT("Couldn't open script in the overridden external text editor");
			}
		}
		return false;
	}

	if (use_external_editor &&
			(EditorDebuggerNode::get_singleton()->get_dump_stack_script() != p_resource || (EditorDebuggerNode::get_singleton()->get_debug_with_external_editor() && scr.is_valid())) &&
			p_resource->get_path().is_resource_file()) {
		if (ScriptEditorPlugin::open_in_external_editor(ProjectSettings::get_singleton()->globalize_path(p_resource->get_path()), p_line, p_col)) {
			return false;
		} else {
			ERR_PRINT("Couldn't open external text editor, falling back to the internal editor. Review your `text_editor/external/` editor settings.");
		}
	}

	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i));
		if (!seb) {
			continue;
		}

		if ((scr.is_valid() && seb->get_edited_resource() == p_resource) || seb->get_edited_resource()->get_path() == p_resource->get_path()) {
			if (should_open) {
				TextEditorBase *teb = Object::cast_to<TextEditorBase>(seb);
				if (teb) {
					teb->enable_editor();
				}

				if (tab_container->get_current_tab() != i) {
					grab_focus_block = !p_grab_focus;
					_go_to_tab(i, !teb);
					grab_focus_block = false;
				} else if (is_visible_in_tree() && p_grab_focus) {
					seb->ensure_focus();
				}

				if (teb) {
					ScriptEditorNavigationMarker::get_singleton()->locate_begin();
					if (p_line >= 0) {
						teb->goto_line_and_center_if_necessary(p_line, p_col);
					} else {
						teb->trigger_history_save_on_navigate();
					}
					ScriptEditorNavigationMarker::get_singleton()->locate_end();
				}
				document_list->ensure_current_is_visible();
			}
			return true;
		}
	}

	// doesn't have it, make a new one
	ScriptEditorBase *seb = nullptr;

	for (int i = script_editor_func_count - 1; i >= 0; i--) {
		seb = script_editor_funcs[i](p_resource);
		if (seb) {
			break;
		}
	}
	ERR_FAIL_NULL_V(seb, false);

	seb->set_edited_resource(p_resource);

	grab_focus_block = !p_grab_focus;
	tab_container->add_child(seb);
	grab_focus_block = false;

	if (TextEditorBase *teb = Object::cast_to<TextEditorBase>(seb)) {
		if (p_grab_focus) {
			teb->enable_editor();
		}

		ScriptEditorBase::DocumentMenuHandlerBase *menu_handler = nullptr;
		for (ScriptEditorBase::DocumentMenuHandlerBase *handler : menu_handlers) {
			if (handler->handles(teb)) {
				menu_handler = handler;
				break;
			}
		}
		if (!menu_handler) {
			menu_handler = teb->create_menu_handler(this);
			menu_handlers.push_back(menu_handler);
			add_child(menu_handler);
			const Vector<PopupMenu *> menus = menu_handler->get_popup_menus();
			for (PopupMenu *menu : menus) {
				all_popup_menus.push_back(menu);
			}
		}
	}

	_update_filenames();
	grab_focus_block = !p_grab_focus;
	_go_to_tab(tab_container->get_tab_count() - 1);
	ensure_select_current();
	grab_focus_block = false;
	_add_recent_script(p_resource->get_path());

	// If we delete a script within the filesystem, the original resource path
	// is lost, so keep it as `edited_file_data` to figure out the exact tab to delete.
	seb->edited_file_data.path = p_resource->get_path();
	seb->edited_file_data.last_modified_time = FileAccess::get_modified_time(p_resource->get_path());

	seb->connect("name_changed", callable_mp(this, &DocumentEditorContainer::_update_filenames));
	seb->connect("_validation_updated", callable_mp(this, &DocumentEditorContainer::_validation_updated));

	if (TextEditorBase *teb = Object::cast_to<TextEditorBase>(seb)) {
		// Syntax highlighting.
		bool highlighter_set = false;
		bool is_shader_editor = Object::cast_to<ShaderTextEditor>(teb) != nullptr;
		for (int i = 0; i < syntax_highlighters.size(); i++) {
			Ref<EditorSyntaxHighlighter> highlighter = syntax_highlighters[i]->_create();
			if (highlighter.is_null()) {
				continue;
			}
			teb->add_syntax_highlighter(highlighter);

			if (highlighter_set) {
				continue;
			}

			PackedStringArray languages = highlighter->_get_supported_languages();
			// If script try language, else use extension.
			if (scr.is_valid()) {
				if (languages.has(scr->get_language()->get_name())) {
					teb->set_syntax_highlighter(highlighter);
					highlighter_set = true;
				}
				continue;
			}

			// Shader resources always default to the shader highlighter, regardless of their path.
			if (is_shader_editor) {
				if (languages.has("gdshader")) {
					teb->set_syntax_highlighter(highlighter);
					highlighter_set = true;
				}
				continue;
			}

			if (languages.has(p_resource->get_path().get_extension())) {
				teb->set_syntax_highlighter(highlighter);
				highlighter_set = true;
			}
		}

		teb->set_tooltip_request_func(callable_mp(this, &DocumentEditorContainer::_get_debug_tooltip));

		teb->connect("request_help", callable_mp(this, &DocumentEditorContainer::_help_search));
		teb->connect("request_open_script_at_line", callable_mp(this, &DocumentEditorContainer::_goto_script_line));
		teb->connect("go_to_help", callable_mp(this, &DocumentEditorContainer::_help_class_goto));
		teb->connect("_request_save_new_history", callable_mp(this, &DocumentEditorContainer::_save_new_history).bind(teb));
		teb->connect("_request_save_previous_state", callable_mp(this, &DocumentEditorContainer::_save_previous_state).bind(teb));
		teb->connect("go_to_method", callable_mp(this, &DocumentEditorContainer::script_goto_method));

#ifndef DISABLE_DEPRECATED
		teb->connect("search_in_files_requested", callable_mp(FindInFiles::get_singleton(), &FindInFiles::open_dock).bind("", false));
		teb->connect("replace_in_files_requested", callable_mp(FindInFiles::get_singleton(), &FindInFiles::open_dock).bind("", true));
#endif

		if (script_editor_cache->has_section(p_resource->get_path())) {
			teb->set_edit_state(script_editor_cache->get_value(p_resource->get_path(), "state"), p_grab_focus);
			if (ScriptTextEditor *ste = Object::cast_to<ScriptTextEditor>(teb)) {
				ste->store_previous_state();
			}
		}

		if (CodeTextEditor *cte = teb->get_code_editor()) {
			cte->set_zoom_factor(zoom_factor);
			cte->connect("zoomed", callable_mp(this, &DocumentEditorContainer::_set_script_zoom_factor));
			cte->connect(SceneStringName(visibility_changed), callable_mp(this, &DocumentEditorContainer::_update_code_editor_zoom_factor).bind(cte));
		}
	}

	sort_document_editors();
	_save_layout();

	//test for modification, maybe the script was not edited but was loaded

	_test_script_times_on_disk(p_resource);
	_update_modified_scripts_for_external_editor(p_resource);

	if (TextEditorBase *teb = Object::cast_to<TextEditorBase>(seb)) {
		ScriptEditorNavigationMarker::get_singleton()->locate_begin();
		if (p_line >= 0) {
			teb->goto_line_and_center_if_necessary(p_line, p_col);
		} else {
			teb->trigger_history_save_on_navigate();
		}
		ScriptEditorNavigationMarker::get_singleton()->locate_end();
	}

	ScriptEditor::get_singleton()->notify_script_changed(p_resource);
	return true;
}

void DocumentEditorContainer::reload_open_files() {
	_test_script_times_on_disk();
	_update_modified_scripts_for_external_editor();
}

Control *DocumentEditorContainer::get_active_editor() const {
	return tab_container->get_current_tab_control();
}

Vector<Control *> DocumentEditorContainer::get_all_editors() const {
	Vector<Control *> editors;
	editors.reserve(tab_container->get_tab_count());
	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		editors.push_back(tab_container->get_tab_control(i));
	}
	return editors;
}

void DocumentEditorContainer::focus_active_editor() {
	ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(get_active_editor());
	EditorHelp *eh = Object::cast_to<EditorHelp>(get_active_editor());
	if (seb && seb->get_base_editor()) {
		seb->get_base_editor()->grab_focus();
	} else if (eh) {
		eh->set_focused();
	}
}

PackedStringArray DocumentEditorContainer::get_unsaved_scripts() const {
	PackedStringArray unsaved_list;

	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i));
		if (seb && seb->is_unsaved()) {
			unsaved_list.append(seb->get_document_name());
		}
	}
	return unsaved_list;
}

PackedStringArray DocumentEditorContainer::get_unsaved_files() const {
	PackedStringArray unsaved_list;

	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i));
		if (seb && seb->is_unsaved()) {
			unsaved_list.append(seb->get_edited_resource()->get_path());
		}
	}
	return unsaved_list;
}

void DocumentEditorContainer::save_current_script() {
	ScriptEditorBase *current = _get_current_editor();
	if (!current || !current->is_unsaved() || _test_script_times_on_disk()) {
		return;
	}

	_auto_format_text(current);

	Ref<Resource> resource = current->get_edited_resource();
	Ref<TextFile> text_file = resource;
	Ref<Script> scr = resource;

	if (text_file.is_valid()) {
		current->apply_code();
		_save_text_file(text_file, text_file->get_path());
		return;
	}

	if (scr.is_valid()) {
		clear_docs_from_script(scr);
	}

	EditorNode::get_singleton()->save_resource(resource);

	if (scr.is_valid()) {
		update_docs_from_script(scr);
	}
}

void DocumentEditorContainer::save_all_scripts() {
	HashSet<String> scenes_to_save;

	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i));
		if (!seb) {
			continue;
		}

		_auto_format_text(seb);

		if (!seb->is_unsaved()) {
			continue;
		}

		Ref<Resource> edited_res = seb->get_edited_resource();
		if (edited_res.is_valid()) {
			seb->apply_code();
		}

		Ref<Script> scr = edited_res;

		if (scr.is_valid()) {
			clear_docs_from_script(scr);
		}

		if (!edited_res->is_built_in()) {
			Ref<TextFile> text_file = edited_res;
			if (text_file.is_valid()) {
				_save_text_file(text_file, text_file->get_path());
				continue;
			}

			// External script, save it.
			EditorNode::get_singleton()->save_resource(edited_res);
		} else {
			// For built-in scripts, save their scenes instead.
			const String scene_path = edited_res->get_path().get_slice("::", 0);
			if (!scene_path.is_empty() && !scenes_to_save.has(scene_path)) {
				scenes_to_save.insert(scene_path);
			}
		}

		if (scr.is_valid()) {
			update_docs_from_script(scr);
		}
	}

	if (!scenes_to_save.is_empty()) {
		EditorNode::get_singleton()->save_scene_list(scenes_to_save);
	}

	_update_filenames();
}

void DocumentEditorContainer::update_script_times() {
	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		if (ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i))) {
			seb->edited_file_data.last_modified_time = FileAccess::get_modified_time(seb->edited_file_data.path);
		}
	}
}

void DocumentEditorContainer::apply_scripts() const {
	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i));
		if (!seb) {
			continue;
		}

		_auto_format_text(seb);
		if (TextEditorBase *teb = Object::cast_to<TextEditorBase>(seb)) {
			teb->insert_final_newline();
		}
		seb->apply_code();
	}
}

void DocumentEditorContainer::reload_scripts(bool p_refresh_only) {
	// Call deferred to make sure it runs on the main thread.
	if (!Thread::is_main_thread()) {
		callable_mp(this, &DocumentEditorContainer::_reload_scripts).call_deferred(p_refresh_only);
		return;
	}
	_reload_scripts(p_refresh_only);
}

void DocumentEditorContainer::_reload_scripts(bool p_refresh_only) {
	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i));
		if (!seb) {
			continue;
		}

		Ref<Resource> edited_res = seb->get_edited_resource();

		if (edited_res->is_built_in()) {
			continue; // Internal script, who cares.
		}

		if (p_refresh_only) {
			// Make sure the modified time is correct.
			seb->edited_file_data.last_modified_time = FileAccess::get_modified_time(edited_res->get_path());
		} else {
			uint64_t last_date = seb->edited_file_data.last_modified_time;
			uint64_t date = FileAccess::get_modified_time(edited_res->get_path());

			if (last_date == date) {
				continue;
			}
			seb->edited_file_data.last_modified_time = date;

			Ref<Script> scr = edited_res;
			if (scr.is_valid()) {
				Ref<Script> rel_scr = ResourceLoader::load(scr->get_path(), scr->get_class(), ResourceFormatLoader::CACHE_MODE_IGNORE);
				ERR_CONTINUE(rel_scr.is_null());
				scr->set_source_code(rel_scr->get_source_code());
				scr->reload(true);

				update_docs_from_script(scr);
			}

			Ref<JSON> json = edited_res;
			if (json.is_valid()) {
				Ref<JSON> rel_json = ResourceLoader::load(json->get_path(), json->get_class(), ResourceFormatLoader::CACHE_MODE_IGNORE);
				ERR_CONTINUE(rel_json.is_null());
				json->parse(rel_json->get_parsed_text(), true);
			}

			Ref<TextFile> text_file = edited_res;
			if (text_file.is_valid()) {
				text_file->reload_from_file();
			}

			ShaderTextEditor *ste = Object::cast_to<ShaderTextEditor>(seb);
			if (ste) {
				Ref<Shader> shader = edited_res;
				Ref<ShaderInclude> shader_inc = edited_res;
				String new_code;
				if (shader.is_valid()) {
					Ref<Shader> rel_sh = ResourceLoader::load(shader->get_path(), shader->get_class(), ResourceFormatLoader::CACHE_MODE_IGNORE);
					ERR_CONTINUE(rel_sh.is_null());
					new_code = rel_sh->get_code();
				} else if (shader_inc.is_valid()) {
					Ref<ShaderInclude> rel_sh_inc = ResourceLoader::load(shader_inc->get_path(), shader_inc->get_class(), ResourceFormatLoader::CACHE_MODE_IGNORE);
					ERR_CONTINUE(rel_sh_inc.is_null());
					new_code = rel_sh_inc->get_code();
				}
				ste->set_code_block_changed(new_code);
			}
		}

		if (TextEditorBase *teb = Object::cast_to<TextEditorBase>(seb)) {
			Dictionary state = teb->get_edit_state();
			teb->reload_text();
			teb->set_edit_state(state);
		}
	}

	disk_changed->hide();
}

void DocumentEditorContainer::_auto_format_text(ScriptEditorBase *p_seb) const {
	if (TextEditorBase *teb = Object::cast_to<TextEditorBase>(p_seb)) {
		if (trim_trailing_whitespace_on_save) {
			teb->trim_trailing_whitespace();
		}
		if (trim_final_newlines_on_save) {
			teb->trim_final_newlines();
		}
		if (convert_indent_on_save) {
			teb->convert_indent();
		}
	}
}

void DocumentEditorContainer::open_script_create_dialog(const String &p_base_name, const String &p_base_path) {
	_menu_option(FILE_MENU_NEW_SCRIPT);
	script_create_dialog->config(p_base_name, p_base_path);
}

void DocumentEditorContainer::open_text_file_create_dialog(const String &p_base_path, const String &p_base_name) {
	_menu_option(FILE_MENU_NEW_TEXTFILE);
	file_dialog->set_current_dir(p_base_path);
	file_dialog->set_current_file(p_base_name);
}

Ref<Resource> DocumentEditorContainer::open_file(const String &p_file) {
	if (_get_recognized_extensions().find(p_file.get_extension())) {
		Ref<Resource> scr = ResourceLoader::load(p_file);
		if (scr.is_null()) {
			EditorNode::get_singleton()->show_warning(TTR("Could not load file at:") + "\n\n" + p_file, TTR("Error!"));
			return Ref<Resource>();
		}

		edit(scr);
		return scr;
	}

	Error error;
	Ref<TextFile> text_file = _load_text_file(p_file, &error);
	if (error != OK) {
		EditorNode::get_singleton()->show_warning(TTR("Could not load file at:") + "\n\n" + p_file, TTR("Error!"));
		return Ref<Resource>();
	}

	if (text_file.is_valid()) {
		edit(text_file);
		return text_file;
	}
	return Ref<Resource>();
}

bool DocumentEditorContainer::can_open_file(const String &p_file) const {
	if (p_file.is_empty() || !FileAccess::exists(p_file)) {
		return false;
	}

	const String &file_type = ResourceLoader::get_resource_type(p_file);
	if (handled_resource_types.has(file_type)) {
		return true;
	}

	if (is_main_editor && textfile_extensions.has(p_file.get_extension())) {
		Error err;
		Ref<TextFile> text_file = _load_text_file(p_file, &err);
		if (text_file.is_valid() && err == OK) {
			return true;
		}
	}
	return false;
}

Error DocumentEditorContainer::close_file(const String &p_file) {
	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i));
		if (seb && seb->get_edited_resource()->get_path() == p_file) {
			if (seb->is_unsaved()) {
				seb->get_edited_resource()->reload_from_file();
			}
			_close_tab(i, false);
			return OK;
		}
	}
	return ERR_FILE_NOT_FOUND;
}

void DocumentEditorContainer::_add_callback(Object *p_obj, const String &p_function, const PackedStringArray &p_args) {
	ERR_FAIL_NULL(p_obj);
	Ref<Script> scr = p_obj->get_script();
	ERR_FAIL_COND(scr.is_null());

	if (!scr->get_language()->can_make_function()) {
		return;
	}

	EditorNode::get_singleton()->push_item(scr.ptr());

	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		ScriptTextEditor *ste = Object::cast_to<ScriptTextEditor>(tab_container->get_tab_control(i));
		if (!ste || ste->get_edited_resource() != scr) {
			continue;
		}

		ste->add_callback(p_function, p_args);

		_go_to_tab(i, true);

		// Save the current script so the changes can be picked up by an external editor.
		if (!scr.ptr()->is_built_in()) { // But only if it's not built-in script.
			save_current_script();
		} else {
			ste->apply_code();
			scr->reload(true);
		}

		break;
	}

	// Move back to the previously edited node to reselect it in the Inspector and the SignalsDock.
	// We assume that the previous item is the node on which the callbacks were added.
	EditorNode::get_singleton()->edit_previous_item();
}

void DocumentEditorContainer::_save_editor_state(ScriptEditorBase *p_editor) {
	if (restoring_layout) {
		return;
	}

	const String &path = p_editor->get_edited_resource()->get_path();
	if (path.is_empty()) {
		return;
	}

	if (TextEditorBase *teb = Object::cast_to<TextEditorBase>(p_editor)) {
		script_editor_cache->set_value(path, "state", teb->get_edit_state());
	}
	// This is saved later when we save the editor layout.
}

void DocumentEditorContainer::_save_layout() {
	if (restoring_layout) {
		return;
	}

	EditorNode::get_singleton()->save_editor_layout_delayed();
}

void DocumentEditorContainer::_apply_editor_settings() {
	textfile_extensions.clear();
	const Vector<String> textfile_ext = ((String)(EDITOR_GET("docks/filesystem/textfile_extensions"))).split(",", false);
	for (const String &E : textfile_ext) {
		textfile_extensions.insert(E);
	}

	trim_trailing_whitespace_on_save = EDITOR_GET("text_editor/behavior/files/trim_trailing_whitespace_on_save");
	trim_final_newlines_on_save = EDITOR_GET("text_editor/behavior/files/trim_final_newlines_on_save");
	convert_indent_on_save = EDITOR_GET("text_editor/behavior/files/convert_indent_on_save");

	document_outline->update_editor_settings();

	_update_autosave_timer();

	DocumentNameDisplayMode previous_document_display_name_mode = document_display_name_mode;
	document_display_name_mode = (DocumentNameDisplayMode)(int)EDITOR_GET("text_editor/script_list/list_script_names_as");
	if (previous_document_display_name_mode != document_display_name_mode) {
		_update_filenames();
	}

	DocumentSortMode previous_document_sort_by_mode = document_sort_by_mode;
	bool previous_document_sort_group_help_pages = document_sort_group_help_pages;
	document_sort_by_mode = (DocumentSortMode)(int)EDITOR_GET("text_editor/script_list/sort_scripts_by");
	document_sort_group_help_pages = EDITOR_GET("text_editor/script_list/group_help_pages");
	if (document_sort_by_mode != previous_document_sort_by_mode || document_sort_group_help_pages != previous_document_sort_group_help_pages) {
		sort_document_editors();
	}

	bool previous_highlight_scene_scripts = highlight_scene_scripts;
	highlight_scene_scripts = EDITOR_GET("text_editor/script_list/highlight_scene_scripts");
	if (highlight_scene_scripts && !previous_highlight_scene_scripts) {
		_connect_to_scene();
	}

	document_list->update_editor_settings();

	ScriptServer::set_reload_scripts_on_save(EDITOR_GET("text_editor/behavior/files/auto_reload_and_parse_scripts_on_save"));

	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		if (TextEditorBase *teb = Object::cast_to<TextEditorBase>(tab_container->get_tab_control(i))) {
			teb->update_settings();
		}
	}
}

void DocumentEditorContainer::_update_filenames() {
	if (restoring_layout) {
		return;
	}

	// Disambiguate filenames.
	const int num_open_editors = tab_container->get_tab_count();

	PackedStringArray disambiguated_names;
	disambiguated_names.reserve(num_open_editors);
	PackedStringArray full_paths;
	full_paths.reserve(num_open_editors);

	LocalVector<bool> unsaved;
	unsaved.reserve(num_open_editors);

	for (int i = 0; i < num_open_editors; i++) {
		Control *editor = tab_container->get_tab_control(i);
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(editor);
		EditorHelp *eh = Object::cast_to<EditorHelp>(editor);
		if (seb) {
			unsaved.push_back(seb->is_unsaved());

			const String &path = seb->get_edited_resource()->get_path();
			const String &name = seb->get_document_name();
			String display_name;

			switch (document_display_name_mode) {
				case DISPLAY_NAME: {
					display_name = name;
				} break;
				case DISPLAY_DIR_AND_NAME: {
					if (!path.get_base_dir().get_file().is_empty()) {
						display_name = path.get_base_dir().get_file().path_join(name);
					} else {
						display_name = name;
					}
				} break;
				case DISPLAY_FULL_PATH: {
					display_name = path;
				} break;
			}
			full_paths.push_back(path);
			disambiguated_names.push_back(display_name);
		}
		if (eh) {
			const String name = eh->get_class().is_empty() ? TTR("Unknown Help Class") : eh->get_class().unquote();
			unsaved.push_back(false);

			full_paths.push_back(name);
			disambiguated_names.push_back(name);
		}
	}

	EditorNode::disambiguate_filenames(full_paths, disambiguated_names);

	for (int i = 0; i < disambiguated_names.size(); i++) {
		String name = disambiguated_names[i];
		if (unsaved[i]) {
			name += "(*)";
		}
		tab_container->set_tab_title(i, name);
		tab_container->get_tab_control(i)->set_name(name);
	}

	document_list->update_list();
	_update_document_name_button();
}

void DocumentEditorContainer::_files_moved(const String &p_old_file, const String &p_new_file) {
	if (!script_editor_cache->has_section(p_old_file)) {
		return;
	}

	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i));
		if (seb && seb->edited_file_data.path == p_old_file) {
			seb->edited_file_data.path = p_new_file;
			break;
		}
	}

	Variant state = script_editor_cache->get_value(p_old_file, "state");
	script_editor_cache->erase_section(p_old_file);
	script_editor_cache->set_value(p_new_file, "state", state);

	// If Script, update breakpoints with debugger.
	Array breakpoints = _get_cached_breakpoints_for_script(p_new_file);
	for (int breakpoint : breakpoints) {
		int line = (int)breakpoint + 1;
		EditorDebuggerNode::get_singleton()->set_breakpoint(p_old_file, line, false);
		if (!p_new_file.begins_with("local://") && ResourceLoader::exists(p_new_file, "Script")) {
			EditorDebuggerNode::get_singleton()->set_breakpoint(p_new_file, line, true);
		}
	}
	// This is saved later when we save the editor layout.
}

void DocumentEditorContainer::_file_removed(const String &p_removed_file) {
	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i));
		if (seb && seb->edited_file_data.path == p_removed_file) {
			// The script is deleted with no undo, so just close the tab.
			_close_tab(i, false);
		}
	}

	// Check closed.
	if (script_editor_cache->has_section(p_removed_file)) {
		Array breakpoints = _get_cached_breakpoints_for_script(p_removed_file);
		for (int breakpoint : breakpoints) {
			EditorDebuggerNode::get_singleton()->set_breakpoint(p_removed_file, (int)breakpoint + 1, false);
		}
		script_editor_cache->erase_section(p_removed_file);
	}
}

void DocumentEditorContainer::_update_find_replace_bar() {
	if (TextEditorBase *teb = Object::cast_to<TextEditorBase>(_get_current_editor())) {
		teb->set_find_replace_bar(find_replace_bar);
	} else {
		find_replace_bar->set_text_edit(nullptr);
		find_replace_bar->hide();
	}
}

void DocumentEditorContainer::_autosave_scripts() {
	save_all_scripts();
}

void DocumentEditorContainer::_update_autosave_timer() {
	if (!autosave_timer->is_inside_tree()) {
		return;
	}

	float autosave_time = EDITOR_GET("text_editor/behavior/files/autosave_interval_secs");
	if (autosave_time > 0) {
		autosave_timer->set_wait_time(autosave_time);
		autosave_timer->start();
	} else {
		autosave_timer->stop();
	}
}

void DocumentEditorContainer::_split_dragged(float) {
	_save_layout();
}

void DocumentEditorContainer::input(const Ref<InputEvent> &p_event) {
	// This feature can be disabled to avoid interfering with other uses of the additional
	// mouse buttons, such as push-to-talk in a VoIP program.
	if (EDITOR_GET("interface/editor/input/mouse_extra_buttons_navigate_history")) {
		const Ref<InputEventMouseButton> mb = p_event;

		// Navigate the script history using additional mouse buttons present on some mice.
		// This must be hardcoded as the editor shortcuts dialog doesn't allow assigning
		// more than one shortcut per action.
		Control *focus_owner = get_viewport()->gui_get_focus_owner();
		if (focus_owner && (this == focus_owner || is_ancestor_of(focus_owner))) {
			if (mb.is_valid() && mb->is_pressed() && is_visible_in_tree()) {
				if (mb->get_button_index() == MouseButton::MB_XBUTTON1) {
					_history_back();
				}

				if (mb->get_button_index() == MouseButton::MB_XBUTTON2) {
					_history_forward();
				}
			}
		}
	}
}

void DocumentEditorContainer::shortcut_input(const Ref<InputEvent> &p_event) {
	ERR_FAIL_COND(p_event.is_null());

	if (!is_visible_in_tree() || !p_event->is_pressed()) {
		return;
	}

	Control *focus_owner = get_viewport()->gui_get_focus_owner();
	if (!(focus_owner && (this == focus_owner || is_ancestor_of(focus_owner)))) {
		return;
	}

	if (ED_IS_SHORTCUT("script_editor/next_script", p_event)) {
		document_list->goto_next_document();
		accept_event();
	}
	if (ED_IS_SHORTCUT("script_editor/prev_script", p_event)) {
		document_list->goto_next_document(true);
		accept_event();
	}

	static const HashMap<String, int> shortcut_mappings = {
		{ "script_editor/close_other_tabs", FILE_MENU_CLOSE_OTHER_TABS },
		{ "script_editor/close_tabs_below", FILE_MENU_CLOSE_TABS_BELOW },
		{ "script_editor/close_docs", FILE_MENU_CLOSE_DOCS },
		{ "script_editor/copy_path", FILE_MENU_COPY_PATH },
		{ "script_editor/copy_uid", FILE_MENU_COPY_UID },
		{ "script_editor/show_in_file_system", FILE_MENU_SHOW_IN_FILE_SYSTEM },
		{ "script_editor/move_document_up", FILE_MENU_MOVE_UP },
		{ "script_editor/move_document_down", FILE_MENU_MOVE_DOWN },
		{ "script_editor/sort_documents", FILE_MENU_SORT },
	};

	for (const KeyValue<String, int> &E : shortcut_mappings) {
		if (ED_IS_SHORTCUT(E.key, p_event)) {
			_menu_option(E.value);
			accept_event();
			break;
		}
	}

	if (p_event->is_echo()) {
		return;
	}

	const Callable custom_callback = EditorContextMenuPluginManager::get_singleton()->match_custom_shortcut(EditorContextMenuPlugin::CONTEXT_SLOT_SCRIPT_EDITOR, p_event);
	if (custom_callback.is_valid()) {
		EditorContextMenuPlugin::OptionsData context_data = DocumentEditorContainer::get_context_data(tab_container->get_current_tab_control());
#ifndef DISABLE_DEPRECATED
		if (p_event->get_meta("_legacy_shortcut", false)) {
			EditorContextMenuPluginManager::get_singleton()->invoke_callback(custom_callback, context_data["selected_resource"]);
			accept_event();
			return;
		}
#endif
		EditorContextMenuPluginManager::get_singleton()->invoke_callback(custom_callback, context_data);
		accept_event();
	}
}

void DocumentEditorContainer::_prepare_file_menu() {
	file_menu_popup->set_item_disabled(file_menu_popup->get_item_index(FILE_MENU_REOPEN_CLOSED), previous_scripts.is_empty());

	ScriptEditorBase *seb = _get_current_editor();
	const Ref<Resource> res = seb ? seb->get_edited_resource() : Ref<Resource>();
	if (res.is_valid()) {
		file_menu_popup->set_item_disabled(file_menu_popup->get_item_index(FILE_MENU_SAVE), res.is_null());
		file_menu_popup->set_item_disabled(file_menu_popup->get_item_index(FILE_MENU_SAVE_AS), res.is_null());
	}
	file_menu_popup->set_item_disabled(file_menu_popup->get_item_index(FILE_MENU_SAVE_ALL), !_has_script_tab());
	file_menu_popup->set_item_disabled(file_menu_popup->get_item_index(FILE_MENU_CLOSE), tab_container->get_tab_count() < 1);
	file_menu_popup->set_item_disabled(file_menu_popup->get_item_index(FILE_MENU_CLOSE_ALL), tab_container->get_tab_count() < 1);
	const Ref<Script> script = res;
	file_menu_popup->set_item_disabled(file_menu_popup->get_item_index(FILE_MENU_SOFT_RELOAD_TOOL), script.is_null() || !script->is_tool());
	file_menu_popup->set_item_disabled(file_menu_popup->get_item_index(FILE_MENU_RUN), script.is_null());
}

void DocumentEditorContainer::_file_menu_closed() {
	PopupMenu *menu = file_menu_popup;
	for (int i = 0; i < menu->get_item_count(); i++) {
		menu->set_item_disabled(i, false);
	}
}

struct SortItemData {
	String sort_key;
	int category = 0;
	int index = 0;
	Node *editor = nullptr;

	bool operator<(const SortItemData &id) const {
		if (category == id.category) {
			if (sort_key == id.sort_key) {
				return index < id.index;
			} else {
				return sort_key.filenocasecmp_to(id.sort_key) < 0;
			}
		} else {
			return category < id.category;
		}
	}
};

void DocumentEditorContainer::sort_document_editors() {
	if (restoring_layout) {
		return;
	}
	if (document_sort_by_mode == SORT_BY_NONE && !document_sort_group_help_pages) {
		return;
	}
	const int num_open_editors = tab_container->get_tab_count();

	LocalVector<SortItemData> sort_items;
	sort_items.reserve(num_open_editors);

	for (int i = 0; i < num_open_editors; i++) {
		Control *editor = tab_container->get_tab_control(i);
		SortItemData item;
		item.index = i;
		item.editor = editor;

		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(editor);
		EditorHelp *eh = Object::cast_to<EditorHelp>(editor);
		if (seb) {
			item.category = 0;

			switch (document_sort_by_mode) {
				case SORT_BY_NAME: {
					const String &name = seb->get_document_name();
					item.sort_key = name.to_lower();
				} break;
				case SORT_BY_PATH: {
					const String &path = seb->get_edited_resource()->get_path();
					item.sort_key = path;
				} break;
				default:
					break;
			}
		}
		if (eh) {
			const String name = eh->get_class().is_empty() ? TTR("Unknown Help Class") : eh->get_class().unquote();

			item.category = document_sort_group_help_pages ? 1 : 0;
			item.sort_key = name.to_lower();
		}
		sort_items.push_back(item);
	}

	sort_items.sort();

	for (int i = 0; i < (int)sort_items.size(); i++) {
		tab_container->move_child(sort_items[i].editor, i);
	}

	document_list->update_list();
}

void DocumentEditorContainer::set_window_layout(Ref<ConfigFile> p_layout) {
	if (!p_layout->has_section_key(config_section, "open_scripts") && !p_layout->has_section_key(config_section, "open_help")) {
		return;
	}

	Array scripts = p_layout->get_value(config_section, "open_scripts");
	Array helps;
	if (p_layout->has_section_key(config_section, "open_help")) {
		helps = p_layout->get_value(config_section, "open_help");
	}

	restoring_layout = true;

	HashSet<String> loaded_scripts;
	List<String> extensions = _get_recognized_extensions();

	ScriptEditorNavigationMarker::get_singleton()->init_begin();

	_set_script_zoom_factor(p_layout->get_value(config_section, "zoom_factor", 1.0f));

	for (const Variant &v : scripts) {
		String path = v;

		Dictionary script_info = v;
		if (!script_info.is_empty()) {
			path = script_info["path"];
		}

		if (!_script_exists(path)) {
			if (script_editor_cache->has_section(path)) {
				script_editor_cache->erase_section(path);
			}
			continue;
		} else if (!path.is_resource_file() && !EditorNode::get_singleton()->is_scene_open(path.get_slice("::", 0))) {
			continue;
		}
		loaded_scripts.insert(path);

		bool is_script = false;
		if (path.is_resource_file()) {
			is_script = extensions.find(path.get_extension());
		} else {
			Ref<Script> scr = ResourceCache::get_ref(path);
			if (scr.is_valid()) {
				is_script = true;
			} else {
				continue;
			}
		}

		if (is_script) {
			Ref<Resource> scr = ResourceLoader::load(path);
			if (scr.is_null()) {
				continue;
			}
			if (!edit(scr, false)) {
				continue;
			}
		} else {
			Error error;
			Ref<TextFile> text_file = _load_text_file(path, &error);
			if (error != OK || text_file.is_null()) {
				continue;
			}
			if (!edit(text_file, false)) {
				continue;
			}
		}

		if (!script_info.is_empty()) {
			if (TextEditorBase *teb = Object::cast_to<TextEditorBase>(tab_container->get_tab_control(tab_container->get_tab_count() - 1))) {
				teb->set_edit_state(script_info["state"]);
			}
		}
	}

	for (int i = 0; i < helps.size(); i++) {
		String path = helps[i];
		if (path.is_empty()) { // invalid, skip
			continue;
		}
		_help_class_open(path);
	}

	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		tab_container->get_tab_control(i)->set_meta("__editor_pass", Variant());
	}

	if (p_layout->has_section_key(config_section, "script_split_offset")) {
		script_split->set_split_offset(p_layout->get_value(config_section, "script_split_offset"));
	}

	if (p_layout->has_section_key(config_section, "list_split_offset")) {
		list_split->set_split_offset(p_layout->get_value(config_section, "list_split_offset"));
	}

	// Remove any deleted editors that have been removed between launches.
	// and if a Script, register breakpoints with the debugger.
	Vector<String> cached_editors = script_editor_cache->get_sections();
	for (const String &E : cached_editors) {
		if (loaded_scripts.has(E)) {
			continue;
		}

		if (!_script_exists(E)) {
			script_editor_cache->erase_section(E);
			continue;
		}

		Array breakpoints = _get_cached_breakpoints_for_script(E);
		for (int breakpoint : breakpoints) {
			EditorDebuggerNode::get_singleton()->set_breakpoint(E, (int)breakpoint + 1, true);
		}
	}

	restoring_layout = false;

	_update_filenames();
	sort_document_editors();
	ScriptEditorNavigationMarker::get_singleton()->init_end();

	bool selected_saved_history = false;
	if (p_layout->has_section_key(config_section, "selected_script")) {
		String selected_script = p_layout->get_value(config_section, "selected_script");
		// If the selected script is not in the list of open scripts, select nothing.
		for (int i = 0; i < tab_container->get_tab_count() && !selected_script.is_empty(); i++) {
			ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i));
			if (seb && seb->get_edited_resource()->get_path() == selected_script) {
				_go_to_tab(i, true);
				selected_saved_history = true;
				break;
			}
		}
	}
	ensure_select_current();

	if (!selected_saved_history && tab_container->get_child_count() > 0) {
		ScriptEditorNavigationMarker::get_singleton()->locate_begin();
		Control *tselected = tab_container->get_current_tab_control();
		TextEditorBase *teb = Object::cast_to<TextEditorBase>(tselected);
		if (teb && teb->get_code_editor()) {
			teb->get_code_editor()->trigger_history_save_on_navigate();
		}

		EditorHelp *eh = Object::cast_to<EditorHelp>(tselected);
		if (eh) {
			eh->trigger_history_save_on_navigate();
		}
		ScriptEditorNavigationMarker::get_singleton()->locate_end();
	}
}

void DocumentEditorContainer::get_window_layout(Ref<ConfigFile> p_layout) {
	Array scripts;
	Array helps;
	String selected_script;
	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		if (ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i))) {
			const String path = seb->get_edited_resource()->get_path();
			if (path.is_empty()) {
				continue;
			}

			if (tab_container->get_current_tab_control() == tab_container->get_tab_control(i)) {
				selected_script = path;
			}

			_save_editor_state(seb);
			scripts.push_back(path);
		}

		if (EditorHelp *eh = Object::cast_to<EditorHelp>(tab_container->get_tab_control(i))) {
			helps.push_back(eh->get_class());
		}
	}

	p_layout->set_value(config_section, "open_scripts", scripts);
	p_layout->set_value(config_section, "selected_script", selected_script);
	p_layout->set_value(config_section, "open_help", helps);
	p_layout->set_value(config_section, "script_split_offset", script_split->get_split_offset());
	p_layout->set_value(config_section, "list_split_offset", list_split->get_split_offset());
	p_layout->set_value(config_section, "zoom_factor", zoom_factor);

	// Save the cache.
	script_editor_cache->save(EditorPaths::get_singleton()->get_project_settings_dir().path_join(cache_path));
}

void DocumentEditorContainer::_help_class_open(const String &p_class) {
	if (p_class.is_empty()) {
		return;
	}

	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		EditorHelp *eh = Object::cast_to<EditorHelp>(tab_container->get_tab_control(i));

		if (eh && eh->get_class() == p_class) {
			_go_to_tab(i, true);
			return;
		}
	}

	EditorHelp *eh = memnew(EditorHelp);

	eh->connect("go_to_help", callable_mp(this, &DocumentEditorContainer::_help_class_goto));
	eh->connect("_request_save_new_history", callable_mp(this, &DocumentEditorContainer::_save_new_history).bind(eh));

	// Go to the class first, so it has a class name when switching to it.
	ScriptEditorNavigationMarker::get_singleton()->locate_begin();
	eh->go_to_class(p_class);
	ScriptEditorNavigationMarker::get_singleton()->locate_end();

	tab_container->add_child(eh);
	_update_filenames();
	_go_to_tab(tab_container->get_tab_count() - 1);
	sort_document_editors();
	_add_recent_script(p_class);
	_save_layout();
}

void DocumentEditorContainer::_help_class_goto(const String &p_desc) {
	const String cname = p_desc.get_slicec(':', 1);

	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		EditorHelp *eh = Object::cast_to<EditorHelp>(tab_container->get_tab_control(i));

		if (eh && eh->get_class() == cname) {
			ScriptEditorNavigationMarker::get_singleton()->locate_begin();
			eh->go_to_help(p_desc);
			ScriptEditorNavigationMarker::get_singleton()->locate_end();
			_go_to_tab(i);
			return;
		}
	}

	EditorHelp *eh = memnew(EditorHelp);

	eh->connect("go_to_help", callable_mp(this, &DocumentEditorContainer::_help_class_goto));
	eh->connect("_request_save_new_history", callable_mp(this, &DocumentEditorContainer::_save_new_history).bind(eh));

	ScriptEditorNavigationMarker::get_singleton()->locate_begin();
	eh->go_to_help(p_desc);
	ScriptEditorNavigationMarker::get_singleton()->locate_end();

	tab_container->add_child(eh);
	_update_filenames();
	_go_to_tab(tab_container->get_tab_count() - 1);
	sort_document_editors();
	_add_recent_script(eh->get_class());
	_save_layout();
}

void DocumentEditorContainer::update_doc(const String &p_name) {
	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		EditorHelp *eh = Object::cast_to<EditorHelp>(tab_container->get_tab_control(i));
		if (eh && eh->get_class() == p_name) {
			eh->update_doc();
			return;
		}
	}
}

void DocumentEditorContainer::clear_docs_from_script(const Ref<Script> &p_script) {
	ERR_FAIL_COND(p_script.is_null());

	for (const DocData::ClassDoc &cd : p_script->get_documentation()) {
		if (EditorHelp::get_doc_data()->has_doc(cd.name)) {
			EditorHelp::get_doc_data()->remove_doc(cd.name);
		}
	}
}

void DocumentEditorContainer::update_docs_from_script(const Ref<Script> &p_script) {
	ERR_FAIL_COND(p_script.is_null());

	for (const DocData::ClassDoc &cd : p_script->get_documentation()) {
		EditorHelp::get_doc_data()->add_doc(cd);
		update_doc(cd.name);
	}
}

void ScriptEditor::rename_symbol(const String &p_symbol, const EditorLanguage::LookupResult &p_lookup) {
	FindInFiles::get_singleton()->get_container()->create_rename_control(p_symbol, p_lookup);
	EditorDockManager::get_singleton()->focus_dock(FindInFiles::get_singleton()->get_container());

	LineEdit *name_edit = FindInFiles::get_singleton()->get_container()->get_search_control()->get_rename_line_edit();
	callable_mp((Control *)name_edit, &Control::grab_focus).call_deferred(false);
	callable_mp(name_edit, &LineEdit::select_all).call_deferred();
}

void DocumentEditorContainer::_set_menu_type_compact(bool p_compact_mode) {
	// Delete previous menu bar and button.
	if (menu_bar) {
		for (PopupMenu *menu : all_popup_menus) {
			if (menu->get_parent() == menu_bar) {
				menu_bar->remove_child(menu);
			}
		}
		memdelete(menu_bar);
		menu_bar = nullptr;
	}
	if (menu_button) {
		PopupMenu *popup = menu_button->get_popup();
		popup->clear(false);
		for (PopupMenu *menu : all_popup_menus) {
			if (menu->get_parent() == popup) {
				popup->remove_child(menu);
			}
		}
		memdelete(menu_button);
		menu_button = nullptr;
	}

	// Create new menu bar or button.
	if (p_compact_mode) {
		menu_button = memnew(MenuButton);
		menu_button->set_text(TTRC("Menu"));
		menu_button->set_theme_type_variation("FlatMenuButton");
		menu_button->set_focus_mode(Control::FOCUS_NONE);
		if (is_inside_tree()) {
			menu_button->set_button_icon(get_editor_theme_icon(SNAME("TripleBar")));
		}
		menu_button->set_shortcut_context(this);
		menu_button->set_switch_on_hover(true);
		menu_button->get_popup()->connect(SceneStringName(id_pressed), callable_mp(this, &DocumentEditorContainer::_menu_option));

		menu_hb->add_child(menu_button);
		menu_hb->move_child(menu_button, 2); // Move after separator, before document name.
	} else {
		menu_bar = memnew(MenuBar);
		menu_bar->set_shortcut_context(this);
		menu_bar->set_prefer_global_menu(false);
		menu_bar->set_switch_on_hover(true);
		menu_bar->set_v_size_flags(Control::SIZE_SHRINK_CENTER);
		menu_bar->set_theme_type_variation("MainMenuBar");

		menu_hb->add_child(menu_bar);
		menu_hb->move_child(menu_bar, 2); // Move after separator, before document name.
	}

	site_search->set_visible(!p_compact_mode);
	if (help_search) {
		help_search->set_visible(!p_compact_mode);
	}

	_update_selected_editor_menu();
}

void DocumentEditorContainer::_update_selected_editor_menu() {
	Vector<PopupMenu *> menus = { file_menu_popup };

	search_menu_popup->clear();
	bool is_ed_help = Object::cast_to<EditorHelp>(tab_container->get_current_tab_control());
	if (is_ed_help) {
		search_menu_popup->add_shortcut(ED_SHORTCUT("script_editor/find", TTRC("Find..."), KeyModifierMask::CMD_OR_CTRL | Key::F), HELP_SEARCH_FIND);
		search_menu_popup->add_shortcut(ED_SHORTCUT("script_editor/find_next", TTRC("Find Next"), Key::F3), HELP_SEARCH_FIND_NEXT);
		search_menu_popup->add_shortcut(ED_SHORTCUT("script_editor/find_previous", TTRC("Find Previous"), KeyModifierMask::SHIFT | Key::F3), HELP_SEARCH_FIND_PREVIOUS);
		search_menu_popup->add_separator();
	}
	if (is_ed_help || tab_container->get_tab_count() == 0) {
		search_menu_popup->add_shortcut(ED_GET_SHORTCUT("editor/find_in_files"), SEARCH_IN_FILES);
		search_menu_popup->add_shortcut(ED_GET_SHORTCUT("editor/replace_in_files"), REPLACE_IN_FILES);
		menus.push_back(search_menu_popup);
	}

	for (ScriptEditorBase::DocumentMenuHandlerBase *handler : menu_handlers) {
		if (handler->handles(_get_current_editor())) {
			menus.append_array(handler->get_popup_menus());
			break;
		}
	}

	if (is_main_editor) {
		menus.push_back(debug_menu_popup);
	}

	if (menu_button) {
		PopupMenu *popup_btn = nullptr;
		popup_btn = menu_button->get_popup();
		popup_btn->clear(false);
		for (PopupMenu *menu : menus) {
			if (menu->get_parent()) {
				menu->get_parent()->remove_child(menu);
			}
			menu_button->get_popup()->add_submenu_node_item(menu->get_title(), menu);
		}
		menu_button->get_popup()->add_item(TTRC("Online Docs"), SEARCH_WEBSITE);
	} else if (menu_bar) {
		int children = menu_bar->get_child_count();
		for (int i = 0; i < children; i++) {
			Node *child = menu_bar->get_child(0);
			if (child->get_parent() == menu_bar) {
				menu_bar->remove_child(child);
			}
		}
		for (PopupMenu *menu : menus) {
			if (menu->get_parent()) {
				menu->get_parent()->remove_child(menu);
			}
			menu_bar->add_child(menu);
			menu_bar->set_menu_title(menu_bar->get_menu_count() - 1, menu->get_title());
		}
		menu_bar_full_size = menu_hb->get_minimum_size().x;
	}
	// Add the rest of the menus so they get cleaned up.
	for (PopupMenu *menu : all_popup_menus) {
		if (menu->get_parent() == nullptr) {
			add_child(menu);
		}
	}
	_update_online_doc();
}

void DocumentEditorContainer::_update_history_pos(int p_new_pos) {
	Node *n = tab_container->get_current_tab_control();
	history_pos = p_new_pos;
	tab_container->set_current_tab(tab_container->get_tab_idx_from_control(history[history_pos].control));

	n = history[history_pos].control;

	if (ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(n)) {
		if (TextEditorBase *teb = Object::cast_to<TextEditorBase>(n)) {
			teb->set_edit_state(history[history_pos].state);
		}
		seb->ensure_focus();

		Ref<Script> scr = seb->get_edited_resource();
		if (scr.is_valid()) {
			ScriptEditor::get_singleton()->notify_script_changed(scr);
		}

		seb->validate_script();
	}

	if (EditorHelp *eh = Object::cast_to<EditorHelp>(n)) {
		eh->set_scroll(history[history_pos].state["row"]);
		eh->set_focused();
	}

	n->set_meta("__editor_pass", ++edit_pass);
	_update_history_arrows();
}

void DocumentEditorContainer::_history_forward() {
	if (history_pos < history.size() - 1) {
		ScriptEditorNavigationMarker::get_singleton()->traverse_begin();
		_update_history_pos(history_pos + 1);
		ScriptEditorNavigationMarker::get_singleton()->traverse_end();
	}
}

void DocumentEditorContainer::_history_back() {
	if (history_pos > 0) {
		ScriptEditorNavigationMarker::get_singleton()->traverse_begin();
		_update_history_pos(history_pos - 1);
		ScriptEditorNavigationMarker::get_singleton()->traverse_end();
	}
}

void DocumentEditorContainer::_roll_back_to_pre_tab() {
	Control *tselected = tab_container->get_current_tab_control();
	if (history_pos == -1 || history[history_pos].control != tselected) {
		return;
	}

	int pos = -1;
	for (int i = history_pos - 1; i >= 0; i--) {
		if (history[i].control != tselected) {
			pos = i;
			break;
		}
	}

	if (pos == -1) {
		history_pos = -1;
		history.clear();
	} else {
		_update_history_pos(pos);
		history.resize(history_pos + 1);
	}
}

Vector<Ref<Script>> DocumentEditorContainer::get_open_scripts() const {
	Vector<Ref<Script>> out_scripts = Vector<Ref<Script>>();

	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i));
		if (!seb) {
			continue;
		}

		Ref<Script> scr = seb->get_edited_resource();
		if (scr.is_valid()) {
			out_scripts.push_back(scr);
		}
	}

	return out_scripts;
}

ScriptEditorBase *DocumentEditorContainer::get_resource_editor(const Ref<Resource> &p_res) const {
	for (int i = 0; i < tab_container->get_tab_count(); i++) {
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(tab_container->get_tab_control(i));
		if (seb && seb->get_edited_resource() == p_res) {
			return seb;
		}
	}
	return nullptr;
}

bool DocumentEditorContainer::script_goto_method(Ref<Script> p_script, const String &p_method) {
	int line = p_script->get_member_line(p_method);

	if (line == -1) {
		return false;
	}

	return edit(p_script, line, 0);
}

void DocumentEditorContainer::set_live_auto_reload_running_scripts(bool p_enabled) {
	auto_reload_running_scripts = p_enabled;
}

void DocumentEditorContainer::_calculate_script_name_button_size() {
	Ref<Font> font = script_name_button->get_theme_font(SceneStringName(font), SNAME("Button"));
	HorizontalAlignment alignment = script_name_button->get_text_alignment();
	int font_size = script_name_button->get_theme_font_size(SceneStringName(font_size), SNAME("Button"));
	String text = script_name_button->get_text();
	int jst_flags = TextServer::JUSTIFICATION_WORD_BOUND | TextServer::JUSTIFICATION_KASHIDA | TextServer::JUSTIFICATION_SKIP_LAST_LINE | TextServer::JUSTIFICATION_DO_NOT_SKIP_SINGLE_LINE;
	TextServer::Direction direction = TextServer::Direction(script_name_button->get_text_direction());
	Vector2 text_size = font->get_string_size(text, alignment, -1, font_size, jst_flags, direction, TextServer::ORIENTATION_HORIZONTAL);

	script_name_width = text_size.x + script_name_button->get_theme_stylebox(CoreStringName(normal))->get_content_margin(SIDE_LEFT) + script_name_button->get_theme_stylebox(CoreStringName(normal))->get_content_margin(SIDE_RIGHT);
	_calculate_script_name_button_ratio();
}

void DocumentEditorContainer::_calculate_script_name_button_ratio() {
	const float total_width = script_name_button_hbox->get_size().width;
	if (total_width <= 0) {
		return;
	}

	// Make the ratios a fraction bigger, to avoid unnecessary trimming.
	const float extra_ratio = 4 / total_width;

	const float script_name_ratio = MIN(1, script_name_width / total_width + extra_ratio);
	script_name_button->set_stretch_ratio(script_name_ratio);

	float ratio_left = 1 - script_name_ratio;
	script_name_button_left_spacer->set_stretch_ratio(ratio_left / 2);
	script_name_button_right_spacer->set_stretch_ratio(ratio_left / 2);
}

void DocumentEditorContainer::_update_document_name_button() {
	if (tab_container->get_current_tab() >= 0) {
		const String &name = tab_container->get_tab_title(tab_container->get_current_tab());
		script_name_button->set_text(name);
		script_name_button->show();
		_calculate_script_name_button_size();
	} else {
		script_name_button->hide();
		script_name_button->set_text(String());
	}
}

void DocumentEditorContainer::_help_search(const String &p_text) {
	ScriptEditor::get_singleton()->open_help_search_dialog(p_text);
}

void DocumentEditorContainer::register_syntax_highlighter(const Ref<EditorSyntaxHighlighter> &p_syntax_highlighter) {
	ERR_FAIL_COND(p_syntax_highlighter.is_null());

	if (!syntax_highlighters.has(p_syntax_highlighter)) {
		syntax_highlighters.push_back(p_syntax_highlighter);
	}
}

void DocumentEditorContainer::unregister_syntax_highlighter(const Ref<EditorSyntaxHighlighter> &p_syntax_highlighter) {
	ERR_FAIL_COND(p_syntax_highlighter.is_null());

	syntax_highlighters.erase(p_syntax_highlighter);
}

int DocumentEditorContainer::script_editor_func_count = 0;
CreateScriptEditorFunc DocumentEditorContainer::script_editor_funcs[DocumentEditorContainer::SCRIPT_EDITOR_FUNC_MAX];

void DocumentEditorContainer::register_create_script_editor_function(CreateScriptEditorFunc p_func) {
	ERR_FAIL_COND(script_editor_func_count == SCRIPT_EDITOR_FUNC_MAX);
	script_editor_funcs[script_editor_func_count++] = p_func;
}

void DocumentEditorContainer::_validation_updated() {
	document_list->update_list();

	document_outline->update_outline();
	document_outline->update_visibility();
}

void DocumentEditorContainer::_set_script_zoom_factor(float p_zoom_factor) {
	if (zoom_factor == p_zoom_factor) {
		return;
	}

	zoom_factor = p_zoom_factor;
}

void DocumentEditorContainer::_update_code_editor_zoom_factor(CodeTextEditor *p_code_text_editor) {
	if (p_code_text_editor && p_code_text_editor->is_visible_in_tree() && zoom_factor != p_code_text_editor->get_zoom_factor()) {
		p_code_text_editor->set_zoom_factor(zoom_factor);
	}
}

DocumentEditorContainer::DocumentEditorContainer(bool p_is_main_editor, const String &p_config_section, const String &p_cache_path) {
	is_main_editor = p_is_main_editor;
	config_section = p_config_section;
	cache_path = p_cache_path;

	script_editor_cache.instantiate();
	script_editor_cache->load(EditorPaths::get_singleton()->get_project_settings_dir().path_join(cache_path));

	VBoxContainer *main_container = memnew(VBoxContainer);
	add_child(main_container);

	menu_hb = memnew(HBoxContainer);
	main_container->add_child(menu_hb);

	script_split = memnew(HSplitContainer);
	main_container->add_child(script_split);
	script_split->set_v_size_flags(SIZE_EXPAND_FILL);
	script_split->set_drag_nested_intersections(true);

#ifdef ANDROID_ENABLED
	virtual_keyboard_spacer = memnew(Control);
	virtual_keyboard_spacer->set_h_size_flags(SIZE_EXPAND_FILL);
	main_container->add_child(virtual_keyboard_spacer);
#endif

	list_split = memnew(VSplitContainer);
	script_split->add_child(list_split);
	list_split->set_v_size_flags(SIZE_EXPAND_FILL);
	list_split->set_drag_nested_intersections(true);

	document_list = memnew(DocumentList(this));

	list_split->add_child(document_list);
	script_split->set_split_offset(200 * EDSCALE);

	document_outline = memnew(DocumentOutline(this));
	document_outline->set_custom_minimum_size(Size2(0, 90));
	document_outline->set_v_size_flags(SIZE_EXPAND_FILL);
	list_split->add_child(document_outline);

	VBoxContainer *code_editor_container = memnew(VBoxContainer);
	script_split->add_child(code_editor_container);

	tab_container = memnew(TabContainer);
	tab_container->set_tabs_visible(false);
	tab_container->set_custom_minimum_size(Size2(200, 0) * EDSCALE);
	code_editor_container->add_child(tab_container);
	tab_container->set_h_size_flags(SIZE_EXPAND_FILL);
	tab_container->set_v_size_flags(SIZE_EXPAND_FILL);

	find_replace_bar = memnew(FindReplaceBar);
	code_editor_container->add_child(find_replace_bar);
	find_replace_bar->hide();

	ED_SHORTCUT("script_editor/sort_documents", TTRC("Sort Documents"));
	ED_SHORTCUT("script_editor/move_document_up", TTRC("Move Document Up"));
	ED_SHORTCUT("script_editor/move_document_down", TTRC("Move Document Down"));
	// FIXME: These should be `Key::GREATER` and `Key::LESS` but those don't work.
	ED_SHORTCUT("script_editor/next_script", TTRC("Next Script"), KeyModifierMask::CMD_OR_CTRL | KeyModifierMask::SHIFT | Key::PERIOD);
	ED_SHORTCUT("script_editor/prev_script", TTRC("Previous Script"), KeyModifierMask::CMD_OR_CTRL | KeyModifierMask::SHIFT | Key::COMMA);

	ED_SHORTCUT("script_editor/save", TTRC("Save"), KeyModifierMask::ALT | KeyModifierMask::CMD_OR_CTRL | Key::S);
	ED_SHORTCUT("script_editor/save_as", TTRC("Save As..."));
	ED_SHORTCUT("script_editor/save_all", TTRC("Save All"), KeyModifierMask::SHIFT | KeyModifierMask::ALT | Key::S);
	ED_SHORTCUT_OVERRIDE("script_editor/save_all", "macos", KeyModifierMask::META | KeyModifierMask::CTRL | Key::S);

	ED_SHORTCUT("script_editor/reload_script_soft", TTRC("Soft Reload Tool Script"), KeyModifierMask::CMD_OR_CTRL | KeyModifierMask::ALT | Key::R);
	ED_SHORTCUT("script_editor/run_file", TTRC("Run"), KeyModifierMask::CMD_OR_CTRL | KeyModifierMask::SHIFT | Key::X);

	ED_SHORTCUT("script_editor/copy_path", TTRC("Copy File Path"));
	ED_SHORTCUT("script_editor/copy_uid", TTRC("Copy File UID"));
	ED_SHORTCUT("script_editor/show_in_file_system", TTRC("Show in FileSystem"));

	ED_SHORTCUT_ARRAY("script_editor/history_previous", TTRC("History Previous"), { int32_t(KeyModifierMask::ALT | Key::LEFT), int32_t(Key::BACK) });
	ED_SHORTCUT_ARRAY("script_editor/history_next", TTRC("History Next"), { int32_t(KeyModifierMask::ALT | Key::RIGHT), int32_t(Key::FORWARD) });
	ED_SHORTCUT_OVERRIDE("script_editor/history_previous", "macos", KeyModifierMask::ALT | KeyModifierMask::META | Key::LEFT);
	ED_SHORTCUT_OVERRIDE("script_editor/history_next", "macos", KeyModifierMask::ALT | KeyModifierMask::META | Key::RIGHT);

	ED_SHORTCUT("script_editor/close_file", TTRC("Close"), KeyModifierMask::CMD_OR_CTRL | Key::W);
	ED_SHORTCUT("script_editor/close_all", TTRC("Close All"));
	ED_SHORTCUT("script_editor/close_other_tabs", TTRC("Close Other Tabs"));
	ED_SHORTCUT("script_editor/close_tabs_below", TTRC("Close Tabs Below"));
	ED_SHORTCUT("script_editor/close_docs", TTRC("Close Docs"));

	ED_SHORTCUT("script_editor/toggle_files_panel", TTRC("Toggle Files Panel"), KeyModifierMask::CMD_OR_CTRL | Key::BACKSLASH);

	set_process_input(true);
	set_process_shortcut_input(true);

	toggle_files_button = memnew(Button);
	toggle_files_button->set_theme_type_variation(SceneStringName(FlatButton));
	toggle_files_button->set_v_size_flags(SIZE_EXPAND | SIZE_SHRINK_CENTER);
	toggle_files_button->set_tooltip_auto_translate_mode(AUTO_TRANSLATE_MODE_DISABLED);
	toggle_files_button->connect(SceneStringName(toggled), callable_mp(this, &DocumentEditorContainer::_toggle_files_pressed));
	toggle_files_button->set_accessibility_name(TTRC("Toggle Document List"));
	toggle_files_button->set_toggle_mode(true);
	toggle_files_button->set_flat(true);
	toggle_files_button->set_shortcut_context(this);
	toggle_files_button->set_shortcut(ED_GET_SHORTCUT("script_editor/toggle_files_panel"));
	menu_hb->add_child(toggle_files_button);
#ifndef DISABLE_DEPRECATED
	EditorSettings *es = EditorSettings::get_singleton();
	if (es && es->get_project_metadata("files_panel", "show_files_panel", "") != "") {
		bool show_files_panel = es->get_project_metadata("files_panel", "show_files_panel", true);
		es->set_project_metadata("show_files_panel", "ScriptEditor", show_files_panel);
		es->set_project_metadata("show_files_panel", "ShaderEditor", show_files_panel);
		es->set_project_metadata("files_panel", "show_files_panel", Variant());
		es->save_project_metadata();
	}
#endif
	bool initial_state = EditorSettings::get_singleton()->get_project_metadata("show_files_panel", config_section, true);
	toggle_files_button->set_pressed_no_signal(initial_state);
	_toggle_files_pressed(initial_state);

	VSeparator *sep = memnew(VSeparator);
	menu_hb->add_child(sep);

	file_menu_popup = memnew(PopupMenu);
	file_menu_popup->set_title(TTRC("File"));
	file_menu_popup->connect(SceneStringName(id_pressed), callable_mp(this, &DocumentEditorContainer::_menu_option));
	file_menu_popup->connect("about_to_popup", callable_mp(this, &DocumentEditorContainer::_prepare_file_menu));
	file_menu_popup->connect("popup_hide", callable_mp(this, &DocumentEditorContainer::_file_menu_closed));
	all_popup_menus.push_back(file_menu_popup);

	recent_scripts = memnew(PopupMenu);
	recent_scripts->set_auto_translate_mode(AUTO_TRANSLATE_MODE_DISABLED);
	recent_scripts->connect(SceneStringName(id_pressed), callable_mp(this, &DocumentEditorContainer::_open_recent_script));
	_update_recent_scripts();

	theme_submenu = memnew(PopupMenu);
	theme_submenu->connect(SceneStringName(id_pressed), callable_mp(this, &DocumentEditorContainer::_theme_option));
	theme_submenu->add_shortcut(ED_SHORTCUT("script_editor/import_theme", TTRC("Import Theme...")), THEME_IMPORT);
	theme_submenu->add_shortcut(ED_SHORTCUT("script_editor/reload_theme", TTRC("Reload Theme")), THEME_RELOAD);
	theme_submenu->add_separator();
	theme_submenu->add_shortcut(ED_SHORTCUT("script_editor/save_theme_as", TTRC("Save Theme As...")), THEME_SAVE_AS);

	if (is_main_editor) {
		file_menu_popup->add_shortcut(ED_SHORTCUT("script_editor/new_script", TTRC("New Script..."), KeyModifierMask::CMD_OR_CTRL | Key::N), FILE_MENU_NEW_SCRIPT);
		file_menu_popup->add_shortcut(ED_SHORTCUT("script_editor/new_textfile", TTRC("New Text File..."), KeyModifierMask::CMD_OR_CTRL | KeyModifierMask::SHIFT | Key::N), FILE_MENU_NEW_TEXTFILE);
		file_menu_popup->add_shortcut(ED_SHORTCUT("script_editor/open", TTRC("Open...")), FILE_MENU_OPEN);
	} else {
		file_menu_popup->add_shortcut(ED_SHORTCUT("script_editor/new_shader", TTRC("New Shader..."), KeyModifierMask::CMD_OR_CTRL | Key::N), FILE_MENU_NEW_SHADER);
		file_menu_popup->add_shortcut(ED_SHORTCUT("script_editor/new_include", TTRC("New Shader Include..."), KeyModifierMask::CMD_OR_CTRL | KeyModifierMask::SHIFT | Key::N), FILE_MENU_NEW_INCLUDE);
		file_menu_popup->add_shortcut(ED_SHORTCUT("script_editor/open_shader", TTRC("Load Shader File..."), KeyModifierMask::CMD_OR_CTRL | Key::O), FILE_MENU_OPEN_SHADER);
		file_menu_popup->add_shortcut(ED_SHORTCUT("script_editor/open_include", TTRC("Load Shader Include File..."), KeyModifierMask::CMD_OR_CTRL | KeyModifierMask::SHIFT | Key::O), FILE_MENU_OPEN_INCLUDE);
	}
	file_menu_popup->add_shortcut(ED_GET_SHORTCUT("script_editor/reopen_closed_script"), FILE_MENU_REOPEN_CLOSED);
	file_menu_popup->add_submenu_node_item(TTRC("Open Recent"), recent_scripts, FILE_MENU_OPEN_RECENT);
	file_menu_popup->add_separator();
	file_menu_popup->add_shortcut(ED_GET_SHORTCUT("script_editor/save"), FILE_MENU_SAVE);
	file_menu_popup->add_shortcut(ED_GET_SHORTCUT("script_editor/save_as"), FILE_MENU_SAVE_AS);
	file_menu_popup->add_shortcut(ED_GET_SHORTCUT("script_editor/save_all"), FILE_MENU_SAVE_ALL);
	file_menu_popup->add_separator();
	file_menu_popup->add_shortcut(ED_GET_SHORTCUT("script_editor/close_file"), FILE_MENU_CLOSE);
	file_menu_popup->add_shortcut(ED_GET_SHORTCUT("script_editor/close_all"), FILE_MENU_CLOSE_ALL);
	file_menu_popup->add_separator();
	if (is_main_editor) {
		file_menu_popup->add_shortcut(ED_GET_SHORTCUT("script_editor/reload_script_soft"), FILE_MENU_SOFT_RELOAD_TOOL);
		file_menu_popup->add_shortcut(ED_GET_SHORTCUT("script_editor/run_file"), FILE_MENU_RUN);
		file_menu_popup->add_separator();
	}
	file_menu_popup->add_submenu_node_item(TTRC("Theme"), theme_submenu, FILE_MENU_THEME_SUBMENU);

	search_menu_popup = memnew(PopupMenu);
	search_menu_popup->set_title(TTRC("Search"));
	search_menu_popup->connect(SceneStringName(id_pressed), callable_mp(this, &DocumentEditorContainer::_menu_option));
	all_popup_menus.push_back(search_menu_popup);

	if (is_main_editor) {
		debug_menu_popup = memnew(PopupMenu);
		debug_menu_popup->set_title(TTRC("Debug"));
		all_popup_menus.push_back(debug_menu_popup);

		EditorDebuggerNode *debugger = EditorDebuggerNode::get_singleton();
		debugger->set_script_debug_menu(debug_menu_popup);
		debugger->connect("goto_script_line", callable_mp(this, &DocumentEditorContainer::_goto_script_line));
		debugger->connect("set_execution", callable_mp(this, &DocumentEditorContainer::_set_execution));
		debugger->connect("clear_execution", callable_mp(this, &DocumentEditorContainer::_clear_execution));
		debugger->connect("breakpoint_set_in_tree", callable_mp(this, &DocumentEditorContainer::_set_breakpoint));
		debugger->connect("breakpoints_cleared_in_tree", callable_mp(this, &DocumentEditorContainer::_clear_breakpoints));
	}

	script_name_button_hbox = memnew(HBoxContainer);
	script_name_button_hbox->set_h_size_flags(SIZE_EXPAND_FILL);
	script_name_button_hbox->add_theme_constant_override("separation", 0);
	script_name_button_hbox->connect(SceneStringName(item_rect_changed), callable_mp(this, &DocumentEditorContainer::_calculate_script_name_button_ratio));
	menu_hb->add_child(script_name_button_hbox);

	script_name_button_left_spacer = memnew(Control);
	script_name_button_left_spacer->set_h_size_flags(Control::SIZE_EXPAND_FILL);
	script_name_button_hbox->add_child(script_name_button_left_spacer);

	script_name_button = memnew(Button);
	script_name_button->set_flat(true);
	script_name_button->set_theme_type_variation(SceneStringName(FlatButton));
	script_name_button->set_text_overrun_behavior(TextServer::OVERRUN_TRIM_ELLIPSIS);
	script_name_button->set_h_size_flags(SIZE_EXPAND_FILL);
	script_name_button->set_tooltip_text(TTRC("Navigate to document list."));
	script_name_button->connect(SceneStringName(pressed), callable_mp(document_list, &DocumentList::ensure_current_is_visible));
	script_name_button_hbox->add_child(script_name_button);

	script_name_button_right_spacer = memnew(Control);
	script_name_button_right_spacer->set_h_size_flags(Control::SIZE_EXPAND_FILL);
	script_name_button_hbox->add_child(script_name_button_right_spacer);

	site_search = memnew(Button);
	site_search->set_theme_type_variation(SceneStringName(FlatButton));
	site_search->set_accessibility_name(TTRC("Site Search"));
	site_search->connect(SceneStringName(pressed), callable_mp(this, &DocumentEditorContainer::_menu_option).bind(SEARCH_WEBSITE));
	menu_hb->add_child(site_search);

	if (is_main_editor) {
		help_search = memnew(Button);
		help_search->set_theme_type_variation(SceneStringName(FlatButton));
		help_search->set_text(TTRC("Search Help"));
		help_search->connect(SceneStringName(pressed), callable_mp(this, &DocumentEditorContainer::_menu_option).bind(SEARCH_HELP));
		menu_hb->add_child(help_search);
		help_search->set_tooltip_text(TTRC("Search the reference documentation."));
	}

	_set_menu_type_compact(false);

	menu_hb->add_child(memnew(VSeparator));

	script_back = memnew(Button);
	script_back->set_theme_type_variation(SceneStringName(FlatButton));
	script_back->set_tooltip_text(TTRC("Go to previous edited document."));
	script_back->set_shortcut(ED_GET_SHORTCUT("script_editor/history_previous"));
	script_back->set_shortcut_context(this);
	script_back->set_disabled(true);
	menu_hb->add_child(script_back);
	script_back->connect(SceneStringName(pressed), callable_mp(this, &DocumentEditorContainer::_history_back));

	script_forward = memnew(Button);
	script_forward->set_theme_type_variation(SceneStringName(FlatButton));
	script_forward->set_tooltip_text(TTRC("Go to next edited document."));
	script_forward->set_shortcut(ED_GET_SHORTCUT("script_editor/history_next"));
	script_forward->set_shortcut_context(this);
	script_forward->set_disabled(true);
	menu_hb->add_child(script_forward);
	script_forward->connect(SceneStringName(pressed), callable_mp(this, &DocumentEditorContainer::_history_forward));

	tab_container->connect("tab_changed", callable_mp(this, &DocumentEditorContainer::ensure_select_current).unbind(1));

	erase_tab_confirm = memnew(ConfirmationDialog);
	erase_tab_confirm->set_flag(Window::FLAG_RESIZE_DISABLED, true);
	erase_tab_confirm->set_ok_button_text(TTRC("Save"));
	erase_tab_confirm->add_button(TTRC("Discard"), DisplayServer::get_singleton()->get_swap_cancel_ok(), "discard");
	erase_tab_confirm->connect(SceneStringName(confirmed), callable_mp(this, &DocumentEditorContainer::_close_current_tab).bind(true));
	erase_tab_confirm->connect("custom_action", callable_mp(this, &DocumentEditorContainer::_close_discard_current_tab));
	add_child(erase_tab_confirm);

	script_create_dialog = memnew(ScriptCreateDialog);
	script_create_dialog->set_title(TTRC("Create Script"));
	add_child(script_create_dialog);
	script_create_dialog->connect("script_created", callable_mp(this, &DocumentEditorContainer::_resource_created));

	file_dialog_option = -1;
	file_dialog = memnew(EditorFileDialog);
	add_child(file_dialog);
	file_dialog->connect("file_selected", callable_mp(this, &DocumentEditorContainer::_file_dialog_action));

	shader_create_dialog = memnew(ShaderCreateDialog);
	shader_create_dialog->connect("shader_created", callable_mp(this, &DocumentEditorContainer::_resource_created));
	shader_create_dialog->connect("shader_include_created", callable_mp(this, &DocumentEditorContainer::_resource_created));
	add_child(shader_create_dialog);

	error_dialog = memnew(AcceptDialog);
	add_child(error_dialog);

	disk_changed = memnew(ConfirmationDialog);
	{
		disk_changed->set_title(TTRC("Files have been modified outside Godot"));

		VBoxContainer *vbc = memnew(VBoxContainer);
		disk_changed->add_child(vbc);

		Label *files_are_newer_label = memnew(Label);
		files_are_newer_label->set_text(TTRC("The following files are newer on disk:"));
		vbc->add_child(files_are_newer_label);

		disk_changed_list = memnew(Tree);
		disk_changed_list->set_hide_root(true);
		disk_changed_list->set_auto_translate_mode(AUTO_TRANSLATE_MODE_DISABLED);
		disk_changed_list->set_accessibility_name(TTRC("The following files are newer on disk:"));
		disk_changed_list->set_v_size_flags(SIZE_EXPAND_FILL);
		vbc->add_child(disk_changed_list);

		Label *what_action_label = memnew(Label);
		what_action_label->set_text(TTRC("What action should be taken?"));
		vbc->add_child(what_action_label);

		disk_changed->connect(SceneStringName(confirmed), callable_mp(this, &DocumentEditorContainer::reload_scripts).bind(false));
		disk_changed->set_ok_button_text(TTRC("Reload from disk"));

		disk_changed->add_button(TTRC("Ignore external changes"), !DisplayServer::get_singleton()->get_swap_cancel_ok(), "resave");
		disk_changed->connect("custom_action", callable_mp(this, &DocumentEditorContainer::_resave_scripts));
	}

	add_child(disk_changed);

	autosave_timer = memnew(Timer);
	autosave_timer->set_one_shot(false);
	autosave_timer->connect(SceneStringName(tree_entered), callable_mp(this, &DocumentEditorContainer::_update_autosave_timer));
	autosave_timer->connect("timeout", callable_mp(this, &DocumentEditorContainer::_autosave_scripts));
	add_child(autosave_timer);

	history_pos = -1;

	trim_trailing_whitespace_on_save = EDITOR_GET("text_editor/behavior/files/trim_trailing_whitespace_on_save");
	trim_final_newlines_on_save = EDITOR_GET("text_editor/behavior/files/trim_final_newlines_on_save");
	convert_indent_on_save = EDITOR_GET("text_editor/behavior/files/convert_indent_on_save");

	//// Highlighters ////

	Ref<EditorJSONSyntaxHighlighter> json_syntax_highlighter;
	json_syntax_highlighter.instantiate();
	register_syntax_highlighter(json_syntax_highlighter);

	Ref<EditorMarkdownSyntaxHighlighter> markdown_syntax_highlighter;
	markdown_syntax_highlighter.instantiate();
	register_syntax_highlighter(markdown_syntax_highlighter);

	Ref<EditorConfigFileSyntaxHighlighter> config_file_syntax_highlighter;
	config_file_syntax_highlighter.instantiate();
	register_syntax_highlighter(config_file_syntax_highlighter);

	Ref<GDShaderSyntaxHighlighter> gdshader_syntax_highlighter;
	gdshader_syntax_highlighter.instantiate();
	register_syntax_highlighter(gdshader_syntax_highlighter);
}

void ScriptEditor::_notification(int p_what) {
	switch (p_what) {
		case NOTIFICATION_READY: {
			_apply_editor_settings();
		} break;

		case EditorSettings::NOTIFICATION_EDITOR_SETTINGS_CHANGED: {
			if (EditorSettings::get_singleton()->check_changed_settings_in_group("text_editor")) {
				_apply_editor_settings();
			}
		} break;
	}
}

bool ScriptEditor::should_use_external_editor(const Ref<Script> &p_for_script) {
	bool use_external_editor = external_editor_active ||
			(p_for_script.is_valid() && p_for_script->get_language()->overrides_external_editor());
	return use_external_editor && !(p_for_script.is_valid() && p_for_script->is_built_in()); // Ignore external editor for built-in scripts.
}

void ScriptEditor::focus_editor() {
	EditorDockManager::get_singleton()->force_focus_dock(this);
}

void ScriptEditor::focus_script_editor(const Ref<Resource> &p_for_resource) {
	if (!should_use_external_editor(p_for_resource)) {
		focus_editor();
	}
}

void ScriptEditor::update_layout(EditorDock::DockLayout p_layout, int p_slot) {
	begin_bulk_theme_override();
	if (p_layout == DOCK_LAYOUT_FLOATING) {
		remove_theme_constant_override("margin_left");
		remove_theme_constant_override("margin_right");
		remove_theme_constant_override("margin_bottom");
	} else {
		int margin = EDSCALE_RND(EditorNode::get_singleton()->get_editor_theme()->get_constant("base_margin", EditorStringName(Editor)));
		add_theme_constant_override("margin_left", margin);
		add_theme_constant_override("margin_right", margin);
		add_theme_constant_override("margin_bottom", margin);
	}
	end_bulk_theme_override();
}

void ScriptEditor::_update_margins() {
	update_layout(get_current_layout(), get_current_slot());
}

void ScriptEditor::_apply_editor_settings() {
	external_editor_active = EDITOR_GET("text_editor/external/use_external_editor");
	set_allow_switch_screen(!bool(EDITOR_GET("text_editor/behavior/navigation/stay_in_script_editor_on_node_selected")));
}

void ScriptEditor::_on_find_in_files_result_selected(const String &fpath, int line_number, int begin, int end) {
	ScriptEditorNavigationMarker::get_singleton()->locate_begin();
	if (ResourceLoader::exists(fpath)) {
		Ref<Resource> res = ResourceLoader::load(fpath);

		if (fpath.has_extension("gdshader") || fpath.has_extension("gdshaderinc")) {
			ShaderEditorPlugin *shader_editor = Object::cast_to<ShaderEditorPlugin>(EditorNode::get_editor_data().get_editor_by_name("Shader"));
			shader_editor->edit(res.ptr());
			shader_editor->set_current();
			if (ShaderTextEditor *shader_te = Object::cast_to<ShaderTextEditor>(shader_editor->get_shader_container()->get_resource_editor(res))) {
				shader_te->goto_line_selection(line_number - 1, begin, end);
			}
			ScriptEditorNavigationMarker::get_singleton()->locate_end();
			return;
		} else if (fpath.has_extension("tscn")) {
			const PackedStringArray lines = FileAccess::get_file_as_string(fpath).split("\n");
			if (line_number > lines.size()) {
				ScriptEditorNavigationMarker::get_singleton()->locate_end();
				return;
			}

			const char *scr_header = "[sub_resource type=\"GDScript\" id=\"";
			const char *source_header = "script/source = \"";
			String script_id;

			// Search the scene backwards from the found line.
			int scan_line = line_number - 1;
			while (scan_line >= 0) {
				const String &line = lines[scan_line];
				if (line.begins_with(source_header)) {
					// Adjust line relative to the script beginning.
					line_number -= scan_line + 1;
				} else if (line.begins_with(scr_header)) {
					script_id = line.trim_prefix(scr_header).get_slicec('"', 0);
					break;
				}
				scan_line--;
			}

			EditorNode::get_singleton()->open_scene(fpath);
			if (!script_id.is_empty()) {
				Ref<Script> scr = ResourceLoader::load(fpath + "::" + script_id, "Script");
				if (scr.is_valid()) {
					edit(scr);
					ScriptTextEditor *ste = Object::cast_to<ScriptTextEditor>(get_current_editor());

					if (ste) {
						callable_mp(this, &ScriptEditor::focus_editor).call_deferred();
						if (line_number == 0) {
							const int source_len = strlen(source_header);
							ste->goto_line_selection(line_number, begin - source_len, end - source_len);
						} else {
							ste->goto_line_selection(line_number, begin, end);
						}
					}
				}
			}

			ScriptEditorNavigationMarker::get_singleton()->locate_end();
			return;
		} else {
			Ref<Script> scr = res;
			Ref<JSON> json = res;
			if (scr.is_valid() || json.is_valid()) {
				edit(scr);

				ScriptTextEditor *ste = Object::cast_to<ScriptTextEditor>(get_current_editor());
				if (ste) {
					focus_script_editor(res);
					ste->goto_line_selection(line_number - 1, begin, end);
				}
				ScriptEditorNavigationMarker::get_singleton()->locate_end();
				return;
			}
		}
	}

	// If the file is not a valid resource/script, load it as a text file.
	Ref<Resource> text_file = script_container->open_file(fpath);
	if (text_file.is_valid()) {
		TextEditor *te = Object::cast_to<TextEditor>(get_current_editor());
		if (te) {
			te->goto_line_selection(line_number - 1, begin, end);
		}
	}
	ScriptEditorNavigationMarker::get_singleton()->locate_end();
}

void ScriptEditor::_goto_line(int p_line) {
	TextEditorBase *teb = Object::cast_to<TextEditorBase>(get_current_editor());
	if (teb) {
		ScriptEditorNavigationMarker::get_singleton()->locate_begin();
		teb->goto_line(p_line);
		ScriptEditorNavigationMarker::get_singleton()->locate_end();
	}
}

TypedArray<ScriptEditorBase> ScriptEditor::_get_open_script_editors() const {
	TypedArray<ScriptEditorBase> script_editors;
	for (Control *editor : script_container->get_all_editors()) {
		ScriptEditorBase *seb = Object::cast_to<ScriptEditorBase>(editor);
		if (seb) {
			script_editors.push_back(seb);
		}
	}
	return script_editors;
}

Ref<Script> ScriptEditor::_get_current_script() {
	ScriptEditorBase *seb = get_current_editor();
	if (seb) {
		Ref<Script> scr = seb->get_edited_resource();
		return scr.is_valid() ? scr : nullptr;
	} else {
		return nullptr;
	}
}

TypedArray<Script> ScriptEditor::_get_open_scripts() const {
	TypedArray<Script> ret;
	Vector<Ref<Script>> scripts = get_open_scripts();
	for (const Ref<Script> &script : scripts) {
		ret.push_back(script);
	}
	return ret;
}

void ScriptEditor::set_scene_root_script(const Ref<Script> &p_script) {
	if (p_script.is_null() || should_use_external_editor(p_script)) {
		return;
	}

	bool open_dominant = EDITOR_GET("text_editor/behavior/files/open_dominant_script_on_scene_change");
	if (open_dominant) {
		edit(p_script);
	}
}

void ScriptEditor::notify_script_close(const Ref<Script> &p_script) {
	emit_signal(SNAME("script_close"), p_script);
}

void ScriptEditor::notify_script_changed(const Ref<Script> &p_script) {
	emit_signal(SNAME("editor_script_changed"), p_script);
}

void ScriptEditor::open_help_search_dialog(const String &p_search_text) {
	help_search_dialog->popup_dialog(p_search_text);
}

void ScriptEditor::_bind_methods() {
	ClassDB::bind_method("get_current_editor", &ScriptEditor::get_current_editor);
	ClassDB::bind_method("get_open_script_editors", &ScriptEditor::_get_open_script_editors);
	ClassDB::bind_method("get_breakpoints", &ScriptEditor::_get_breakpoints);

	ClassDB::bind_method(D_METHOD("register_syntax_highlighter", "syntax_highlighter"), &ScriptEditor::register_syntax_highlighter);
	ClassDB::bind_method(D_METHOD("unregister_syntax_highlighter", "syntax_highlighter"), &ScriptEditor::unregister_syntax_highlighter);

	ClassDB::bind_method(D_METHOD("goto_line", "line_number"), &ScriptEditor::_goto_line);
	ClassDB::bind_method(D_METHOD("get_current_script"), &ScriptEditor::_get_current_script);
	ClassDB::bind_method(D_METHOD("get_open_scripts"), &ScriptEditor::_get_open_scripts);
	ClassDB::bind_method(D_METHOD("open_script_create_dialog", "base_name", "base_path"), &ScriptEditor::open_script_create_dialog);
	ClassDB::bind_method(D_METHOD("reload_open_files"), &ScriptEditor::reload_open_files);

	ClassDB::bind_method(D_METHOD("goto_help", "topic"), &ScriptEditor::goto_help);
	ClassDB::bind_method(D_METHOD("update_docs_from_script", "script"), &ScriptEditor::update_docs_from_script);
	ClassDB::bind_method(D_METHOD("clear_docs_from_script", "script"), &ScriptEditor::clear_docs_from_script);

	ClassDB::bind_method(D_METHOD("get_unsaved_files"), &ScriptEditor::get_unsaved_files);

	ClassDB::bind_method(D_METHOD("save_all_scripts"), &ScriptEditor::save_all_scripts);
	ClassDB::bind_method(D_METHOD("close_file", "path"), &ScriptEditor::close_file);

	ADD_SIGNAL(MethodInfo("editor_script_changed", PropertyInfo(Variant::OBJECT, "script", PROPERTY_HINT_RESOURCE_TYPE, Script::get_class_static())));
	ADD_SIGNAL(MethodInfo("script_close", PropertyInfo(Variant::OBJECT, "script", PROPERTY_HINT_RESOURCE_TYPE, Script::get_class_static())));
}

ScriptEditor::ScriptEditor() {
	script_editor = this;

	script_container = memnew(DocumentEditorContainer(true, "ScriptEditor", "script_editor_cache.cfg"));
	script_container->set_handled_resource_types({ "GDScript", "Script", "JSON" });
	add_child(script_container);
	connect("_focused", callable_mp(script_container, &DocumentEditorContainer::focus_active_editor));

	help_search_dialog = memnew(EditorHelpSearch);
	add_child(help_search_dialog);
	help_search_dialog->connect("go_to_help", callable_mp(script_container, &DocumentEditorContainer::goto_help));

	FindInFilesContainer *find_in_files = FindInFiles::get_singleton()->get_container();
	find_in_files->connect("result_selected", callable_mp(this, &ScriptEditor::_on_find_in_files_result_selected));
	find_in_files->connect("files_modified", callable_mp(script_container, &DocumentEditorContainer::reload_open_files));

	EditorNode::get_singleton()->get_gui_base()->connect(SceneStringName(theme_changed), callable_mp(this, &ScriptEditor::_update_margins));
}

ScriptEditor::~ScriptEditor() {
	ScriptEditorNavigationMarker::release_singleton();
}

void ScriptEditorPlugin::shortcut_input(const Ref<InputEvent> &p_event) {
	if (p_event.is_null() || !p_event->is_pressed() || p_event->is_echo()) {
		return;
	}

	if (make_floating_shortcut.is_valid() && make_floating_shortcut->matches_event(p_event)) {
		script_editor->make_floating();
	}
}

bool ScriptEditorPlugin::open_in_external_editor(const String &p_path, int p_line, int p_col, bool p_ignore_project) {
	const String path = EDITOR_GET("text_editor/external/exec_path");
	if (path.is_empty()) {
		return false;
	}

	String flags = EDITOR_GET("text_editor/external/exec_flags");

	List<String> args;
	bool has_file_flag = false;

	if (!flags.is_empty()) {
		flags = flags.replacen("{line}", itos(MAX(p_line + 1, 1)));
		flags = flags.replacen("{col}", itos(p_col + 1));
		flags = flags.strip_edges().replace("\\\\", "\\");

		int from = 0;
		int num_chars = 0;
		bool inside_quotes = false;

		for (int i = 0; i < flags.size(); i++) {
			if (flags[i] == '"' && (!i || flags[i - 1] != '\\')) {
				if (!inside_quotes) {
					from++;
				}
				inside_quotes = !inside_quotes;

			} else if (flags[i] == '\0' || (!inside_quotes && flags[i] == ' ')) {
				String arg = flags.substr(from, num_chars);
				if (arg.contains("{file}")) {
					has_file_flag = true;
				}

				// Do path replacement here, else there will be issues with spaces and quotes
				if (p_ignore_project) {
					arg = arg.replacen("{project}", String());
				} else {
					arg = arg.replacen("{project}", ProjectSettings::get_singleton()->get_resource_path());
				}
				arg = arg.replacen("{file}", p_path);
				args.push_back(arg);

				from = i + 1;
				num_chars = 0;
			} else {
				num_chars++;
			}
		}
	}

	// Default to passing script path if no {file} flag is specified.
	if (!has_file_flag) {
		args.push_back(p_path);
	}
	return OS::get_singleton()->create_process(path, args) == OK;
}

void ScriptEditorPlugin::edit(Object *p_object) {
	if (!p_object) {
		return;
	}

	if (Object::cast_to<Script>(p_object)) {
		Script *p_script = Object::cast_to<Script>(p_object);
		String res_path = p_script->get_path().get_slice("::", 0);

		// Only update main editor screen if using in-engine editor.
		if (!p_script->is_built_in() && (bool(EDITOR_GET("text_editor/external/use_external_editor")) || p_script->get_language()->overrides_external_editor())) {
			skip_visible = true;
		} else if (p_script->is_built_in() && !res_path.is_empty()) {
			EditorNode::get_singleton()->load_scene_or_resource(res_path, false, false);
		}
		script_editor->edit(p_script);
	} else if (Object::cast_to<JSON>(p_object) || Object::cast_to<TextFile>(p_object)) {
		script_editor->edit(Object::cast_to<Resource>(p_object));
	}
}

bool ScriptEditorPlugin::handles(Object *p_object) const {
	if (Object::cast_to<Script>(p_object)) {
		return true;
	} else if (Object::cast_to<JSON>(p_object)) {
		// This is here to stop resource files of class JSON from getting confused
		// with json files and being opened in the text editor.
		if (Object::cast_to<JSON>(p_object)->get_path().get_extension().to_lower() == "json") {
			return true;
		}
	} else if (Object::cast_to<TextFile>(p_object)) {
		return true;
	}

	return p_object->is_class("Script");
}

void ScriptEditorPlugin::make_visible(bool p_visible) {
	if (p_visible) {
		if (skip_visible) {
			skip_visible = false;
			return;
		}
		script_editor->focus_editor();
		script_editor->get_script_container()->ensure_select_current();
	}
}

String ScriptEditorPlugin::get_unsaved_status(const String &p_for_scene) const {
	const PackedStringArray unsaved_scripts = script_editor->get_script_container()->get_unsaved_scripts();
	if (unsaved_scripts.is_empty()) {
		return String();
	}

	PackedStringArray message;
	if (!p_for_scene.is_empty()) {
		PackedStringArray unsaved_built_in_scripts;

		const String scene_file = p_for_scene.get_file();
		for (const String &E : unsaved_scripts) {
			if (!E.is_resource_file() && E.contains(scene_file)) {
				unsaved_built_in_scripts.append(E);
			}
		}

		if (unsaved_built_in_scripts.is_empty()) {
			return String();
		} else {
			message.push_back(TTR("There are unsaved changes in the following built-in resource(s)"));
			message.append_array(unsaved_built_in_scripts);
			return String("\n").join(message);
		}
	}

	message.push_back(TTR("Save changes to the following file(s) before quitting?"));
	message.append_array(unsaved_scripts);
	return String("\n").join(message);
}

void ScriptEditorPlugin::save_external_data() {
	if (!EditorNode::get_singleton()->is_exiting()) {
		script_editor->save_all_scripts();
	}
}

void ScriptEditorPlugin::set_window_layout(Ref<ConfigFile> p_layout) {
	if (bool(EDITOR_GET("text_editor/behavior/files/restore_scripts_on_load"))) {
		script_editor->get_script_container()->set_window_layout(p_layout);
	}
}

void ScriptEditorPlugin::get_window_layout(Ref<ConfigFile> p_layout) {
#ifndef DISABLE_DEPRECATED
	EditorSettings *es = EditorSettings::get_singleton();
	if (es && es->get_project_metadata("recent_files", "scripts", "") != "") {
		es->set_project_metadata("recent_files", "ScriptEditor", es->get_project_metadata("recent_files", "scripts", Array()));
		es->set_project_metadata("recent_files", "scripts", Variant());
		es->save_project_metadata();
	}

	if (p_layout->has_section_key("ScriptEditor", "window_rect")) {
		p_layout->erase_section_key("ScriptEditor", "window_rect");
	}
	if (p_layout->has_section_key("ScriptEditor", "window_screen")) {
		p_layout->erase_section_key("ScriptEditor", "window_screen");
	}
	if (p_layout->has_section_key("ScriptEditor", "window_screen_rect")) {
		p_layout->erase_section_key("ScriptEditor", "window_screen_rect");
	}
#endif

	script_editor->get_script_container()->get_window_layout(p_layout);
}

ScriptEditorPlugin::ScriptEditorPlugin() {
	script_editor_plugin = this;

	ED_SHORTCUT("script_editor/reopen_closed_script", TTRC("Reopen Closed Script"), KeyModifierMask::CMD_OR_CTRL | KeyModifierMask::SHIFT | Key::T);
	ED_SHORTCUT("script_editor/clear_recent", TTRC("Clear Recent Scripts"));

	ED_SHORTCUT("script_text_editor/convert_to_uppercase", TTRC("Uppercase"), KeyModifierMask::SHIFT | Key::F4);
	ED_SHORTCUT("script_text_editor/convert_to_lowercase", TTRC("Lowercase"), KeyModifierMask::SHIFT | Key::F5);
	ED_SHORTCUT("script_text_editor/capitalize", TTRC("Capitalize"), KeyModifierMask::SHIFT | Key::F6);

	make_floating_shortcut = ED_SHORTCUT_AND_COMMAND("script_editor/make_floating", TTRC("Make Floating"));
	set_process_shortcut_input(true);

	memnew(FindInFiles);

	script_editor = memnew(ScriptEditor);
	script_editor->set_name(TTRC("Script"));
	script_editor->set_icon_name("Script");
	script_editor->set_available_layouts(EditorDock::DOCK_LAYOUT_MAIN_SCREEN | EditorDock::DOCK_LAYOUT_HORIZONTAL | EditorDock::DOCK_LAYOUT_FLOATING);
	script_editor->set_default_slot(EditorDock::DOCK_SLOT_MAIN_SCREEN);
	script_editor->set_dock_shortcut(ED_GET_SHORTCUT("editor/editor_script"));

	EditorDockManager::get_singleton()->add_dock(script_editor);

	ScriptServer::set_reload_scripts_on_save(EDITOR_GET("text_editor/behavior/files/auto_reload_and_parse_scripts_on_save"));
}

ScriptEditorPlugin::~ScriptEditorPlugin() {
	memdelete(FindInFiles::get_singleton());
}
