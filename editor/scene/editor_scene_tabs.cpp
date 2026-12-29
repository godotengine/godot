/**************************************************************************/
/*  editor_scene_tabs.cpp                                                 */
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

#include "editor_scene_tabs.h"

#include "core/config/project_settings.h"
#include "core/io/resource_loader.h"
#include "core/object/callable_mp.h"
#include "core/os/os.h"
#include "editor/docks/inspector_dock.h"
#include "editor/editor_main_screen.h"
#include "editor/editor_node.h"
#include "editor/editor_string_names.h"
#include "editor/editor_undo_redo_manager.h"
#include "editor/file_system/editor_file_system.h"
#include "editor/inspector/editor_context_menu_plugin.h"
#include "editor/inspector/editor_resource_preview.h"
#include "editor/run/editor_run_bar.h"
#include "editor/run/game_view_plugin.h"
#include "editor/settings/editor_settings.h"
#include "editor/themes/editor_scale.h"
#include "scene/gui/box_container.h"
#include "scene/gui/button.h"
#include "scene/gui/menu_button.h"
#include "scene/gui/panel.h"
#include "scene/gui/panel_container.h"
#include "scene/gui/popup_menu.h"
#include "scene/gui/tab_bar.h"
#include "scene/gui/texture_rect.h"

void EditorSceneTabs::_notification(int p_what) {
	switch (p_what) {
		case NOTIFICATION_THEME_CHANGED: {
			tabbar_panel->add_theme_style_override(SceneStringName(panel), get_theme_stylebox(SNAME("tabbar_background"), SNAME("TabContainer")));
			const int class_icon_size = get_theme_constant(SNAME("class_icon_size"), EditorStringName(Editor));
			scene_tabs->add_theme_constant_override("icon_max_width", class_icon_size);
			scene_list->get_popup()->add_theme_constant_override("icon_max_width", class_icon_size);
			scene_tab_add->get_popup()->add_theme_constant_override("icon_max_width", class_icon_size);

			scene_list->set_button_icon(get_editor_theme_icon(SNAME("GuiTabMenuHl")));
			scene_tab_add->set_button_icon(get_editor_theme_icon(SNAME("Add")));
			scene_tab_add->add_theme_color_override("icon_normal_color", Color(0.6f, 0.6f, 0.6f, 0.8f));

			scene_tab_add_ph->set_custom_minimum_size(scene_tab_add->get_minimum_size());
			_update_tab_titles();
		} break;

		case EditorSettings::NOTIFICATION_EDITOR_SETTINGS_CHANGED: {
			if (EditorSettings::get_singleton()->check_changed_settings_in_group("interface/scene_tabs")) {
				scene_tabs->set_tab_close_display_policy((TabBar::CloseButtonDisplayPolicy)EDITOR_GET("interface/scene_tabs/display_close_button").operator int());
				scene_tabs->set_max_tab_width(int(EDITOR_GET("interface/scene_tabs/maximum_width")) * EDSCALE);
				_scene_tabs_resized();
			}
		} break;

		case NOTIFICATION_LAYOUT_DIRECTION_CHANGED:
		case NOTIFICATION_TRANSLATION_CHANGED: {
			_update_tab_titles();
		} break;
	}
}

void EditorSceneTabs::_scene_tab_changed(int p_tab) {
	tab_preview_panel->hide();

	emit_signal("tab_changed", p_tab);
}

void EditorSceneTabs::_scene_tab_script_edited(int p_tab) {
	Ref<Script> scr = EditorNode::get_editor_data().get_scene_root_script(p_tab);
	if (scr.is_valid()) {
		InspectorDock::get_singleton()->edit_resource(scr);
	}
}

void EditorSceneTabs::_scene_tab_closed(int p_tab) {
	emit_signal("tab_closed", p_tab);
}

void EditorSceneTabs::_scene_tab_hovered(int p_tab) {
	if (!bool(EDITOR_GET("interface/scene_tabs/show_thumbnail_on_hover"))) {
		return;
	}

	// Currently the tab previews are displayed under the running game process when embed.
	// Right now, the easiest technique to fix that is to prevent displaying the tab preview
	// when the user is in the Game View.
	if (EditorNode::get_singleton()->get_editor_main_screen()->get_current_tab_control() == GameView::get_dock() && EditorRunBar::get_singleton()->is_playing()) {
		return;
	}

	int current_tab = scene_tabs->get_current_tab();

	if (p_tab == current_tab || p_tab < 0) {
		tab_preview_panel->hide();
	} else {
		String path = EditorNode::get_editor_data().get_scene_path(p_tab);
		if (!path.is_empty()) {
			EditorResourcePreview::get_singleton()->queue_resource_preview(path, callable_mp(this, &EditorSceneTabs::_tab_preview_done).bind(p_tab));
		}
	}
}

void EditorSceneTabs::_scene_tab_exit() {
	tab_preview_panel->hide();
}

void EditorSceneTabs::_scene_tab_input(const Ref<InputEvent> &p_input) {
	Ref<InputEventMouseButton> mb = p_input;

	if (mb.is_valid()) {
		int tab_idx = scene_tabs->get_tab_idx_at_point(mb->get_position());
		if (tab_idx < 0 && mb->get_button_index() == MouseButton::LEFT && mb->is_double_click()) {
			int tab_buttons = 0;
			if (scene_tabs->get_offset_buttons_visible()) {
				tab_buttons = get_theme_icon(SNAME("increment"), SNAME("TabBar"))->get_width() + get_theme_icon(SNAME("decrement"), SNAME("TabBar"))->get_width();
			}

			if ((is_layout_rtl() && mb->get_position().x > tab_buttons) || (!is_layout_rtl() && mb->get_position().x < scene_tabs->get_size().width - tab_buttons)) {
				EditorNode::get_singleton()->trigger_menu_option(EditorNode::SCENE_NEW_SCENE, true);
			}
		} else if (mb->get_button_index() == MouseButton::RIGHT && mb->is_pressed()) {
			// Context menu.
			_update_context_menu(tab_idx);

			scene_tabs_context_menu->set_position(scene_tabs->get_screen_position() + mb->get_position());
			scene_tabs_context_menu->reset_size();
			scene_tabs_context_menu->popup();
		}
	}
}

void EditorSceneTabs::unhandled_key_input(const Ref<InputEvent> &p_event) {
	if (!tab_preview_panel->is_visible()) {
		return;
	}

	Ref<InputEventKey> k = p_event;
	if (k.is_valid() && k->is_action_pressed(SNAME("ui_cancel"), false, true)) {
		tab_preview_panel->hide();
	}
}

void EditorSceneTabs::_reposition_active_tab(int p_to_index) {
	EditorNode::get_editor_data().move_edited_scene_to_index(p_to_index);
	update_scene_tabs();
}

void EditorSceneTabs::_update_context_menu(int p_index) {
#define DISABLE_LAST_OPTION_IF(m_condition) \
	if (m_condition) { \
		scene_tabs_context_menu->set_item_disabled(-1, true); \
	}

	scene_tabs_context_menu->clear();
	scene_tabs_context_menu->reset_size();

	int tab_id = p_index;
	bool no_root_node = !EditorNode::get_editor_data().get_edited_scene_root(tab_id);

	scene_tabs_context_menu->add_shortcut(ED_GET_SHORTCUT("editor/new_scene"), EditorNode::SCENE_NEW_SCENE);
	if (tab_id >= 0) {
		scene_tabs_context_menu->add_shortcut(ED_GET_SHORTCUT("editor/save_scene"), SCENE_SAVE_SCENE);
		DISABLE_LAST_OPTION_IF(no_root_node);
		scene_tabs_context_menu->add_shortcut(ED_GET_SHORTCUT("editor/save_scene_as"), SCENE_SAVE_AS_SCENE);
		DISABLE_LAST_OPTION_IF(no_root_node);
	}

	bool has_unsaved_scenes = false;
	for (int i = 0; i < EditorNode::get_editor_data().get_edited_scene_count(); i++) {
		if (EditorNode::get_singleton()->is_scene_unsaved(i)) {
			has_unsaved_scenes = true;
			break;
		}
	}
	scene_tabs_context_menu->add_shortcut(ED_GET_SHORTCUT("editor/save_all_scenes"), EditorNode::SCENE_SAVE_ALL_SCENES);
	DISABLE_LAST_OPTION_IF(!has_unsaved_scenes);

	if (tab_id >= 0) {
		const String scene_path = EditorNode::get_editor_data().get_scene_path(tab_id);
		const String main_scene_path = GLOBAL_GET("application/run/main_scene");

		scene_tabs_context_menu->add_separator();
		scene_tabs_context_menu->add_item(TTRC("Show in FileSystem"), SCENE_SHOW_IN_FILESYSTEM);
		DISABLE_LAST_OPTION_IF(!ResourceLoader::exists(scene_path));
		scene_tabs_context_menu->add_item(TTRC("Play This Scene"), SCENE_RUN);
		DISABLE_LAST_OPTION_IF(no_root_node);
		scene_tabs_context_menu->add_item(TTRC("Set as Main Scene"), SCENE_SET_AS_MAIN_SCENE);
		DISABLE_LAST_OPTION_IF(no_root_node || (!main_scene_path.is_empty() && ResourceUID::ensure_path(main_scene_path) == scene_path));

		scene_tabs_context_menu->add_separator();
		scene_tabs_context_menu->add_shortcut(ED_GET_SHORTCUT("editor/close_scene"), SCENE_CLOSE);
		scene_tabs_context_menu->set_item_text(-1, TTRC("Close Tab"));
		scene_tabs_context_menu->add_shortcut(ED_GET_SHORTCUT("editor/reopen_closed_scene"), EditorNode::SCENE_OPEN_PREV);
		scene_tabs_context_menu->set_item_text(-1, TTRC("Undo Close Tab"));
		DISABLE_LAST_OPTION_IF(!EditorNode::get_singleton()->has_previous_closed_scenes());
		scene_tabs_context_menu->add_item(TTRC("Close Other Tabs"), SCENE_CLOSE_OTHERS);
		DISABLE_LAST_OPTION_IF(EditorNode::get_editor_data().get_edited_scene_count() <= 1);
		scene_tabs_context_menu->add_item(TTRC("Close Tabs to the Right"), SCENE_CLOSE_RIGHT);
		DISABLE_LAST_OPTION_IF(EditorNode::get_editor_data().get_edited_scene_count() == tab_id + 1);
		scene_tabs_context_menu->add_shortcut(ED_GET_SHORTCUT("editor/close_all_scenes"), EditorNode::SCENE_CLOSE_ALL);
		scene_tabs_context_menu->set_item_text(-1, TTRC("Close All Tabs"));
	} else {
		scene_tabs_context_menu->add_separator();
		scene_tabs_context_menu->add_shortcut(ED_GET_SHORTCUT("editor/reopen_closed_scene"), EditorNode::SCENE_OPEN_PREV);
		scene_tabs_context_menu->set_item_text(-1, TTRC("Undo Close Tab"));
		DISABLE_LAST_OPTION_IF(!EditorNode::get_singleton()->has_previous_closed_scenes());
		scene_tabs_context_menu->add_shortcut(ED_GET_SHORTCUT("editor/close_all_scenes"), EditorNode::SCENE_CLOSE_ALL);
		scene_tabs_context_menu->set_item_text(-1, TTRC("Close All Tabs"));
	}
#undef DISABLE_LAST_OPTION_IF

	if (EditorContextMenuPluginManager::get_singleton()->has_plugins_for_slot(EditorContextMenuPlugin::CONTEXT_SLOT_SCENE_TABS)) {
		EditorContextMenuPluginManager::get_singleton()->add_options_from_plugins(scene_tabs_context_menu, EditorContextMenuPlugin::CONTEXT_SLOT_SCENE_TABS, _get_context_data(tab_id));

#ifndef DISABLE_DEPRECATED
		const PackedStringArray paths = tab_id >= 0 ? PackedStringArray{ EditorNode::get_editor_data().get_scene_path(tab_id) } : PackedStringArray();
		EditorContextMenuPluginManager::get_singleton()->add_options_from_plugins(scene_tabs_context_menu, EditorContextMenuPlugin::CONTEXT_SLOT_SCENE_TABS, paths, tab_id >= 0 ? paths[0] : String(), 500);
#endif
	}

	last_hovered_tab = tab_id;
}

int EditorSceneTabs::get_option_tab() const {
	return last_hovered_tab >= 0 ? last_hovered_tab : scene_tabs->get_current_tab();
}

void EditorSceneTabs::_custom_menu_option(int p_option) {
	if (p_option >= EditorContextMenuPlugin::BASE_ID) {
		EditorContextMenuPluginManager::get_singleton()->activate_custom_option(EditorContextMenuPlugin::CONTEXT_SLOT_SCENE_TABS, p_option);
	}
}

				static void _collect_scenes(EditorFileSystemDirectory * p_dir, const String &p_dir_path, const Vector<String> *p_folder_names, HashSet<String> &r_seen, Vector<String> &r_scenes) {
					if (p_folder_names == nullptr) {
						for (int i = 0; i < p_dir->get_file_count(); i++) {
							const String file_name = p_dir->get_file(i);
							if (file_name.get_extension().nocasecmp_to("tscn") == 0) {
								const String full_path = p_dir_path.path_join(file_name);
								if (!r_seen.has(full_path)) {
									r_seen.insert(full_path);
									r_scenes.push_back(full_path);
								}
							}
						}
					}

					for (int i = 0; i < p_dir->get_subdir_count(); i++) {
						EditorFileSystemDirectory *subdir = p_dir->get_subdir(i);
						const String name = subdir->get_name();
								if (p_folder_names != nullptr) {
									if (name == "addons") {
										continue;
									}
									bool matched = false;
									for (const String &target : *p_folder_names) {
										if (name.nocasecmp_to(target) == 0) {
											matched = true;
											break;
										}
									}
									_collect_scenes(subdir, p_dir_path.path_join(name), matched ? nullptr : p_folder_names, r_seen, r_scenes);
								} else {
									_collect_scenes(subdir, p_dir_path.path_join(name), nullptr, r_seen, r_scenes);
								}
							}
						}

						static EditorFileSystemDirectory *_find_dir_nocase(EditorFileSystemDirectory * p_root, const String &p_path) {
							if (!p_root) {
								return nullptr;
							}

							String f = ProjectSettings::get_singleton()->localize_path(p_path).replace_char('\\', '/');
							if (f.begins_with("res://")) {
								f = f.substr(6);
							} else if (f.contains("://") || f.is_absolute_path()) {
								return nullptr;
							}
							f = f.trim_prefix("/").trim_suffix("/");
							if (f.is_empty()) {
								return p_root;
							}

							EditorFileSystemDirectory *dir = p_root;
							int start = 0;
							while (start < f.length()) {
								int slash = f.find_char('/', start);
								const String part = slash == -1 ? f.substr(start) : f.substr(start, slash - start);
								start = slash == -1 ? f.length() : slash + 1;
								if (part.is_empty() || part == ".") {
									continue;
								}
								EditorFileSystemDirectory *next = nullptr;
								for (int i = 0; i < dir->get_subdir_count(); i++) {
									EditorFileSystemDirectory *sub = dir->get_subdir(i);
									if (sub->get_name().nocasecmp_to(part) == 0) {
										next = sub;
										break;
									}
								}
								if (!next) {
									return nullptr;
								}
								dir = next;
							}
							return dir;
						}

						void EditorSceneTabs::_update_scene_open_list() {
							PopupMenu *popup = scene_tab_add->get_popup();
							popup->clear();
							popup->reset_size();

							popup->add_icon_shortcut(get_editor_theme_icon(SNAME("Add")), ED_GET_SHORTCUT("editor/new_scene"));
							popup->set_item_text(-1, TTR("New Scene"));
							popup->add_separator();

							EditorFileSystem *efs = EditorFileSystem::get_singleton();
							EditorFileSystemDirectory *root = efs ? efs->get_filesystem() : nullptr;
							if (!efs || efs->is_scanning() || !root) {
								popup->add_item(TTR("FileSystem is scanning..."));
								popup->set_item_disabled(-1, true);
								return;
							}

							const PackedStringArray scan_folders = GLOBAL_GET("editor/scene_tabs/scene_scan_folders");
							HashSet<String> seen;
							Vector<String> scenes;
							Vector<String> folder_names;

							for (const String &entry : scan_folders) {
								const String trimmed = entry.strip_edges();
								if (trimmed.is_empty()) {
									continue;
								}
								if (trimmed.contains_char('/') || trimmed.contains_char('\\')) {
										if (EditorFileSystemDirectory *dir = _find_dir_nocase(root, trimmed)) {
											_collect_scenes(dir, dir->get_path(), nullptr, seen, scenes);
										}
									} else {
										folder_names.push_back(trimmed);
									}
								}

								if (!folder_names.is_empty()) {
									_collect_scenes(root, root->get_path(), &folder_names, seen, scenes);
								}

								if (scenes.is_empty()) {
									popup->add_item(TTR("No .tscn scenes found."));
									popup->set_item_disabled(-1, true);
									return;
								}

								scenes.sort_custom<FileNoCaseComparator>();
								const Ref<Texture2D> scene_icon = get_editor_theme_icon(SNAME("PackedScene"));
								for (int i = 0; i < scenes.size(); i++) {
									const String &path = scenes[i];
									popup->add_icon_item(scene_icon, path.trim_prefix("res://"), i);
									popup->set_item_metadata(-1, path);
								}
							}

							void EditorSceneTabs::_scene_open_selected(int p_index) {
								PopupMenu *popup = scene_tab_add->get_popup();
								if (p_index < 0 || p_index >= popup->get_item_count() || popup->is_item_disabled(p_index) || popup->is_item_separator(p_index)) {
									return;
								}

								const Variant meta = popup->get_item_metadata(p_index);
								popup->clear();
								if (p_index == 0) {
									EditorNode::get_singleton()->trigger_menu_option(EditorNode::SCENE_NEW_SCENE, false);
								} else if (meta.get_type() == Variant::STRING) {
									const String path = meta;
									if (!path.is_empty()) {
										EditorNode::get_singleton()->open_scene(path);
									}
								}
							}

							void EditorSceneTabs::_update_scene_list() {
								PopupMenu *popup = scene_list->get_popup();
								popup->clear();

								for (int i = 0; i < scene_tabs->get_tab_count(); i++) {
									popup->add_item(scene_tabs->get_tab_title(i), i);
									popup->set_item_icon(i, scene_tabs->get_tab_icon(i));
								}
							}

							void EditorSceneTabs::update_scene_tabs() {
								static bool menu_initialized = false;
								tab_preview_panel->hide();

								if (menu_initialized && scene_tabs->get_tab_count() == EditorNode::get_editor_data().get_edited_scene_count()) {
									_update_tab_titles();
									return;
								}
								menu_initialized = true;

								if (NativeMenu::get_singleton()->has_feature(NativeMenu::FEATURE_GLOBAL_MENU)) {
									RID dock_rid = NativeMenu::get_singleton()->get_system_menu(NativeMenu::DOCK_MENU_ID);
									NativeMenu::get_singleton()->clear(dock_rid);
								}

								scene_tabs->set_block_signals(true);
								scene_tabs->set_tab_count(EditorNode::get_editor_data().get_edited_scene_count());
								scene_tabs->set_block_signals(false);

								if (NativeMenu::get_singleton()->has_feature(NativeMenu::FEATURE_GLOBAL_MENU)) {
									RID dock_rid = NativeMenu::get_singleton()->get_system_menu(NativeMenu::DOCK_MENU_ID);
									for (int i = 0; i < EditorNode::get_editor_data().get_edited_scene_count(); i++) {
										int global_menu_index = NativeMenu::get_singleton()->add_item(dock_rid, EditorNode::get_editor_data().get_scene_title(i), callable_mp(this, &EditorSceneTabs::_global_menu_scene), Callable(), i);
										scene_tabs->set_tab_metadata(i, global_menu_index);
									}
									NativeMenu::get_singleton()->add_separator(dock_rid);
									NativeMenu::get_singleton()->add_item(dock_rid, TTR("New Window"), callable_mp(this, &EditorSceneTabs::_global_menu_new_window));
								}

								_update_tab_titles();
							}

							void EditorSceneTabs::_update_tab_titles() {
								bool show_rb = EDITOR_GET("interface/scene_tabs/show_script_button");
								const String main_scene_path = ResourceUID::ensure_path(GLOBAL_GET("application/run/main_scene"));

								// Get all scene names, which may be ambiguous.
								Vector<String> disambiguated_scene_names;
								Vector<String> full_path_names;
								for (int i = 0; i < EditorNode::get_editor_data().get_edited_scene_count(); i++) {
									disambiguated_scene_names.append(EditorNode::get_editor_data().get_scene_title(i));
									full_path_names.append(EditorNode::get_editor_data().get_scene_path(i));
								}
								EditorNode::disambiguate_filenames(full_path_names, disambiguated_scene_names);

								Ref<Texture2D> script_icon = get_editor_theme_icon(SNAME("Script"));
								for (int i = 0; i < EditorNode::get_editor_data().get_edited_scene_count(); i++) {
									Node *type_node = EditorNode::get_editor_data().get_edited_scene_root(i);
									Ref<Texture2D> icon;
									if (type_node) {
										icon = EditorNode::get_singleton()->get_object_icon(type_node);
									}
									scene_tabs->set_tab_icon(i, icon);

									bool unsaved = EditorUndoRedoManager::get_singleton()->is_history_unsaved(EditorNode::get_editor_data().get_scene_history_id(i));
									scene_tabs->set_tab_title(i, disambiguated_scene_names[i] + (unsaved ? "(*)" : ""));

									if (!main_scene_path.is_empty() && main_scene_path == EditorNode::get_editor_data().get_scene_path(i)) {
										scene_tabs->set_font_color_override(i, TabBar::DRAW_DISABLED, get_theme_color(SNAME("accent_color"), EditorStringName(Editor)) * Color(1, 1, 1, 0.7));
										scene_tabs->set_font_color_override(i, TabBar::DRAW_NORMAL, get_theme_color(SNAME("accent_color"), EditorStringName(Editor)) * Color(1, 1, 1, 0.7));
										scene_tabs->set_font_color_override(i, TabBar::DRAW_HOVER, get_theme_color(SNAME("accent_color"), EditorStringName(Editor)));
										scene_tabs->set_font_color_override(i, TabBar::DRAW_PRESSED, get_theme_color(SNAME("accent_color"), EditorStringName(Editor)));
									} else {
										scene_tabs->set_font_color_override(i, TabBar::DRAW_DISABLED, get_theme_color(SNAME("font_disabled_color"), SNAME("TabBar")));
										scene_tabs->set_font_color_override(i, TabBar::DRAW_NORMAL, get_theme_color(SNAME("font_unselected_color"), SNAME("TabBar")));
										scene_tabs->set_font_color_override(i, TabBar::DRAW_HOVER, get_theme_color(SNAME("font_hovered_color"), SNAME("TabBar")));
										scene_tabs->set_font_color_override(i, TabBar::DRAW_PRESSED, get_theme_color(SNAME("font_selected_color"), SNAME("TabBar")));
									}

									if (NativeMenu::get_singleton()->has_feature(NativeMenu::FEATURE_GLOBAL_MENU)) {
										RID dock_rid = NativeMenu::get_singleton()->get_system_menu(NativeMenu::DOCK_MENU_ID);
										int global_menu_index = scene_tabs->get_tab_metadata(i);
										NativeMenu::get_singleton()->set_item_text(dock_rid, global_menu_index, EditorNode::get_editor_data().get_scene_title(i) + (unsaved ? "(*)" : ""));
										NativeMenu::get_singleton()->set_item_tag(dock_rid, global_menu_index, i);
									}

									if (show_rb && EditorNode::get_editor_data().get_scene_root_script(i).is_valid()) {
										scene_tabs->set_tab_button_icon(i, script_icon);
									} else {
										scene_tabs->set_tab_button_icon(i, nullptr);
									}
								}

								int current_tab = EditorNode::get_editor_data().get_edited_scene();
								if (scene_tabs->get_tab_count() > 0 && scene_tabs->get_current_tab() != current_tab) {
									scene_tabs->set_block_signals(true);
									scene_tabs->set_current_tab(current_tab);
									scene_tabs->set_block_signals(false);
								}

								_scene_tabs_resized();
							}

							void EditorSceneTabs::_scene_tabs_resized() {
								const Size2 add_button_size = Size2(scene_tab_add->get_minimum_size().x, scene_tabs->get_size().y);
								if (scene_tabs->get_offset_buttons_visible()) {
									// Move the add button to a fixed position.
									if (scene_tab_add->get_parent() == scene_tabs) {
										scene_tabs->remove_child(scene_tab_add);
										scene_tab_add_ph->add_child(scene_tab_add);
									}
									scene_tab_add->set_rect(Rect2(Point2(), add_button_size));
								} else {
									// Move the add button to be after the last tab.
									if (scene_tab_add->get_parent() == scene_tab_add_ph) {
										scene_tab_add_ph->remove_child(scene_tab_add);
										scene_tabs->add_child(scene_tab_add);
									}

									if (scene_tabs->get_tab_count() == 0) {
										scene_tab_add->set_rect(Rect2(Point2(), add_button_size));
										return;
									}

									Rect2 last_tab = scene_tabs->get_tab_rect(scene_tabs->get_tab_count() - 1);
									int hsep = scene_tabs->get_theme_constant(SNAME("h_separation"));
									if (scene_tabs->is_layout_rtl()) {
										scene_tab_add->set_rect(Rect2(Point2(last_tab.position.x - add_button_size.x - hsep, last_tab.position.y), add_button_size));
									} else {
										scene_tab_add->set_rect(Rect2(Point2(last_tab.position.x + last_tab.size.width + hsep, last_tab.position.y), add_button_size));
									}
								}
							}

							void EditorSceneTabs::_tab_preview_done(const String &p_path, const Ref<Texture2D> &p_preview, const Ref<Texture2D> &p_small_preview, int p_tab) {
								if (p_preview.is_valid()) {
									tab_preview->set_texture(p_preview);

									Rect2 rect = scene_tabs->get_tab_rect(p_tab);
									rect.position += scene_tabs->get_global_position();
									tab_preview_panel->set_global_position(rect.position + Vector2(0, rect.size.height));
									tab_preview_panel->show();
								}
							}

							Dictionary EditorSceneTabs::_get_context_data(int p_current_tab) {
								EditorContextMenuPlugin::OptionsData context_data;
								context_data["selected_scene"] = (p_current_tab >= 0 ? EditorNode::get_editor_data().get_scene_path(p_current_tab) : String());
								return context_data;
							}

							void EditorSceneTabs::_global_menu_scene(const Variant &p_tag) {
								int idx = (int)p_tag;
								scene_tabs->set_current_tab(idx);
							}

							void EditorSceneTabs::_global_menu_new_window(const Variant &p_tag) {
								if (OS::get_singleton()->get_main_loop()) {
									List<String> args;
									args.push_back("-p");
									OS::get_singleton()->create_instance(args);
								}
							}

							void EditorSceneTabs::shortcut_input(const Ref<InputEvent> &p_event) {
								ERR_FAIL_COND(p_event.is_null());
								if (!p_event->is_pressed() || p_event->is_echo()) {
									return;
								}

								if (ED_IS_SHORTCUT("editor/next_tab", p_event)) {
									int next_tab = EditorNode::get_editor_data().get_edited_scene() + 1;
									next_tab %= EditorNode::get_editor_data().get_edited_scene_count();
									set_current_tab(next_tab);
									accept_event();
								} else if (ED_IS_SHORTCUT("editor/prev_tab", p_event)) {
									int next_tab = EditorNode::get_editor_data().get_edited_scene() - 1;
									next_tab = next_tab >= 0 ? next_tab : EditorNode::get_editor_data().get_edited_scene_count() - 1;
									set_current_tab(next_tab);
									accept_event();
								} else {
									const Callable custom_callback = EditorContextMenuPluginManager::get_singleton()->match_custom_shortcut(EditorContextMenuPlugin::CONTEXT_SLOT_SCENE_TABS, p_event);
									if (custom_callback.is_valid()) {
#ifndef DISABLE_DEPRECATED
										if (p_event->get_meta("_legacy_shortcut", false)) {
											EditorContextMenuPluginManager::get_singleton()->invoke_callback(custom_callback, last_hovered_tab >= 0 ? EditorNode::get_editor_data().get_scene_path(last_hovered_tab) : String());
											accept_event();
											return;
										}
#endif
										EditorContextMenuPluginManager::get_singleton()->invoke_callback(custom_callback, EditorSceneTabs::_get_context_data(get_current_tab()));
										accept_event();
									}
								}
							}

							void EditorSceneTabs::add_extra_button(Button * p_button) {
								tabbar_container->add_child(p_button);
							}

							void EditorSceneTabs::set_current_tab(int p_tab) {
								scene_tabs->set_current_tab(p_tab);
							}

							int EditorSceneTabs::get_current_tab() const {
								return scene_tabs->get_current_tab();
							}

							void EditorSceneTabs::_project_settings_changed() {
								if (ProjectSettings::get_singleton()->check_changed_settings_in_group("application/run/main_scene")) {
									update_scene_tabs();
								}
							}

							void EditorSceneTabs::_bind_methods() {
								ADD_SIGNAL(MethodInfo("tab_changed", PropertyInfo(Variant::INT, "tab_index")));
								ADD_SIGNAL(MethodInfo("tab_closed", PropertyInfo(Variant::INT, "tab_index")));
							}

							EditorSceneTabs::EditorSceneTabs() {
								singleton = this;

								set_process_shortcut_input(true);
								set_process_unhandled_key_input(true);

								tabbar_panel = memnew(PanelContainer);
								add_child(tabbar_panel);
								tabbar_container = memnew(HBoxContainer);
								tabbar_panel->add_child(tabbar_container);

								scene_tabs = memnew(TabBar);
								scene_tabs->add_tab("unsaved");
								scene_tabs->set_tab_close_display_policy((TabBar::CloseButtonDisplayPolicy)EDITOR_GET("interface/scene_tabs/display_close_button").operator int());
								scene_tabs->set_max_tab_width(int(EDITOR_GET("interface/scene_tabs/maximum_width")) * EDSCALE);
								scene_tabs->set_drag_to_rearrange_enabled(true);
								scene_tabs->set_auto_translate_mode(AUTO_TRANSLATE_MODE_DISABLED);
								scene_tabs->set_h_size_flags(Control::SIZE_EXPAND_FILL);
								tabbar_container->add_child(scene_tabs);

								scene_tabs->connect("tab_changed", callable_mp(this, &EditorSceneTabs::_scene_tab_changed));
								scene_tabs->connect("tab_button_pressed", callable_mp(this, &EditorSceneTabs::_scene_tab_script_edited));
								scene_tabs->connect("tab_close_pressed", callable_mp(this, &EditorSceneTabs::_scene_tab_closed));
								scene_tabs->connect("tab_hovered", callable_mp(this, &EditorSceneTabs::_scene_tab_hovered));
								scene_tabs->connect(SceneStringName(mouse_exited), callable_mp(this, &EditorSceneTabs::_scene_tab_exit));
								scene_tabs->connect(SceneStringName(gui_input), callable_mp(this, &EditorSceneTabs::_scene_tab_input));
								scene_tabs->connect("active_tab_rearranged", callable_mp(this, &EditorSceneTabs::_reposition_active_tab));
								scene_tabs->connect(SceneStringName(resized), callable_mp(this, &EditorSceneTabs::_scene_tabs_resized), CONNECT_DEFERRED);

								scene_tabs_context_menu = memnew(PopupMenu);
								tabbar_container->add_child(scene_tabs_context_menu);
								scene_tabs_context_menu->connect(SceneStringName(id_pressed), callable_mp(EditorNode::get_singleton(), &EditorNode::trigger_menu_option).bind(false));
								scene_tabs_context_menu->connect(SceneStringName(id_pressed), callable_mp(this, &EditorSceneTabs::_custom_menu_option));

								scene_tab_add = memnew(MenuButton);
								scene_tab_add->set_flat(true);
								scene_tab_add->set_auto_translate_mode(AUTO_TRANSLATE_MODE_ALWAYS);
								scene_tab_add->set_tooltip_text(TTRC("Add a new scene or open an existing scene."));
								scene_tab_add->set_accessibility_name(TTRC("Add or Open Scene"));
								scene_tab_add->get_popup()->set_auto_translate_mode(AUTO_TRANSLATE_MODE_DISABLED);
								scene_tab_add->get_popup()->set_search_bar_enabled(true);
								scene_tab_add->get_popup()->set_search_bar_min_item_count(10);
								scene_tab_add->get_popup()->connect("about_to_popup", callable_mp(this, &EditorSceneTabs::_update_scene_open_list));
								scene_tab_add->get_popup()->connect("index_pressed", callable_mp(this, &EditorSceneTabs::_scene_open_selected));
								scene_tabs->add_child(scene_tab_add);

								scene_tab_add_ph = memnew(Control);
								scene_tab_add_ph->set_mouse_filter(Control::MOUSE_FILTER_IGNORE);
								scene_tab_add_ph->set_custom_minimum_size(scene_tab_add->get_minimum_size());
								tabbar_container->add_child(scene_tab_add_ph);

								scene_list = memnew(MenuButton);
								scene_list->set_flat(false);
								scene_list->set_theme_type_variation("FlatMenuButton");
								scene_list->set_accessibility_name(TTRC("Show Opened Scenes List"));
								scene_list->set_shortcut(ED_SHORTCUT("editor/show_opened_scenes_list", TTRC("Show Opened Scenes List"), KeyModifierMask::ALT | Key::T));
								scene_list->get_popup()->set_auto_translate_mode(AUTO_TRANSLATE_MODE_DISABLED);
								scene_list->get_popup()->set_search_bar_enabled(true);
								scene_list->get_popup()->set_search_bar_min_item_count(10);
								scene_list->get_popup()->connect("about_to_popup", callable_mp(this, &EditorSceneTabs::_update_scene_list));
								scene_list->get_popup()->connect(SceneStringName(id_pressed), callable_mp(this, &EditorSceneTabs::set_current_tab));
								tabbar_container->add_child(scene_list);

								// On-hover tab preview.

								Control *tab_preview_anchor = memnew(Control);
								tab_preview_anchor->set_mouse_filter(Control::MOUSE_FILTER_IGNORE);
								add_child(tab_preview_anchor);

								tab_preview_panel = memnew(Panel);
								tab_preview_panel->set_size(Size2(100, 100) * EDSCALE);
								tab_preview_panel->hide();
								tab_preview_panel->set_self_modulate(Color(1, 1, 1, 0.7));
								tab_preview_anchor->add_child(tab_preview_panel);

								tab_preview = memnew(TextureRect);
								tab_preview->set_stretch_mode(TextureRect::STRETCH_KEEP_ASPECT_CENTERED);
								tab_preview->set_size(Size2(96, 96) * EDSCALE);
								tab_preview->set_position(Point2(2, 2) * EDSCALE);
								tab_preview_panel->add_child(tab_preview);

								ProjectSettings::get_singleton()->connect("settings_changed", callable_mp(this, &EditorSceneTabs::_project_settings_changed));
							}
