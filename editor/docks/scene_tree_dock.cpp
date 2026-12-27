/**************************************************************************/
/*  scene_tree_dock.cpp                                                   */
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

#include "scene_tree_dock.h"

#include "core/config/project_settings.h"
#include "core/input/input.h"
#include "core/io/resource_loader.h"
#include "core/io/resource_saver.h"
#include "core/object/callable_mp.h"
#include "core/object/class_db.h"
#include "core/os/keyboard.h"
#include "editor/animation/animation_player_editor_plugin.h"
#include "editor/debugger/editor_debugger_node.h"
#include "editor/docks/filesystem_dock.h"
#include "editor/docks/groups_dock.h"
#include "editor/docks/inspector_dock.h"
#include "editor/docks/signals_dock.h"
#include "editor/editor_main_screen.h"
#include "editor/editor_node.h"
#include "editor/editor_string_names.h"
#include "editor/editor_undo_redo_manager.h"
#include "editor/file_system/editor_file_system.h"
#include "editor/file_system/editor_paths.h"
#include "editor/gui/editor_file_dialog.h"
#include "editor/gui/editor_quick_open_dialog.h"
#include "editor/inspector/editor_context_menu_plugin.h"
#include "editor/inspector/multi_node_edit.h"
#include "editor/scene/3d/node_3d_editor_plugin.h"
#include "editor/scene/3d/node_3d_editor_viewport.h"
#include "editor/scene/canvas_item_editor_plugin.h"
#include "editor/scene/rename_dialog.h"
#include "editor/scene/reparent_dialog.h"
#include "editor/script/script_editor_plugin.h"
#include "editor/settings/editor_command_palette.h"
#include "editor/settings/editor_feature_profile.h"
#include "editor/settings/editor_settings.h"
#include "editor/shader/shader_create_dialog.h"
#include "editor/themes/editor_scale.h"
#include "scene/2d/node_2d.h"
#include "scene/animation/animation_tree.h"
#include "scene/audio/audio_stream_player.h"
#include "scene/gui/box_container.h"
#include "scene/gui/check_box.h"
#include "scene/gui/panel_container.h"
#include "scene/main/missing_node.h"
#include "scene/main/scene_tree.h"
#include "scene/property_utils.h"
#include "scene/resources/packed_scene.h"
#include "scene/resources/style_box_flat.h"
#include "servers/display/display_server.h"

void SceneTreeDock::_nodes_drag_begin() {
	pending_click_select = nullptr;
	edited_object_at_drag_start = InspectorDock::get_inspector_singleton()->get_edited_object();
	scene_tree_drag_active = true;
}

void SceneTreeDock::_quick_open(const String &p_file_path) {
	List<Node *> selection = editor_selection->get_top_selected_node_list();
	if (selection.is_empty()) {
		instantiate_scenes({ p_file_path }, nullptr);
	} else {
		for (Node *node : selection) {
			instantiate_scenes({ p_file_path }, node);
		}
	}
}

static void _restore_treeitem_custom_color(TreeItem *p_item) {
	if (!p_item) {
		return;
	}
	Color custom_color = p_item->get_meta(SNAME("custom_color"), Color(0, 0, 0, 0));
	if (custom_color != Color(0, 0, 0, 0)) {
		p_item->set_custom_color(0, custom_color);
	} else {
		p_item->clear_custom_color(0);
	}
}

void SceneTreeDock::_inspect_hovered_node() {
	Tree *tree = scene_tree->get_scene_tree();
	if (!tree->get_rect().has_point(tree->get_local_mouse_position())) {
		return;
	}

	const NodePath np = edited_scene->get_path_to(node_hovered_now);
	TreeItem *item = tree->get_item_with_metadata(np);

	_restore_treeitem_custom_color(tree_item_inspected);
	tree_item_inspected = item;

	if (item) {
		Color accent_color = get_theme_color(SNAME("accent_color"), EditorStringName(Editor));
		tree_item_inspected->set_custom_color(0, accent_color);
	}

	EditorSelectionHistory *editor_history = EditorNode::get_singleton()->get_editor_selection_history();
	editor_history->add_object(node_hovered_now->get_instance_id());
	InspectorDock::get_inspector_singleton()->edit(node_hovered_now);
	InspectorDock::get_inspector_singleton()->propagate_notification(NOTIFICATION_DRAG_BEGIN); // Enable inspector drag preview after it updated.
	InspectorDock::get_singleton()->update(node_hovered_now);
	EditorNode::get_singleton()->hide_unused_editors();
}

void SceneTreeDock::_handle_hover_to_inspect() {
	Tree *tree = scene_tree->get_scene_tree();
	TreeItem *item = tree->get_item_at_position(tree->get_local_mouse_position());

	if (item) {
		const NodePath &np = item->get_metadata(0);
		node_hovered_now = edited_scene->get_node_or_null(np);
		if (node_hovered_previously != node_hovered_now) {
			inspect_hovered_node_delay->start();
		}
		node_hovered_previously = node_hovered_now;
	} else {
		_reset_hovering_timer();
	}
}

void SceneTreeDock::_reset_hovering_timer() {
	if (!inspect_hovered_node_delay->is_stopped()) {
		inspect_hovered_node_delay->stop();
	}
	node_hovered_previously = nullptr;
}

void SceneTreeDock::input(const Ref<InputEvent> &p_event) {
	ERR_FAIL_COND(p_event.is_null());

	Ref<InputEventMouseButton> mb = p_event;

	if (mb.is_valid() && mb->get_button_index() == MouseButton::LEFT) {
		Tree *tree = scene_tree->get_scene_tree();
		if (mb->is_pressed() && tree->get_rect().has_point(tree->get_local_mouse_position())) {
			tree_clicked = true;
		} else if (!mb->is_pressed()) {
			tree_clicked = false;
		}

		if (!mb->is_pressed() && pending_click_select) {
			_push_item(pending_click_select);
			pending_click_select = nullptr;
		}
	}

	Ref<InputEventMouseMotion> mm = p_event;
	bool tree_hovered = false;
	if (mm.is_valid()) {
		Tree *tree = scene_tree->get_scene_tree();
		tree_hovered = tree->get_rect().has_point(tree->get_local_mouse_position());
	}

	if ((tree_clicked || tree_hovered) && get_viewport()->gui_is_dragging()) {
		_handle_hover_to_inspect();
	}
}

void SceneTreeDock::shortcut_input(const Ref<InputEvent> &p_event) {
	ERR_FAIL_COND(p_event.is_null());

	Control *focus_owner = get_viewport()->gui_get_focus_owner();
	if (focus_owner && focus_owner->is_text_field()) {
		return;
	}

	if (!p_event->is_pressed()) {
		return;
	}

	// These shortcuts allow echo events for continuous execution.
	if (ED_IS_SHORTCUT("scene_tree/duplicate", p_event)) {
		_tool_selected(TOOL_DUPLICATE);
	} else if (ED_IS_SHORTCUT("scene_tree/move_up", p_event)) {
		_tool_selected(TOOL_MOVE_UP);
	} else if (ED_IS_SHORTCUT("scene_tree/move_down", p_event)) {
		_tool_selected(TOOL_MOVE_DOWN);
	} else if (ED_IS_SHORTCUT("scene_tree/move_left", p_event)) {
		_tool_selected(TOOL_MOVE_LEFT);
	} else if (ED_IS_SHORTCUT("scene_tree/move_right", p_event)) {
		_tool_selected(TOOL_MOVE_RIGHT);
	} else if (ED_IS_SHORTCUT("scene_tree/paste_node", p_event)) {
		_tool_selected(TOOL_PASTE);
	} else if (ED_IS_SHORTCUT("scene_tree/paste_node_as_sibling", p_event)) {
		_tool_selected(TOOL_PASTE_AS_SIBLING);
	}

	if (p_event->is_echo()) {
		return;
	}

	if (ED_IS_SHORTCUT("scene_tree/rename", p_event)) {
		// Prevent renaming if a button or a range is focused
		// to avoid conflict with Enter shortcut on macOS.
		if (focus_owner && (Object::cast_to<BaseButton>(focus_owner) || Object::cast_to<Range>(focus_owner))) {
			return;
		}
		if (!scene_tree->is_visible_in_tree()) {
			return;
		}
		_tool_selected(TOOL_RENAME);
	} else if (ED_IS_SHORTCUT("scene_tree/batch_rename", p_event)) {
		_tool_selected(TOOL_BATCH_RENAME);
	} else if (ED_IS_SHORTCUT("scene_tree/add_child_node", p_event)) {
		_tool_selected(TOOL_NEW);
	} else if (ED_IS_SHORTCUT("scene_tree/instantiate_scene", p_event)) {
		_tool_selected(TOOL_INSTANTIATE);
	} else if (ED_IS_SHORTCUT("scene_tree/expand_collapse_all", p_event)) {
		_tool_selected(TOOL_EXPAND_COLLAPSE);
	} else if (ED_IS_SHORTCUT("scene_tree/cut_node", p_event)) {
		_tool_selected(TOOL_CUT);
	} else if (ED_IS_SHORTCUT("scene_tree/copy_node", p_event)) {
		_tool_selected(TOOL_COPY);
	} else if (ED_IS_SHORTCUT("scene_tree/paste_node_as_replacement", p_event)) {
		_tool_selected(TOOL_PASTE_AS_REPLACEMENT);
	} else if (ED_IS_SHORTCUT("scene_tree/change_node_type", p_event)) {
		_tool_selected(TOOL_CHANGE_TYPE);
	} else if (ED_IS_SHORTCUT("scene_tree/attach_script", p_event)) {
		_tool_selected(TOOL_ATTACH_SCRIPT);
	} else if (ED_IS_SHORTCUT("scene_tree/extend_script", p_event)) {
		_tool_selected(TOOL_EXTEND_SCRIPT);
	} else if (ED_IS_SHORTCUT("scene_tree/detach_script", p_event)) {
		_tool_selected(TOOL_DETACH_SCRIPT);
	} else if (ED_IS_SHORTCUT("scene_tree/reparent", p_event)) {
		_tool_selected(TOOL_REPARENT);
	} else if (ED_IS_SHORTCUT("scene_tree/reparent_to_new_node", p_event)) {
		_tool_selected(TOOL_REPARENT_TO_NEW_NODE);
	} else if (ED_IS_SHORTCUT("scene_tree/make_root", p_event)) {
		_tool_selected(TOOL_MAKE_ROOT);
	} else if (ED_IS_SHORTCUT("scene_tree/save_branch_as_scene", p_event)) {
		_tool_selected(TOOL_NEW_SCENE_FROM);
	} else if (ED_IS_SHORTCUT("scene_tree/delete_no_confirm", p_event)) {
		_tool_selected(TOOL_ERASE, true);
	} else if (ED_IS_SHORTCUT("scene_tree/copy_node_path", p_event)) {
		_tool_selected(TOOL_COPY_NODE_PATH);
	} else if (ED_IS_SHORTCUT("scene_tree/show_in_file_system", p_event)) {
		_tool_selected(TOOL_SHOW_IN_FILE_SYSTEM);
	} else if (ED_IS_SHORTCUT("scene_tree/show_in_file_system_inherited", p_event)) {
		_tool_selected(TOOL_SHOW_IN_FILE_SYSTEM_INHERITED);
	} else if (ED_IS_SHORTCUT("scene_tree/toggle_unique_name", p_event)) {
		_tool_selected(TOOL_TOGGLE_SCENE_UNIQUE_NAME);
	} else if (ED_IS_SHORTCUT("scene_tree/toggle_editable_children", p_event)) {
		_tool_selected(TOOL_SCENE_EDITABLE_CHILDREN);
	} else if (ED_IS_SHORTCUT("scene_tree/open_scene_in_editor", p_event)) {
		_tool_selected(TOOL_SCENE_OPEN);
	} else if (ED_IS_SHORTCUT("scene_tree/delete", p_event)) {
		_tool_selected(TOOL_ERASE);
	} else {
		const Callable custom_callback = EditorContextMenuPluginManager::get_singleton()->match_custom_shortcut(EditorContextMenuPlugin::CONTEXT_SLOT_SCENE_TREE, p_event);
		if (custom_callback.is_valid()) {
			EditorContextMenuPlugin::OptionsData context_data = SceneTreeDock::_get_context_data(editor_selection->get_top_selected_node_list());

#ifndef DISABLE_DEPRECATED
			if (p_event->get_meta("_legacy_shortcut", false)) {
				EditorContextMenuPluginManager::get_singleton()->invoke_callback(custom_callback, context_data["selected_nodes"]);
				accept_event();
				return;
			}
#endif
			EditorContextMenuPluginManager::get_singleton()->invoke_callback(custom_callback, context_data);
		} else {
			return;
		}
	}

	// Tool selection was successful, accept the event to stop propagation.
	accept_event();
}

void SceneTreeDock::_scene_tree_gui_input(Ref<InputEvent> p_event) {
	Ref<InputEventKey> key = p_event;

	if (key.is_null() || !key->is_pressed() || key->is_echo()) {
		return;
	}

	if (ED_IS_SHORTCUT("editor/open_search", p_event)) {
		filter->grab_focus();
		filter->select_all();
		accept_event();
	} else if (ED_IS_SHORTCUT("scene_tree/open_scene_in_editor", p_event)) {
		_tool_selected(TOOL_SCENE_OPEN);
		accept_event();
	}
}

void SceneTreeDock::_scene_tree_draw() {
	if (highlighted_item.is_null()) {
		return;
	}
	Tree *tree = scene_tree->get_scene_tree();
	TreeItem *item = ObjectDB::get_instance<TreeItem>(highlighted_item);
	if (!item || item->get_tree() != tree) {
		return;
	}
	Rect2 rect = tree->get_item_rect(item);
	constexpr float shrink = 4;
	rect.position.x += EDSCALE_RND(shrink);
	rect.size.x -= EDSCALE_RND(shrink * 2);
	theme_cache.item_highlight->set_border_color(Color(theme_cache.item_highlight->get_border_color(), MIN(highlight_timer, 1.0)));
	tree->draw_style_box(theme_cache.item_highlight, rect);
}

void SceneTreeDock::_scene_tree_item_selected() {
	if (highlighted_item.is_null()) {
		return;
	}
	TreeItem *item = ObjectDB::get_instance<TreeItem>(highlighted_item);
	if (item && scene_tree->get_scene_tree()->get_selected() == item) {
		_cancel_highlight();
	}
}

void SceneTreeDock::instantiate(const String &p_file) {
	Vector<String> scenes;
	scenes.push_back(p_file);
	instantiate_scenes(scenes, scene_tree->get_selected());
}

void SceneTreeDock::instantiate_scenes(const Vector<String> &p_files, Node *p_parent) {
	Node *parent = p_parent;

	if (!parent) {
		parent = scene_tree->get_selected();
	}

	if (!parent) {
		parent = edited_scene;
	}

	if (!parent) {
		if (p_files.size() == 1) {
			accept->set_text(TTR("No parent to instantiate a child at."));
		} else {
			accept->set_text(TTR("No parent to instantiate the scenes at."));
		}
		accept->popup_centered();
		return;
	};

	_perform_instantiate_scenes(p_files, parent, -1);
}

void SceneTreeDock::_perform_instantiate_scenes(const Vector<String> &p_files, Node *p_parent, int p_pos) {
	ERR_FAIL_NULL(p_parent);

	Vector<Node *> instances;

	bool error = false;

	for (int i = 0; i < p_files.size(); i++) {
		Ref<PackedScene> sdata = ResourceLoader::load(p_files[i]);
		if (sdata.is_null()) {
			current_option = -1;
			accept->set_text(vformat(TTR("Error loading scene from %s"), p_files[i]));
			accept->popup_centered();
			error = true;
			break;
		}

		Node *instantiated_scene = sdata->instantiate(PackedScene::GEN_EDIT_STATE_INSTANCE);
		if (!instantiated_scene) {
			current_option = -1;
			accept->set_text(vformat(TTR("Error instantiating scene from %s"), p_files[i]));
			accept->popup_centered();
			error = true;
			break;
		}

		if (!edited_scene->get_scene_file_path().is_empty()) {
			if (_cyclical_dependency_exists(edited_scene->get_scene_file_path(), instantiated_scene)) {
				accept->set_text(vformat(TTR("Cannot instantiate the scene '%s' because the current scene exists within one of its nodes."), p_files[i]));
				callable_mp((Window *)accept, &Window::popup_centered).call_deferred(Size2i());
				error = true;
				break;
			}
		}

		instantiated_scene->set_scene_file_path(ProjectSettings::get_singleton()->localize_path(p_files[i]));

		instances.push_back(instantiated_scene);
	}

	if (error) {
		for (int i = 0; i < instances.size(); i++) {
			memdelete(instances[i]);
		}
		return;
	}

	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	undo_redo->create_action_for_history(TPL(instances.size(), TTR("Instantiate Scene"), TTR("Instantiate Scenes")), editor_data->get_current_edited_scene_history_id(), UndoRedo::MERGE_ALL);
	undo_redo->add_do_method(editor_selection, "clear");

	for (int i = 0; i < instances.size(); i++) {
		Node *instantiated_scene = instances[i];

		undo_redo->add_do_method(p_parent, "add_child", instantiated_scene, true);
		if (p_pos >= 0) {
			undo_redo->add_do_method(p_parent, "move_child", instantiated_scene, p_pos + i);
		}
		undo_redo->add_do_method(instantiated_scene, "set_owner", edited_scene);
		undo_redo->add_do_method(editor_selection, "add_node", instantiated_scene);
		undo_redo->add_do_reference(instantiated_scene);
		undo_redo->add_undo_method(p_parent, "remove_child", instantiated_scene);

		String new_name = p_parent->validate_child_name(instantiated_scene);
		EditorDebuggerNode *ed = EditorDebuggerNode::get_singleton();
		undo_redo->add_do_method(ed, "live_debug_instantiate_node", edited_scene->get_path_to(p_parent), p_files[i], new_name);
		undo_redo->add_undo_method(ed, "live_debug_remove_node", NodePath(String(edited_scene->get_path_to(p_parent)).path_join(new_name)));
	}

	undo_redo->commit_action();
	_push_item(instances[instances.size() - 1]);
}

void SceneTreeDock::_perform_create_audio_stream_players(const Vector<String> &p_files, Node *p_parent, int p_pos) {
	ERR_FAIL_NULL(p_parent);

	StringName node_type = "AudioStreamPlayer";
	if (Input::get_singleton()->is_key_pressed(Key::SHIFT)) {
		if (Object::cast_to<Node2D>(p_parent)) {
			node_type = "AudioStreamPlayer2D";
		} else if (Object::cast_to<Node3D>(p_parent)) {
			node_type = "AudioStreamPlayer3D";
		}
	}

	Vector<Node *> nodes;
	bool error = false;

	for (const String &path : p_files) {
		Ref<AudioStream> stream = ResourceLoader::load(path);
		if (stream.is_null()) {
			current_option = -1;
			accept->set_text(vformat(TTR("Error loading audio stream from %s"), path));
			accept->popup_centered();
			error = true;
			break;
		}

		Node *player = Object::cast_to<Node>(ClassDB::instantiate(node_type));
		player->set("stream", stream);

		// Adjust casing according to project setting. The file name is expected to be in snake_case, but will work for others.
		const String &node_name = Node::adjust_name_casing(path.get_file().get_basename());
		if (!node_name.is_empty()) {
			player->set_name(node_name);
		}

		nodes.push_back(player);
	}

	if (error) {
		for (Node *node : nodes) {
			memdelete(node);
		}
		return;
	}

	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	undo_redo->create_action_for_history(TPL(nodes.size(), TTR("Create AudioStreamPlayer"), TTR("Create AudioStreamPlayers")), editor_data->get_current_edited_scene_history_id());
	undo_redo->add_do_method(editor_selection, "clear");

	for (int i = 0; i < nodes.size(); i++) {
		Node *node = nodes[i];

		undo_redo->add_do_method(p_parent, "add_child", node, true);
		if (p_pos >= 0) {
			undo_redo->add_do_method(p_parent, "move_child", node, p_pos + i);
		}
		undo_redo->add_do_method(node, "set_owner", edited_scene);
		undo_redo->add_do_method(editor_selection, "add_node", node);
		undo_redo->add_do_reference(node);
		undo_redo->add_undo_method(p_parent, "remove_child", node);

		String new_name = p_parent->validate_child_name(node);
		EditorDebuggerNode *ed = EditorDebuggerNode::get_singleton();
		undo_redo->add_do_method(ed, "live_debug_create_node", edited_scene->get_path_to(p_parent), node->get_class(), new_name);
		undo_redo->add_undo_method(ed, "live_debug_remove_node", NodePath(String(edited_scene->get_path_to(p_parent)).path_join(new_name)));
	}

	undo_redo->commit_action();
}

void SceneTreeDock::_replace_with_branch_scene(const String &p_file, Node *p_base) {
	// `move_child` + `get_index` doesn't really work for internal nodes.
	ERR_FAIL_COND_MSG(p_base->is_internal(), "Trying to replace internal node, this is not supported.");

	Ref<PackedScene> sdata = ResourceLoader::load(p_file);
	if (sdata.is_null()) {
		accept->set_text(vformat(TTR("Error loading scene from %s"), p_file));
		accept->popup_centered();
		return;
	}

	Node *instantiated_scene = sdata->instantiate(PackedScene::GEN_EDIT_STATE_INSTANCE);
	if (!instantiated_scene) {
		accept->set_text(vformat(TTR("Error instantiating scene from %s"), p_file));
		accept->popup_centered();
		return;
	}

	instantiated_scene->set_unique_name_in_owner(p_base->is_unique_name_in_owner());

	Node2D *copy_2d = Object::cast_to<Node2D>(instantiated_scene);
	Node2D *base_2d = Object::cast_to<Node2D>(p_base);
	if (copy_2d && base_2d) {
		copy_2d->set_position(base_2d->get_position());
		copy_2d->set_rotation(base_2d->get_rotation());
		copy_2d->set_scale(base_2d->get_scale());
	}

	Node3D *copy_3d = Object::cast_to<Node3D>(instantiated_scene);
	Node3D *base_3d = Object::cast_to<Node3D>(p_base);
	if (copy_3d && base_3d) {
		copy_3d->set_position(base_3d->get_position());
		copy_3d->set_rotation(base_3d->get_rotation());
		copy_3d->set_scale(base_3d->get_scale());
	}

	// Ensure that local signals are still connected.
	List<MethodInfo> signal_list;
	p_base->get_signal_list(&signal_list);
	for (const MethodInfo &meth : signal_list) {
		List<Object::Connection> connection_list;
		p_base->get_signal_connection_list(meth.name, &connection_list);

		List<Object::Connection> other;
		instantiated_scene->get_signal_connection_list(meth.name, &other);

		for (const Object::Connection &con : connection_list) {
			if (!(con.flags & Object::CONNECT_PERSIST)) {
				continue;
			}
			// May be already connected if the connection was saved with the scene.
			bool already_connected = false; // Can't use is_connected(), because of different targets.
			for (const Object::Connection &otcon : other) {
				if (otcon.signal.get_name() == con.signal.get_name() && otcon.callable.get_method() == con.callable.get_method()) {
					already_connected = true;
					break;
				}
			}
			if (!already_connected) {
				instantiated_scene->connect(con.signal.get_name(), con.callable, con.flags);
			}
		}
	}

	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	undo_redo->create_action(TTR("Replace with Branch Scene"));

	Node *parent = p_base->get_parent();
	int pos = p_base->get_index(false);
	undo_redo->add_do_method(parent, "remove_child", p_base);
	undo_redo->add_undo_method(parent, "remove_child", instantiated_scene);
	undo_redo->add_do_method(parent, "add_child", instantiated_scene, true);
	undo_redo->add_undo_method(parent, "add_child", p_base, true);
	undo_redo->add_do_method(parent, "move_child", instantiated_scene, pos);
	undo_redo->add_undo_method(parent, "move_child", p_base, pos);

	List<Node *> owned;
	p_base->get_owned_by(p_base->get_owner(), &owned);
	Array owners;
	for (Node *F : owned) {
		owners.push_back(F);
	}
	undo_redo->add_do_method(instantiated_scene, "set_owner", edited_scene);
	undo_redo->add_undo_method(this, "_set_owners", edited_scene, owners);

	undo_redo->add_do_method(editor_selection, "clear");
	undo_redo->add_undo_method(editor_selection, "clear");
	undo_redo->add_do_method(editor_selection, "add_node", instantiated_scene);
	undo_redo->add_undo_method(editor_selection, "add_node", p_base);
	undo_redo->add_do_property(scene_tree, "set_selected", instantiated_scene);
	undo_redo->add_undo_property(scene_tree, "set_selected", p_base);

	undo_redo->add_do_reference(instantiated_scene);
	undo_redo->add_undo_reference(p_base);
	undo_redo->commit_action();
}

bool SceneTreeDock::_cyclical_dependency_exists(const String &p_target_scene_path, Node *p_desired_node) {
	int childCount = p_desired_node->get_child_count();

	if (_track_inherit(p_target_scene_path, p_desired_node)) {
		return true;
	}

	for (int i = 0; i < childCount; i++) {
		Node *child = p_desired_node->get_child(i);

		if (_cyclical_dependency_exists(p_target_scene_path, child)) {
			return true;
		}
	}

	return false;
}

bool SceneTreeDock::_track_inherit(const String &p_target_scene_path, Node *p_desired_node) {
	Node *p = p_desired_node;
	bool result = false;
	Vector<Node *> instances;
	while (true) {
		if (p->get_scene_file_path() == p_target_scene_path) {
			result = true;
			break;
		}
		Ref<SceneState> ss = p->get_scene_inherited_state();
		if (ss.is_valid()) {
			String path = ss->get_path();
			Ref<PackedScene> pack_data = ResourceLoader::load(path);
			if (pack_data.is_valid()) {
				p = pack_data->instantiate(PackedScene::GEN_EDIT_STATE_INSTANCE);
				if (!p) {
					continue;
				}
				instances.push_back(p);
			} else {
				break;
			}
		} else {
			break;
		}
	}
	for (int i = 0; i < instances.size(); i++) {
		memdelete(instances[i]);
	}
	return result;
}

void SceneTreeDock::_tool_selected(int p_tool, bool p_confirm_override) {
	current_option = p_tool;

	switch (p_tool) {
		case TOOL_BATCH_RENAME: {
			if (!profile_allow_editing) {
				break;
			}
			if (editor_selection->get_selection().size() > 1) {
				if (!_validate_no_foreign_selected(editor_selection->get_full_selected_node_list())) {
					break;
				}
				rename_dialog->popup_centered();
			}
		} break;
		case TOOL_RENAME: {
			if (!profile_allow_editing) {
				break;
			}
			Tree *tree = scene_tree->get_scene_tree();
			if (tree->is_anything_selected()) {
				if (!_validate_no_foreign_selected(editor_selection->get_full_selected_node_list())) {
					break;
				}
				tree->grab_focus(!tree->has_focus(true));
				tree->edit_selected();
			}
		} break;
		case TOOL_REPARENT_TO_NEW_NODE:
			if (!_validate_no_foreign_selected(editor_selection->get_top_selected_node_list())) {
				break;
			}
			[[fallthrough]];
		case TOOL_NEW: {
			if (!profile_allow_editing) {
				break;
			}

			// Prefer nodes that inherit from the current scene root.
			Node *current_edited_scene_root = EditorNode::get_singleton()->get_edited_scene();
			if (current_edited_scene_root) {
				static Vector<String> preferred_types;
				if (preferred_types.is_empty()) {
					preferred_types.push_back("Control");
					preferred_types.push_back("Node2D");
					preferred_types.push_back("Node3D");
				}

				for (int i = 0; i < preferred_types.size(); i++) {
					if (current_edited_scene_root->is_class(preferred_types[i])) {
						create_dialog->set_preferred_search_result_type(preferred_types[i]);
						break;
					}
				}
			}

			create_dialog->popup_create(true);
		} break;
		case TOOL_INSTANTIATE: {
			if (!profile_allow_editing) {
				break;
			}
			Node *scene = edited_scene;

			if (!scene) {
				EditorNode::get_singleton()->new_inherited_scene();
				break;
			}

			EditorNode::get_singleton()->get_quick_open_dialog()->popup_dialog_for_instantiating_scenes(callable_mp(this, &SceneTreeDock::_quick_open));
		} break;
		case TOOL_EXPAND_COLLAPSE: {
			Tree *tree = scene_tree->get_scene_tree();
			TreeItem *selected_item = tree->get_selected();

			if (!selected_item) {
				selected_item = tree->get_root();
				if (!selected_item) {
					break;
				}
			}

			bool collapsed = selected_item->is_any_collapsed();
			selected_item->set_collapsed_recursive(!collapsed);

			tree->ensure_cursor_is_visible();

		} break;
		case TOOL_CUT:
		case TOOL_COPY: {
			List<Node *> selection = editor_selection->get_top_selected_node_list();
			if (!edited_scene || (p_tool == TOOL_CUT && !_validate_no_foreign_selected(selection))) {
				break;
			}

			if (selection.is_empty()) {
				break;
			}

			bool was_empty = false;
			if (!node_clipboard.is_empty()) {
				_clear_clipboard();
			} else {
				was_empty = true;
			}
			clipboard_source_scene = EditorNode::get_singleton()->get_edited_scene()->get_scene_file_path();

			selection.sort_custom<Node::Comparator>();

			for (Node *node : selection) {
				HashMap<const Node *, Node *> duplimap;
				Node *dup = node->duplicate_from_editor(duplimap);

				ERR_CONTINUE(!dup);

				// Preserve ownership relations ready for pasting.
				List<Node *> owned;
				Node *owner = node;
				while (owner) {
					List<Node *> cur_owned;
					node->get_owned_by(owner, &cur_owned);
					owner = owner->get_owner();
					for (Node *F : cur_owned) {
						owned.push_back(F);
					}
				}

				for (Node *F : owned) {
					if (!duplimap.has(F) || F == node) {
						continue;
					}
					Node *d = duplimap[F];
					// Only use nullptr as a marker that ownership may need to be assigned when pasting.
					// The ownership is subsequently tracked in the node_clipboard_edited_scene_owned list.
					d->set_owner(nullptr);
					node_clipboard_edited_scene_owned.insert(d);
				}

				node_clipboard.push_back(dup);
			}

			if (p_tool == TOOL_CUT) {
				_delete_confirm(true);
			}

			if (was_empty) {
				button_clipboard->show();
			}
		} break;
		case TOOL_PASTE: {
			paste_nodes(false);
		} break;
		case TOOL_PASTE_AS_SIBLING: {
			paste_nodes(true);
		} break;
		case TOOL_PASTE_AS_REPLACEMENT: {
			if (!profile_allow_editing) {
				break;
			}

			if (node_clipboard.is_empty()) {
				break;
			}

			List<Node *> selection = editor_selection->get_top_selected_node_list();
			if (!_validate_no_foreign_selected(selection)) {
				break;
			}

			for (const Node *node : selection) {
				if (node == edited_scene) {
					EditorNode::get_singleton()->show_warning(TTR("This operation can't be done on the tree root."));
					return;
				}
			}

			paste_node_as_replacement();
		} break;
		case TOOL_CHANGE_TYPE: {
			if (!profile_allow_editing) {
				break;
			}

			List<Node *> full_selection = editor_selection->get_full_selected_node_list();

			if (!_validate_no_foreign_selected(full_selection)) {
				break;
			}

			if (!_validate_no_instance_selected(full_selection)) {
				break;
			}

			Node *selected = scene_tree->get_selected();
			const List<Node *> &selection = editor_selection->get_top_selected_node_list();
			if (!selected && !selection.is_empty()) {
				selected = selection.front()->get();
			}

			if (selected) {
				create_dialog->popup_create(false, true, selected->get_class(), selected->get_name());
			}
		} break;
		case TOOL_EXTEND_SCRIPT: {
			attach_script_to_selected(true);
		} break;
		case TOOL_ATTACH_SCRIPT: {
			attach_script_to_selected(false);
		} break;
		case TOOL_DETACH_SCRIPT: {
			if (!profile_allow_script_editing) {
				break;
			}

			Array selection = editor_selection->get_selected_nodes();

			if (selection.is_empty()) {
				return;
			}

			EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
			undo_redo->create_action(TTR("Detach Script"), UndoRedo::MERGE_DISABLE, EditorNode::get_singleton()->get_edited_scene());

			for (int i = 0; i < selection.size(); i++) {
				Node *n = Object::cast_to<Node>(selection[i]);
				Ref<Script> existing = n->get_script();
				Ref<Script> empty = EditorNode::get_singleton()->get_object_custom_type_base(n);
				if (existing != empty) {
					undo_redo->add_do_method(n, "set_script", empty);
					undo_redo->add_undo_method(n, "set_script", existing);

					List<PropertyInfo> properties;
					n->get_property_list(&properties);
					for (const PropertyInfo &property : properties) {
						if (property.usage & (PROPERTY_USAGE_STORAGE | PROPERTY_USAGE_EDITOR)) {
							undo_redo->add_undo_property(n, property.name, n->get(property.name));
						}
					}
				}
			}

			undo_redo->add_do_method(this, "_queue_update_script_button");
			undo_redo->add_undo_method(this, "_queue_update_script_button");

			undo_redo->commit_action();
		} break;
		case TOOL_MOVE_UP:
		case TOOL_MOVE_DOWN: {
			if (!profile_allow_editing) {
				break;
			}

			if (!scene_tree->get_selected()) {
				break;
			}

			if (scene_tree->get_selected() == edited_scene) {
				current_option = -1;
				accept->set_text(TTR("This operation can't be done on the tree root."));
				accept->popup_centered();
				break;
			}

			List<Node *> full_selection = editor_selection->get_full_selected_node_list();
			if (!_validate_no_foreign_selected(full_selection)) {
				break;
			}

			bool MOVING_DOWN = (p_tool == TOOL_MOVE_DOWN);
			bool MOVING_UP = !MOVING_DOWN;

			full_selection.sort_custom<Node::Comparator>(); // Sort by index.
			if (MOVING_DOWN) {
				full_selection.reverse();
			}

			bool is_nowhere_to_move = false;
			for (Node *E : full_selection) {
				// `move_child` + `get_index` doesn't really work for internal nodes.
				ERR_FAIL_COND_MSG(E->is_internal(), "Trying to move internal node, this is not supported.");

				if ((MOVING_DOWN && (E->get_index() == E->get_parent()->get_child_count(false) - 1)) || (MOVING_UP && (E->get_index() == 0))) {
					is_nowhere_to_move = true;
					break;
				}
			}
			if (is_nowhere_to_move) {
				break;
			}

			EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
			if (full_selection.size() == 1) {
				undo_redo->create_action(TTR("Move Node in Parent"));
			}
			if (full_selection.size() > 1) {
				undo_redo->create_action(TTR("Move Nodes in Parent"));
			}

			for (List<Node *>::Element *top_E = full_selection.front(), *bottom_E = full_selection.back(); top_E && bottom_E; top_E = top_E->next(), bottom_E = bottom_E->prev()) {
				Node *top_node = top_E->get();
				Node *bottom_node = bottom_E->get();

				ERR_FAIL_NULL(top_node->get_parent());
				ERR_FAIL_NULL(bottom_node->get_parent());

				int bottom_node_pos = bottom_node->get_index(false);
				int top_node_pos_next = top_node->get_index(false) + (MOVING_DOWN ? 1 : -1);

				undo_redo->add_do_method(top_node->get_parent(), "move_child", top_node, top_node_pos_next);
				undo_redo->add_undo_method(bottom_node->get_parent(), "move_child", bottom_node, bottom_node_pos);
			}

			undo_redo->commit_action();

			TreeItem *item = scene_tree->get_node_item(full_selection.front()->get());
			callable_mp(scene_tree->get_scene_tree(), &Tree::scroll_to_item).call_deferred(item, false);
		} break;
		case TOOL_MOVE_LEFT:
		case TOOL_MOVE_RIGHT: {
			if (!profile_allow_editing) {
				break;
			}

			if (!scene_tree->get_selected()) {
				break;
			}

			if (scene_tree->get_selected() == edited_scene) {
				current_option = -1;
				accept->set_text(TTR("This operation can't be done on the tree root."));
				accept->popup_centered();
				break;
			}

			List<Node *> selection = editor_selection->get_full_selected_node_list();
			if (!_validate_no_foreign_selected(selection)) {
				break;
			}

			bool MOVING_RIGHT = (p_tool == TOOL_MOVE_RIGHT);
			bool MOVING_LEFT = !MOVING_RIGHT;

			selection.sort_custom<Node::Comparator>(); // sort by index
			if (MOVING_RIGHT) {
				selection.reverse();
			}

			bool is_nowhere_to_move = false;
			for (Node *E : selection) {
				// `move_child` + `get_index` doesn't really work for internal nodes.
				ERR_FAIL_COND_MSG(E->is_internal(), "Trying to move internal node, this is not supported.");

				if (MOVING_RIGHT && (E->get_index() == 0)) {
					is_nowhere_to_move = true;
					break;
				}
			}
			if (is_nowhere_to_move) {
				break;
			}

			EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
			if (selection.size() == 1) {
				undo_redo->create_action(TTR("Change Parent of Node"));
			}
			if (selection.size() > 1) {
				undo_redo->create_action(TTR("Change Parent of Nodes"));
			}

			Node *new_parent;
			if (MOVING_LEFT) {
				new_parent = selection.front()->get()->get_parent()->get_parent();
			} else {
				int new_parent_index = selection.front()->get()->get_index() - 1;
				new_parent = selection.front()->get()->get_parent()->get_child(new_parent_index, false);
			}
			if (!new_parent) {
				break;
			}

			undo_redo->add_do_method(editor_selection, "clear");
			undo_redo->add_undo_method(editor_selection, "clear");
			List<Node *> full_selection = editor_selection->get_full_selected_node_list();
			for (Node *E : full_selection) {
				undo_redo->add_do_method(editor_selection, "add_node", E);
				undo_redo->add_undo_method(editor_selection, "add_node", E);
			}

			int new_index_for_moving_left = selection.front()->get()->get_parent()->get_index() + 1;
			for (List<Node *>::Element *top_E = selection.front(); top_E; top_E = top_E->next()) {
				Node *cur_node = top_E->get();
				Node *original_parent = cur_node->get_parent();
				int old_index = cur_node->get_index(false);

				ERR_FAIL_NULL(cur_node->get_parent());

				undo_redo->add_do_method(cur_node, "reparent", new_parent);
				if (MOVING_LEFT) {
					undo_redo->add_do_method(new_parent, "move_child", cur_node, new_index_for_moving_left);
					new_index_for_moving_left += 1;
				}

				undo_redo->add_do_method(editor_selection, "add_node", cur_node);
				undo_redo->add_undo_method(cur_node, "reparent", original_parent);
				undo_redo->add_undo_method(original_parent, "move_child", cur_node, old_index);
			}

			undo_redo->commit_action();
		} break;
		case TOOL_DUPLICATE: {
			if (!profile_allow_editing) {
				break;
			}

			if (!edited_scene) {
				break;
			}

			if (editor_selection->is_selected(edited_scene)) {
				current_option = -1;
				accept->set_text(TTR("This operation can't be done on the tree root."));
				accept->popup_centered();
				break;
			}

			List<Node *> selection = editor_selection->get_top_selected_node_list();
			if (selection.is_empty()) {
				break;
			}

			EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
			undo_redo->create_action(TTR("Duplicate Node(s)"), UndoRedo::MERGE_DISABLE, selection.front()->get());
			undo_redo->add_do_method(editor_selection, "clear");

			Node *dupsingle = nullptr;

			selection.sort_custom<Node::Comparator>();

			HashMap<const Node *, Node *> add_below_map;

			for (List<Node *>::Element *E = selection.back(); E; E = E->prev()) {
				Node *node = E->get();
				if (!add_below_map.has(node->get_parent())) {
					add_below_map.insert(node->get_parent(), node);
				}
			}

			HashMap<Node *, HashMap<Ref<Resource>, Ref<Resource>>> &resources_local_to_scenes = clipboard_resource_remap[edited_scene->get_scene_file_path()];

			for (Node *node : selection) {
				Node *parent = node->get_parent();

				List<Node *> owned;
				Node *owner = node;
				while (owner) {
					List<Node *> cur_owned;
					node->get_owned_by(owner, &cur_owned);
					owner = owner->get_owner();
					for (Node *F : cur_owned) {
						owned.push_back(F);
					}
				}

				HashMap<const Node *, Node *> duplimap;
				Node *dup = node->duplicate_from_editor(duplimap, edited_scene, resources_local_to_scenes);

				ERR_CONTINUE(!dup);

				if (selection.size() == 1) {
					dupsingle = dup;
				}

				dup->set_name(parent->validate_child_name(dup));

				undo_redo->add_do_method(add_below_map[parent], "add_sibling", dup, true);

				for (Node *F : owned) {
					if (!duplimap.has(F)) {
						continue;
					}
					Node *d = duplimap[F];
					undo_redo->add_do_method(d, "set_owner", edited_scene);
				}
				undo_redo->add_do_method(editor_selection, "add_node", dup);
				undo_redo->add_do_method(dup, "set_owner", edited_scene);
				undo_redo->add_undo_method(parent, "remove_child", dup);
				undo_redo->add_do_reference(dup);

				EditorDebuggerNode *ed = EditorDebuggerNode::get_singleton();

				undo_redo->add_do_method(ed, "live_debug_duplicate_node", edited_scene->get_path_to(node), dup->get_name());
				undo_redo->add_undo_method(ed, "live_debug_remove_node", NodePath(String(edited_scene->get_path_to(parent)).path_join(dup->get_name())));

				add_below_map[parent] = dup;
			}

			undo_redo->commit_action();

			for (KeyValue<Node *, HashMap<Ref<Resource>, Ref<Resource>>> &KV : resources_local_to_scenes) {
				for (KeyValue<Ref<Resource>, Ref<Resource>> &R : KV.value) {
					if (R.value->is_local_to_scene()) {
						R.value->setup_local_to_scene();
					}
				}
			}

			if (dupsingle) {
				_push_item(dupsingle);
			}
		} break;
		case TOOL_REPARENT: {
			if (!profile_allow_editing) {
				break;
			}

			if (!scene_tree->get_selected()) {
				break;
			}

			if (editor_selection->is_selected(edited_scene)) {
				current_option = -1;
				accept->set_text(TTR("This operation can't be done on the tree root."));
				accept->popup_centered();
				break;
			}

			List<Node *> selection = editor_selection->get_top_selected_node_list();
			if (!_validate_no_foreign_selected(selection)) {
				break;
			}

			HashSet<Node *> nodeset;
			for (Node *E : selection) {
				nodeset.insert(E);
			}
			reparent_dialog->set_current(nodeset);
			reparent_dialog->popup_centered_clamped(Size2(350, 700) * EDSCALE);
		} break;
		case TOOL_MAKE_ROOT: {
			if (!profile_allow_editing) {
				break;
			}

			List<Node *> selection = editor_selection->get_top_selected_node_list();
			ERR_FAIL_COND(selection.size() != 1);

			Node *node = selection.front()->get();
			Node *root = get_tree()->get_edited_scene_root();

			if (node == root) {
				return;
			}

			// `move_child` + `get_index` doesn't really work for internal nodes.
			ERR_FAIL_COND_MSG(node->is_internal(), "Trying to set internal node as scene root, this is not supported.");

			//check that from node to root, all owners are right

			if (root->get_scene_inherited_state().is_valid()) {
				accept->set_text(TTR("Can't reparent nodes in inherited scenes, order of nodes can't change."));
				accept->popup_centered();
				return;
			}

			if (node->get_owner() != root) {
				accept->set_text(TTR("Node must belong to the edited scene to become root."));
				accept->popup_centered();
				return;
			}

			if (node->is_instance()) {
				accept->set_text(TTR("Instantiated scenes can't become root"));
				accept->popup_centered();
				return;
			}

			EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
			undo_redo->create_action(TTR("Make node as Root"));
			undo_redo->add_do_method(node->get_parent(), "remove_child", node);
			undo_redo->add_do_method(EditorNode::get_singleton(), "set_edited_scene", node);
			undo_redo->add_do_method(node, "add_child", root, true);
			undo_redo->add_do_method(node, "set_scene_file_path", root->get_scene_file_path());
			undo_redo->add_do_method(root, "set_scene_file_path", String());
			undo_redo->add_do_method(node, "set_owner", (Object *)nullptr);
			undo_redo->add_do_method(root, "set_owner", node);
			undo_redo->add_do_method(node, "set_unique_name_in_owner", false);
			_node_replace_owner(root, root, node, MODE_DO);

			undo_redo->add_undo_method(root, "set_scene_file_path", root->get_scene_file_path());
			undo_redo->add_undo_method(node, "set_scene_file_path", String());
			undo_redo->add_undo_method(node, "remove_child", root);
			undo_redo->add_undo_method(EditorNode::get_singleton(), "set_edited_scene", root);
			undo_redo->add_undo_method(node->get_parent(), "add_child", node, true);
			undo_redo->add_undo_method(node->get_parent(), "move_child", node, node->get_index(false));
			undo_redo->add_undo_method(root, "set_owner", (Object *)nullptr);
			undo_redo->add_undo_method(node, "set_owner", root);
			undo_redo->add_undo_method(node, "set_unique_name_in_owner", node->is_unique_name_in_owner());
			_node_replace_owner(root, root, root, MODE_UNDO);

			undo_redo->add_do_method(scene_tree, "update_tree");
			undo_redo->add_undo_method(scene_tree, "update_tree");
			undo_redo->commit_action();
		} break;
		case TOOL_MULTI_EDIT: {
			if (!profile_allow_editing) {
				break;
			}

			Node *root = EditorNode::get_singleton()->get_edited_scene();
			if (!root) {
				break;
			}
			Ref<MultiNodeEdit> mne = memnew(MultiNodeEdit);
			for (const KeyValue<ObjectID, Object *> &E : editor_selection->get_selection()) {
				Node *node = ObjectDB::get_instance<Node>(E.key);
				if (node) {
					mne->add_node(root->get_path_to(node));
				}
			}

			_push_item(mne.ptr());

		} break;

		case TOOL_ERASE: {
			if (!profile_allow_editing) {
				break;
			}

			List<Node *> selection = editor_selection->get_top_selected_node_list();

			if (selection.is_empty()) {
				return;
			}

			if (!_validate_no_foreign_selected(selection)) {
				break;
			}

			bool allow_ask_delete_tracks = EDITOR_GET("docks/scene_tree/ask_before_deleting_related_animation_tracks").operator bool();
			bool has_tracks_to_delete = allow_ask_delete_tracks && _has_tracks_to_delete(edited_scene, selection);
			if (p_confirm_override && !has_tracks_to_delete) {
				_delete_confirm();
			} else {
				String msg;
				if (selection.size() > 1) {
					bool any_children = false;
					for (List<Node *>::ConstIterator itr = selection.begin(); !any_children && itr != selection.end(); ++itr) {
						any_children = (*itr)->get_child_count() > 0;
					}

					msg = vformat(any_children ? TTR("Delete %d nodes and any children?") : TTR("Delete %d nodes?"), selection.size());
				} else {
					if (!p_confirm_override) {
						Node *node = selection.front()->get();
						if (node == editor_data->get_edited_scene_root()) {
							msg = vformat(TTR("Delete the root node \"%s\"?"), node->get_name());
						} else if (!node->is_instance() && node->get_child_count() > 0) {
							// Display this message only for non-instantiated scenes.
							msg = vformat(TTR("Delete node \"%s\" and its children?"), node->get_name());
						} else {
							msg = vformat(TTR("Delete node \"%s\"?"), node->get_name());
						}
					}

					if (has_tracks_to_delete) {
						if (!msg.is_empty()) {
							msg += "\n";
						}
						msg += TTR("Some nodes are referenced by animation tracks.");
						delete_tracks_checkbox->show();
					} else {
						delete_tracks_checkbox->hide();
					}
				}

				delete_dialog_label->set_text(msg);

				// Resize the dialog to its minimum size.
				// This prevents the dialog from being too wide after displaying
				// a deletion confirmation for a node with a long name.
				delete_dialog->reset_size();
				delete_dialog->popup_centered();
			}

		} break;
		case TOOL_NEW_SCENE_FROM: {
			if (!profile_allow_editing) {
				break;
			}

			Node *scene = editor_data->get_edited_scene_root();

			if (!scene) {
				accept->set_text(TTR("Saving the branch as a scene requires having a scene open in the editor."));
				accept->popup_centered();
				break;
			}

			const List<Node *> selection = editor_selection->get_top_selected_node_list();

			if (selection.size() != 1) {
				accept->set_text(vformat(TTR("Saving the branch as a scene requires selecting only one node, but you have selected %d nodes."), selection.size()));
				accept->popup_centered();
				break;
			}

			Node *tocopy = selection.front()->get();

			if (tocopy == scene) {
				accept->set_text(TTR("Can't save the root node branch as an instantiated scene.\nTo create an editable copy of the current scene, duplicate it using the FileSystem dock context menu\nor create an inherited scene using Scene > New Inherited Scene... instead."));
				accept->popup_centered();
				break;
			}

			if (tocopy != editor_data->get_edited_scene_root() && tocopy->is_instance()) {
				accept->set_text(TTR("Can't save the branch of an already instantiated scene.\nTo create a variation of a scene, you can make an inherited scene based on the instantiated scene using Scene > New Inherited Scene... instead."));
				accept->popup_centered();
				break;
			}

			if (tocopy->get_owner() != scene) {
				accept->set_text(TTR("Can't save a branch which is a child of an already instantiated scene.\nTo save this branch into its own scene, open the original scene, right click on this branch, and select \"Save Branch as Scene\"."));
				accept->popup_centered();
				break;
			}

			if (scene->get_scene_inherited_state().is_valid() && scene->get_scene_inherited_state()->find_node_by_path(scene->get_path_to(tocopy)) >= 0) {
				accept->set_text(TTR("Can't save a branch which is part of an inherited scene.\nTo save this branch into its own scene, open the original scene, right click on this branch, and select \"Save Branch as Scene\"."));
				accept->popup_centered();
				break;
			}

			new_scene_from_dialog->set_file_mode(EditorFileDialog::FILE_MODE_SAVE_FILE);
			if (determine_path_automatically) {
				new_scene_from_dialog->set_current_dir(editor_data->get_edited_scene_root()->get_scene_file_path().get_base_dir());
			} else {
				determine_path_automatically = true;
			}

			List<String> extensions;
			Ref<PackedScene> sd = memnew(PackedScene);
			ResourceSaver::get_recognized_extensions(sd, &extensions);
			new_scene_from_dialog->clear_filters();
			for (const String &extension : extensions) {
				new_scene_from_dialog->add_filter("*." + extension, extension.to_upper());
			}

			String existing;
			if (extensions.size()) {
				String root_name(tocopy->get_name());
				root_name = EditorNode::adjust_scene_name_casing(root_name);
				existing = root_name + "." + extensions.front()->get().to_lower();
			}
			new_scene_from_dialog->set_current_path(existing);
			new_scene_from_dialog->popup_file_dialog();
		} break;
		case TOOL_COPY_NODE_PATH: {
			const List<Node *> selection = editor_selection->get_top_selected_node_list();
			const List<Node *>::Element *e = selection.front();
			if (e) {
				Node *node = e->get();
				if (node) {
					Node *root = EditorNode::get_singleton()->get_edited_scene();
					NodePath path = root->get_path().rel_path_to(node->get_path());
					DisplayServer::get_singleton()->clipboard_set(String(path));
				}
			}
		} break;
		case TOOL_SHOW_IN_FILE_SYSTEM: {
			const List<Node *> selection = editor_selection->get_top_selected_node_list();
			const List<Node *>::Element *e = selection.front();
			if (e) {
				const Node *node = e->get();
				if (node) {
					FileSystemDock::get_singleton()->navigate_to_path(node->get_scene_file_path());
				}
			}
		} break;
		case TOOL_SHOW_IN_FILE_SYSTEM_INHERITED: {
			const List<Node *> selection = editor_selection->get_top_selected_node_list();
			const List<Node *>::Element *e = selection.front();
			if (e) {
				Node *node = e->get();
				if (node && node == edited_scene && node->get_scene_inherited_state().is_valid()) {
					FileSystemDock::get_singleton()->navigate_to_path(node->get_scene_inherited_state()->get_path());
				}
			}
		} break;
		case TOOL_OPEN_DOCUMENTATION: {
			for (const Node *full_selection : editor_selection->get_full_selected_node_list()) {
				String class_name;
				Ref<Script> script_base = full_selection->get_script();
				while (script_base.is_valid()) {
					class_name = script_base->get_global_name();
					if (!class_name.is_empty()) {
						break;
					}
					script_base = script_base->get_base_script();
				}
				if (class_name.is_empty()) {
					class_name = full_selection->get_class();
				}

				ScriptEditor::get_singleton()->goto_help("class_name:" + class_name);
			}
			ScriptEditor::get_singleton()->focus_editor();
		} break;
		case TOOL_AUTO_EXPAND: {
			scene_tree->set_auto_expand_selected(!EDITOR_GET("docks/scene_tree/auto_expand_to_selected"), true);
		} break;
		case TOOL_CENTER_PARENT: {
			EditorSettings::get_singleton()->set("docks/scene_tree/center_node_on_reparent", !EDITOR_GET("docks/scene_tree/center_node_on_reparent"));
		} break;
		case TOOL_HIDE_FILTERED_OUT_PARENTS: {
			scene_tree->set_hide_filtered_out_parents(!EDITOR_GET("docks/scene_tree/hide_filtered_out_parents"), true);
		} break;
		case TOOL_ACCESSIBILITY_WARNINGS: {
			scene_tree->set_accessibility_warnings(!EDITOR_GET("docks/scene_tree/accessibility_warnings"), true);
		} break;
		case TOOL_SCENE_EDITABLE_CHILDREN: {
			if (!profile_allow_editing) {
				break;
			}

			List<Node *> selection = editor_selection->get_full_selected_node_list();
			ItemCheckState editable_state = _is_editable_children(selection);
			bool editable = editable_state == STATE_CHECKED;

			if (editable) {
				editable_instance_remove_dialog->popup_centered();
			} else {
				_toggle_editable_children(selection);
			}
		} break;
		case TOOL_SCENE_USE_PLACEHOLDER: {
			if (!profile_allow_editing) {
				break;
			}

			List<Node *> selection = editor_selection->get_full_selected_node_list();
			if (!_validate_no_foreign_selected(selection)) {
				break;
			}

			ItemCheckState editable_state = _is_editable_children(selection);
			if (editable_state != STATE_UNCHECKED) {
				// Fire confirmation dialog when children are editable.
				placeholder_editable_instance_remove_dialog->popup_centered();
			} else {
				EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
				undo_redo->create_action(TTR("Toggle Load as Placeholder"));

				ItemCheckState placeholder_state = _is_placeholder(selection);
				bool placeholder = placeholder_state == STATE_CHECKED;
				for (Node *node : selection) {
					if (node) {
						undo_redo->add_do_method(node, "set_scene_instance_load_placeholder", !placeholder);
						undo_redo->add_undo_method(node, "set_scene_instance_load_placeholder", node->get_scene_instance_load_placeholder());
					}
				}

				undo_redo->add_do_method(scene_tree, "update_tree");
				undo_redo->add_undo_method(scene_tree, "update_tree");
				undo_redo->commit_action();
			}
		} break;
		case TOOL_SCENE_MAKE_LOCAL: {
			if (!profile_allow_editing) {
				break;
			}

			const List<Node *> selection = editor_selection->get_full_selected_node_list();
			if (!_validate_no_foreign_selected(selection)) {
				break;
			}

			Node *root = EditorNode::get_singleton()->get_edited_scene();
			EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
			undo_redo->create_action(TTR("Make Local"));
			for (Node *node : selection) {
				if (node) {
					if (!root) {
						continue;
					}

					ERR_CONTINUE(!node->is_instance());
					undo_redo->add_do_method(node, "set_scene_file_path", "");
					undo_redo->add_undo_method(node, "set_scene_file_path", node->get_scene_file_path());
					_node_replace_owner(node, node, root);
					_node_strip_signal_inheritance(node);
					SignalsDock::get_singleton()->set_object(node); // Refresh.
					GroupsDock::get_singleton()->set_selection(Vector<Node *>{ node }); // Refresh.
				}
			}
			undo_redo->add_do_method(scene_tree, "update_tree");
			undo_redo->add_undo_method(scene_tree, "update_tree");
			undo_redo->commit_action();
		} break;
		case TOOL_SCENE_OPEN: {
			const List<Node *> selection = editor_selection->get_top_selected_node_list();
			const List<Node *>::Element *e = selection.front();
			if (e) {
				Node *node = e->get();
				if (node && node->is_instance()) {
					scene_tree->emit_signal(SNAME("open"), node->get_scene_file_path());
				}
			}
		} break;
		case TOOL_SCENE_CLEAR_INHERITANCE: {
			if (!profile_allow_editing) {
				break;
			}

			clear_inherit_confirm->popup_centered();
		} break;
		case TOOL_SCENE_CLEAR_INHERITANCE_CONFIRM: {
			if (!profile_allow_editing) {
				break;
			}

			const List<Node *> selection = editor_selection->get_top_selected_node_list();
			const List<Node *>::Element *e = selection.front();
			if (e) {
				Node *node = e->get();
				if (node) {
					node->set_scene_inherited_state(Ref<SceneState>());
					EditorNode::get_singleton()->soft_reload_edited_scene();
				}
			}
		} break;
		case TOOL_SCENE_OPEN_INHERITED: {
			const List<Node *> selection = editor_selection->get_top_selected_node_list();
			const List<Node *>::Element *e = selection.front();
			if (e) {
				Node *node = e->get();
				if (node && node->get_scene_inherited_state().is_valid()) {
					scene_tree->emit_signal(SNAME("open"), node->get_scene_inherited_state()->get_path());
				}
			}
		} break;
		case TOOL_TOGGLE_SCENE_UNIQUE_NAME: {
			// Enabling/disabling based on the same node based on which the checkbox in the menu is checked/unchecked.
			const List<Node *> selection = editor_selection->get_top_selected_node_list();
			Node *first_selected = selection.front() ? selection.front()->get() : nullptr;
			if (first_selected == nullptr) {
				return;
			}
			if (first_selected == EditorNode::get_singleton()->get_edited_scene()) {
				// Exclude Root Node. It should never be unique name in its own scene!
				editor_selection->remove_node(first_selected);
				const List<Node *> selection1 = editor_selection->get_top_selected_node_list();
				first_selected = selection1.front() ? selection1.front()->get() : nullptr;
				if (first_selected == nullptr) {
					return;
				}
			}

			List<Node *> full_selection = editor_selection->get_full_selected_node_list();

			// Check if all the nodes for this operation are invalid, and if they are, pop up a dialog and end here.
			bool all_nodes_owner_invalid = true;
			for (Node *node : full_selection) {
				if (node->get_owner() == get_tree()->get_edited_scene_root()) {
					all_nodes_owner_invalid = false;
					break;
				}
			}
			if (all_nodes_owner_invalid) {
				accept->set_text(TTR("Can't toggle unique name for nodes in subscene!"));
				accept->popup_centered();
				return;
			}

			ItemCheckState unique_name_state = _is_unique_name(full_selection);
			bool enabling = unique_name_state != STATE_CHECKED;

			EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();

			if (enabling) {
				Vector<Node *> new_unique_nodes;
				Vector<StringName> new_unique_names;
				Vector<StringName> cant_be_set_unique_names;

				for (Node *node : full_selection) {
					if (node->is_unique_name_in_owner()) {
						continue;
					}
					if (node->get_owner() != get_tree()->get_edited_scene_root()) {
						continue;
					}

					StringName name = node->get_name();
					if (new_unique_names.has(name) || get_tree()->get_edited_scene_root()->get_node_or_null(UNIQUE_NODE_PREFIX + String(name)) != nullptr) {
						cant_be_set_unique_names.push_back(name);
					} else {
						new_unique_nodes.push_back(node);
						new_unique_names.push_back(name);
					}
				}

				if (new_unique_nodes.size()) {
					undo_redo->create_action(TTR("Enable Scene Unique Name(s)"));
					for (Node *node : new_unique_nodes) {
						undo_redo->add_do_method(node, "set_unique_name_in_owner", true);
						undo_redo->add_undo_method(node, "set_unique_name_in_owner", false);
					}
					undo_redo->commit_action();
				}

				if (cant_be_set_unique_names.size()) {
					String popup_text = TTR("Unique names already used by another node in the scene:");
					popup_text += "\n";
					for (const StringName &name : cant_be_set_unique_names) {
						popup_text += "\n" + String(name);
					}
					accept->set_text(popup_text);
					accept->popup_centered();
				}
			} else { // Disabling.
				undo_redo->create_action(TTR("Disable Scene Unique Name(s)"));
				for (Node *node : full_selection) {
					if (!node->is_unique_name_in_owner()) {
						continue;
					}
					if (node->get_owner() != get_tree()->get_edited_scene_root()) {
						continue;
					}
					undo_redo->add_do_method(node, "set_unique_name_in_owner", false);
					undo_redo->add_undo_method(node, "set_unique_name_in_owner", true);
				}
				undo_redo->commit_action();
			}
		} break;
		case TOOL_CREATE_2D_SCENE:
		case TOOL_CREATE_3D_SCENE:
		case TOOL_CREATE_USER_INTERFACE:
		case TOOL_CREATE_FAVORITE: {
			Node *new_node = nullptr;

			if (TOOL_CREATE_FAVORITE == p_tool) {
				String name = selected_favorite_root.get_slicec(' ', 0);
				if (ScriptServer::is_global_class(name)) {
					Ref<Script> scr = ResourceLoader::load(ScriptServer::get_global_class_path(name), "Script");
					if (scr.is_valid()) {
						new_node = Object::cast_to<Node>(ClassDB::instantiate(scr->get_instance_base_type()));
						if (new_node) {
							new_node->set_script(scr);
							new_node->set_name(name);
						}
					}
				} else {
					new_node = Object::cast_to<Node>(ClassDB::instantiate(selected_favorite_root));
				}

				if (!new_node) {
					new_node = memnew(Node);
					ERR_PRINT("Creating root from favorite '" + selected_favorite_root + "' failed. Creating 'Node' instead.");
				}
			} else {
				switch (p_tool) {
					case TOOL_CREATE_2D_SCENE:
						new_node = memnew(Node2D);
						break;
					case TOOL_CREATE_3D_SCENE:
						new_node = memnew(Node3D);
						break;
					case TOOL_CREATE_USER_INTERFACE: {
						Control *node = memnew(Control);
						// Making the root control full rect by default is more useful for resizable UIs.
						node->set_anchors_and_offsets_preset(PRESET_FULL_RECT);
						node->set_grow_direction_preset(PRESET_FULL_RECT);
						new_node = node;

					} break;
				}
			}

			add_root_node(new_node);

			if (GLOBAL_GET("editor/naming/node_name_casing").operator int() != NAME_CASING_PASCAL_CASE) {
				new_node->set_name(Node::adjust_name_casing(new_node->get_name()));
			}

			EditorNode::get_singleton()->edit_node(new_node);
			editor_selection->clear();
			editor_selection->add_node(new_node);

			scene_tree->get_scene_tree()->grab_focus(true);
		} break;

		default: {
			if (p_tool >= EditorContextMenuPlugin::BASE_ID) {
				EditorContextMenuPluginManager::get_singleton()->activate_custom_option(EditorContextMenuPlugin::CONTEXT_SLOT_SCENE_TREE, p_tool);
				break;
			}

			_filter_option_selected(p_tool);

			if (p_tool >= EDIT_SUBRESOURCE_BASE) {
				int idx = p_tool - EDIT_SUBRESOURCE_BASE;

				ERR_FAIL_INDEX(idx, subresources.size());

				Object *obj = ObjectDB::get_instance(subresources[idx]);
				ERR_FAIL_NULL(obj);

				_push_item(obj);
			}
		}
	}
}

void SceneTreeDock::_property_selected(int p_idx) {
	ERR_FAIL_NULL(property_drop_node);
	_perform_property_drop(property_drop_node, menu_properties->get_item_metadata(p_idx), ResourceLoader::load(resource_drop_path));
	property_drop_node = nullptr;
}

void SceneTreeDock::_perform_property_drop(Node *p_node, const String &p_property, Ref<Resource> p_res) {
	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	undo_redo->create_action(vformat(TTR("Set %s"), p_property));
	undo_redo->add_do_property(p_node, p_property, p_res);
	undo_redo->add_undo_property(p_node, p_property, p_node->get(p_property));
	undo_redo->commit_action();
}

void SceneTreeDock::add_root_node(Node *p_node) {
	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	undo_redo->create_action_for_history(TTR("New Scene Root"), editor_data->get_current_edited_scene_history_id());
	undo_redo->add_do_method(EditorNode::get_singleton(), "set_edited_scene", p_node);
	undo_redo->add_do_method(scene_tree, "update_tree");
	undo_redo->add_do_reference(p_node);
	undo_redo->add_undo_method(EditorNode::get_singleton(), "set_edited_scene", (Object *)nullptr);
	undo_redo->commit_action();
}

void SceneTreeDock::_notification(int p_what) {
	switch (p_what) {
		case NOTIFICATION_READY: {
			if (!first_enter) {
				break;
			}
			first_enter = false;

			EditorFeatureProfileManager::get_singleton()->connect("current_feature_profile_changed", callable_mp(this, &SceneTreeDock::_feature_profile_changed));

			CanvasItemEditorPlugin *canvas_item_plugin = Object::cast_to<CanvasItemEditorPlugin>(editor_data->get_editor_by_name("2D"));
			if (canvas_item_plugin) {
				canvas_item_plugin->get_canvas_item_editor()->connect("item_lock_status_changed", callable_mp(scene_tree, &SceneTreeEditor::_update_tree).bind(false));
				canvas_item_plugin->get_canvas_item_editor()->connect("item_group_status_changed", callable_mp(scene_tree, &SceneTreeEditor::_update_tree).bind(false));
				scene_tree->connect("node_changed", callable_mp((CanvasItem *)canvas_item_plugin->get_canvas_item_editor()->get_viewport_control(), &CanvasItem::queue_redraw));
			}

			Node3DEditorPlugin *spatial_editor_plugin = Object::cast_to<Node3DEditorPlugin>(editor_data->get_editor_by_name("3D"));
			spatial_editor_plugin->get_spatial_editor()->connect("item_lock_status_changed", callable_mp(scene_tree, &SceneTreeEditor::_update_tree).bind(false));
			spatial_editor_plugin->get_spatial_editor()->connect("item_group_status_changed", callable_mp(scene_tree, &SceneTreeEditor::_update_tree).bind(false));

			filter->set_clear_button_enabled(true);

			// create_root_dialog
			HBoxContainer *top_row = memnew(HBoxContainer);
			top_row->set_h_size_flags(SIZE_EXPAND_FILL);
			Label *l = memnew(Label(TTRC("Create Root Node:")));
			l->set_theme_type_variation("HeaderSmall");
			top_row->add_child(l);
			top_row->add_spacer();

			create_root_dialog->add_child(top_row);

			ScrollContainer *scroll_container = memnew(ScrollContainer);
			create_root_dialog->add_child(scroll_container);
			scroll_container->set_v_size_flags(SIZE_EXPAND_FILL);
			scroll_container->set_horizontal_scroll_mode(ScrollContainer::SCROLL_MODE_DISABLED);

			VBoxContainer *node_shortcuts = memnew(VBoxContainer);
			scroll_container->add_child(node_shortcuts);
			node_shortcuts->set_h_size_flags(SIZE_EXPAND_FILL);

			beginner_node_shortcuts = memnew(VBoxContainer);
			node_shortcuts->add_child(beginner_node_shortcuts);

			button_2d = memnew(Button);
			beginner_node_shortcuts->add_child(button_2d);
			button_2d->set_text(TTRC("2D Scene"));
			button_2d->set_button_icon(get_editor_theme_icon(SNAME("Node2D")));
			button_2d->connect(SceneStringName(pressed), callable_mp(this, &SceneTreeDock::_tool_selected).bind(TOOL_CREATE_2D_SCENE, false));

			button_3d = memnew(Button);
			beginner_node_shortcuts->add_child(button_3d);
			button_3d->set_text(TTRC("3D Scene"));
			button_3d->set_button_icon(get_editor_theme_icon(SNAME("Node3D")));
			button_3d->connect(SceneStringName(pressed), callable_mp(this, &SceneTreeDock::_tool_selected).bind(TOOL_CREATE_3D_SCENE, false));

			button_ui = memnew(Button);
			beginner_node_shortcuts->add_child(button_ui);
			button_ui->set_text(TTRC("User Interface"));
			button_ui->set_button_icon(get_editor_theme_icon(SNAME("Control")));
			button_ui->connect(SceneStringName(pressed), callable_mp(this, &SceneTreeDock::_tool_selected).bind(TOOL_CREATE_USER_INTERFACE, false));

			favorite_node_shortcuts = memnew(VBoxContainer);
			favorite_node_shortcuts->set_auto_translate_mode(AUTO_TRANSLATE_MODE_DISABLED);
			node_shortcuts->add_child(favorite_node_shortcuts);

			button_custom = memnew(Button);
			node_shortcuts->add_child(button_custom);
			button_custom->set_text(TTRC("Other Node"));
			button_custom->set_button_icon(get_editor_theme_icon(SNAME("Add")));
			button_custom->connect(SceneStringName(pressed), callable_mp(this, &SceneTreeDock::_tool_selected).bind(TOOL_NEW, false));

			button_clipboard = memnew(Button);
			button_clipboard->set_text(TTRC("Paste From Clipboard"));
			button_clipboard->set_button_icon(get_editor_theme_icon(SNAME("ActionPaste")));
			button_clipboard->hide();
			node_shortcuts->add_child(button_clipboard);
			button_clipboard->connect(SceneStringName(pressed), callable_mp(this, &SceneTreeDock::_tool_selected).bind(TOOL_PASTE, false));

			_update_create_root_dialog(true);
			_update_create_root_dialog_visibility();
		} break;

		case NOTIFICATION_ENTER_TREE: {
			clear_inherit_confirm->connect(SceneStringName(confirmed), callable_mp(this, &SceneTreeDock::_tool_selected).bind(TOOL_SCENE_CLEAR_INHERITANCE_CONFIRM, false));
			scene_tree->set_auto_expand_selected(EDITOR_GET("docks/scene_tree/auto_expand_to_selected"), false);
			scene_tree->set_hide_filtered_out_parents(EDITOR_GET("docks/scene_tree/hide_filtered_out_parents"), false);
			scene_tree->set_accessibility_warnings(EDITOR_GET("docks/scene_tree/accessibility_warnings"), false);
		} break;

		case NOTIFICATION_EXIT_TREE: {
			clear_inherit_confirm->disconnect(SceneStringName(confirmed), callable_mp(this, &SceneTreeDock::_tool_selected));
		} break;

		case EditorSettings::NOTIFICATION_EDITOR_SETTINGS_CHANGED: {
			if (EditorSettings::get_singleton()->check_changed_settings_in_group("docks/scene_tree")) {
				scene_tree->set_auto_expand_selected(EDITOR_GET("docks/scene_tree/auto_expand_to_selected"), false);
				scene_tree->set_hide_filtered_out_parents(EDITOR_GET("docks/scene_tree/hide_filtered_out_parents"), false);
				scene_tree->set_accessibility_warnings(EDITOR_GET("docks/scene_tree/accessibility_warnings"), false);
			}
			if (EditorSettings::get_singleton()->check_changed_settings_in_group("interface/editor/timers")) {
				inspect_hovered_node_delay->set_wait_time(EDITOR_GET("interface/editor/timers/dragging_hover_wait_seconds"));
			}
		} break;

		case NOTIFICATION_THEME_CHANGED: {
			button_add->set_button_icon(get_editor_theme_icon(SNAME("Add")));
			button_instance->set_button_icon(get_editor_theme_icon(SNAME("Instance")));
			button_create_script->set_button_icon(get_editor_theme_icon(SNAME("ScriptCreate")));
			button_detach_script->set_button_icon(get_editor_theme_icon(SNAME("ScriptRemove")));
			button_extend_script->set_button_icon(get_editor_theme_icon(SNAME("ScriptExtend")));
			button_tree_menu->set_button_icon(get_editor_theme_icon(SNAME("GuiTabMenuHl")));

			filter->set_right_icon(get_editor_theme_icon(SNAME("Search")));

			// These buttons are created on READY, because reasons...
			if (button_2d) {
				button_2d->set_button_icon(get_editor_theme_icon(SNAME("Node2D")));
			}
			if (button_3d) {
				button_3d->set_button_icon(get_editor_theme_icon(SNAME("Node3D")));
			}
			if (button_ui) {
				button_ui->set_button_icon(get_editor_theme_icon(SNAME("Control")));
			}
			if (button_custom) {
				button_custom->set_button_icon(get_editor_theme_icon(SNAME("Add")));
			}
			if (button_clipboard) {
				button_clipboard->set_button_icon(get_editor_theme_icon(SNAME("ActionPaste")));
			}

			menu_subresources->add_theme_constant_override("icon_max_width", get_theme_constant(SNAME("class_icon_size"), EditorStringName(Editor)));

			if (theme_cache.item_highlight.is_null()) {
				theme_cache.item_highlight.instantiate();
				theme_cache.item_highlight->set_draw_center(false);
				theme_cache.item_highlight->set_border_width_all(EDSCALE_RND(2));
				theme_cache.item_highlight->set_corner_radius_all(8);
			}
			theme_cache.item_highlight->set_border_color(get_theme_color(SNAME("accent_color"), EditorStringName(Editor)));
			theme_cache.favorite_icon = get_editor_theme_icon(SNAME("Favorites"));
		} break;

		case NOTIFICATION_DRAG_END: {
			_reset_hovering_timer();
			if (tree_item_inspected) {
				_restore_treeitem_custom_color(tree_item_inspected);
				tree_item_inspected = nullptr;
			}

			if (!scene_tree_drag_active) {
				return;
			}
			scene_tree_drag_active = false;

			InspectorDock *inspector_dock = InspectorDock::get_singleton();
			if (!inspector_dock->get_rect().has_point(inspector_dock->get_local_mouse_position())) {
				Node *node_edited = Object::cast_to<Node>(InspectorDock::get_inspector_singleton()->get_edited_object());
				if (editor_selection->get_full_selected_node_list().size() == 1 && !editor_selection->is_selected(node_edited)) {
					Node *node_selected = scene_tree->get_selected();
					EditorNode::get_singleton()->push_node_item(node_selected);
					return;
				}
				if (edited_object_at_drag_start) {
					EditorSelectionHistory *editor_history = EditorNode::get_singleton()->get_editor_selection_history();
					editor_history->add_object(edited_object_at_drag_start->get_instance_id());
					InspectorDock::get_inspector_singleton()->edit(edited_object_at_drag_start);
					InspectorDock::get_singleton()->update(edited_object_at_drag_start);
				}
				return;
			}

			Node *node_edited = Object::cast_to<Node>(InspectorDock::get_inspector_singleton()->get_edited_object());
			if (node_edited) {
				editor_selection->clear();
				const NodePath np = edited_scene->get_path_to(node_edited);
				TreeItem *item = scene_tree->get_scene_tree()->get_item_with_metadata(np);
				if (item) {
					scene_tree->get_scene_tree()->set_selected(item);
				}
			}
		} break;

		case NOTIFICATION_INTERNAL_PROCESS: {
			TreeItem *item = ObjectDB::get_instance<TreeItem>(highlighted_item);
			if (!item) {
				_cancel_highlight();
			}
			highlight_timer -= get_process_delta_time();
			if (highlight_timer <= 0.0) {
				_cancel_highlight();
			} else if (highlight_timer < 1.0) {
				scene_tree->get_scene_tree()->queue_redraw();
			}
		} break;
	}
}

void SceneTreeDock::_node_replace_owner(Node *p_base, Node *p_node, Node *p_root, ReplaceOwnerMode p_mode) {
	if (p_node->get_owner() == p_base && p_node != p_root) {
		EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
		switch (p_mode) {
			case MODE_BIDI: {
				bool disable_unique = p_node->is_unique_name_in_owner() && p_root->get_node_or_null(UNIQUE_NODE_PREFIX + String(p_node->get_name())) != nullptr;
				if (disable_unique) {
					// Will create a unique name conflict. Disable before setting owner.
					undo_redo->add_do_method(p_node, "set_unique_name_in_owner", false);
				}
				undo_redo->add_do_method(p_node, "set_owner", p_root);
				undo_redo->add_undo_method(p_node, "set_owner", p_base);
				if (disable_unique) {
					// Will create a unique name conflict. Enable after setting owner.
					undo_redo->add_undo_method(p_node, "set_unique_name_in_owner", true);
				}

			} break;
			case MODE_DO: {
				undo_redo->add_do_method(p_node, "set_owner", p_root);

			} break;
			case MODE_UNDO: {
				undo_redo->add_undo_method(p_node, "set_owner", p_root);

			} break;
		}
	}

	for (int i = 0; i < p_node->get_child_count(); i++) {
		_node_replace_owner(p_base, p_node->get_child(i), p_root, p_mode);
	}
}

void SceneTreeDock::_node_strip_signal_inheritance(Node *p_node) {
	List<Object::Connection> conns;
	p_node->get_all_signal_connections(&conns);

	for (Object::Connection conn : conns) {
		conn.signal.disconnect(conn.callable);
		conn.signal.connect(conn.callable, conn.flags & ~CONNECT_INHERITED);
	}
	for (int i = 0; i < p_node->get_child_count(); i++) {
		_node_strip_signal_inheritance(p_node->get_child(i));
	}
}

void SceneTreeDock::_load_request(const String &p_path) {
	EditorNode::get_singleton()->open_scene(p_path);
	_local_tree_selected();
}

void SceneTreeDock::_script_open_request(const Ref<Script> &p_script) {
	EditorNode::get_singleton()->push_item_no_inspector(p_script.ptr());
}

void SceneTreeDock::_push_item(Object *p_object) {
	Node *node = Object::cast_to<Node>(p_object);
	if (node || !p_object) {
		// Assume that null object is a Node.
		EditorNode::get_singleton()->push_node_item(node);
	} else {
		EditorNode::get_singleton()->push_item(p_object);
	}

	if (p_object == nullptr) {
		EditorNode::get_singleton()->hide_unused_editors(this);
	}
}

void SceneTreeDock::_handle_select(Node *p_node) {
	if (tree_clicked) {
		pending_click_select = p_node;
	} else {
		_push_item(p_node);
	}
}

void SceneTreeDock::_node_selected() {
	Node *node = scene_tree->get_selected();

	if (!node) {
		return;
	}
	_handle_select(node);
}

void SceneTreeDock::_node_renamed() {
	_node_selected();
}

void SceneTreeDock::_make_owners_map(Node *p_node, Dictionary &r_owners) {
	r_owners[p_node] = p_node->get_owner();
	for (Node *child : p_node->iterate_children()) {
		_make_owners_map(child, r_owners);
	}
}

void SceneTreeDock::_apply_owners_map(Node *p_node, const Dictionary &p_owners) {
	Node *owner = Object::cast_to<Node>(p_owners[p_node]);
	p_node->set_owner(owner);
	for (Node *child : p_node->iterate_children()) {
		_apply_owners_map(child, p_owners);
	}
}

void SceneTreeDock::_set_owners(Node *p_owner, const Array &p_nodes) {
	for (int i = 0; i < p_nodes.size(); i++) {
		Node *n = Object::cast_to<Node>(p_nodes[i]);
		if (!n) {
			continue;
		}
		n->set_owner(p_owner);
	}
}

void SceneTreeDock::_fill_path_renames(Vector<StringName> base_path, Vector<StringName> new_base_path, Node *p_node, HashMap<Node *, NodePath> *p_renames) {
	base_path.push_back(p_node->get_name());

	NodePath new_path;
	if (!new_base_path.is_empty()) {
		new_base_path.push_back(p_node->get_name());
		new_path = NodePath(new_base_path, true);
	}

	p_renames->insert(p_node, new_path);

	for (int i = 0; i < p_node->get_child_count(); i++) {
		_fill_path_renames(base_path, new_base_path, p_node->get_child(i), p_renames);
	}
}

bool SceneTreeDock::_has_tracks_to_delete(Node *p_node, List<Node *> &p_to_delete) const {
	// Skip if this node will be deleted.
	for (const Node *F : p_to_delete) {
		if (F == p_node || F->is_ancestor_of(p_node)) {
			return false;
		}
	}

	// This is an AnimationPlayer that survives the deletion.
	AnimationPlayer *ap = Object::cast_to<AnimationPlayer>(p_node);
	if (ap) {
		Node *root = ap->get_node(ap->get_root_node());
		if (root && !p_to_delete.find(root)) {
			for (const StringName &E : ap->get_sorted_animation_list()) {
				Ref<Animation> anim = ap->get_animation(E);
				if (anim.is_null()) {
					continue;
				}

				for (int i = 0; i < anim->get_track_count(); i++) {
					NodePath track_np = anim->track_get_path(i);
					Node *n = root->get_node_or_null(track_np);
					if (n) {
						for (const Node *F : p_to_delete) {
							if (F == n || F->is_ancestor_of(n)) {
								return true;
							}
						}
					}
				}
			}
		}
	}

	// Recursively check child nodes.
	for (int i = 0; i < p_node->get_child_count(); i++) {
		if (_has_tracks_to_delete(p_node->get_child(i), p_to_delete)) {
			return true;
		}
	}

	return false;
}

void SceneTreeDock::fill_path_renames(Node *p_node, Node *p_new_parent, HashMap<Node *, NodePath> *p_renames) {
	Vector<StringName> base_path;
	Node *n = p_node->get_parent();
	while (n) {
		base_path.push_back(n->get_name());
		n = n->get_parent();
	}

	Vector<StringName> new_base_path;
	if (p_new_parent) {
		n = p_new_parent;
		while (n) {
			new_base_path.push_back(n->get_name());
			n = n->get_parent();
		}

		// For the case Reparent to New Node, the new parent has not yet been added to the tree.
		if (!p_new_parent->is_inside_tree()) {
			new_base_path.append_array(base_path);
		}

		new_base_path.reverse();
	}
	base_path.reverse();

	_fill_path_renames(base_path, new_base_path, p_node, p_renames);
}

bool SceneTreeDock::_update_node_path(Node *p_root_node, NodePath &r_node_path, HashMap<Node *, NodePath> *p_renames) const {
	Node *target_node = p_root_node->get_node_or_null(r_node_path);
	ERR_FAIL_NULL_V_MSG(target_node, false, "Found invalid node path '" + String(r_node_path) + "' on node '" + String(scene_root->get_path_to(p_root_node)) + "'");

	// Try to find the target node in modified node paths.
	HashMap<Node *, NodePath>::Iterator found_node_path = p_renames->find(target_node);
	if (found_node_path) {
		if (found_node_path->value.is_empty()) {
			r_node_path = found_node_path->value;
			return true;
		}

		String old_subnames;
		if (r_node_path.get_subname_count() > 0) {
			old_subnames = ":" + r_node_path.get_concatenated_subnames();
		}

		HashMap<Node *, NodePath>::Iterator found_root_path = p_renames->find(p_root_node);
		NodePath root_path_new = found_root_path ? found_root_path->value : p_root_node->get_path();
		r_node_path = NodePath(String(root_path_new.rel_path_to(found_node_path->value)) + old_subnames);

		return true;
	}

	// Update the path if the base node has changed and has not been deleted.
	HashMap<Node *, NodePath>::Iterator found_root_path = p_renames->find(p_root_node);
	if (found_root_path) {
		NodePath root_path_new = found_root_path->value;
		if (!root_path_new.is_empty()) {
			String old_subnames;
			if (r_node_path.get_subname_count() > 0) {
				old_subnames = ":" + r_node_path.get_concatenated_subnames();
			}

			NodePath old_abs_path = NodePath(String(p_root_node->get_path()).path_join(String(r_node_path)));
			old_abs_path.simplify();
			r_node_path = NodePath(String(root_path_new.rel_path_to(old_abs_path)) + old_subnames);
		}

		return true;
	}

	return false;
}

_ALWAYS_INLINE_ static bool _recurse_into_property(const PropertyInfo &p_property) {
	// Only check these types for NodePaths.
	static const Variant::Type property_type_check[] = { Variant::OBJECT, Variant::NODE_PATH, Variant::ARRAY, Variant::DICTIONARY };

	if (!(p_property.usage & (PROPERTY_USAGE_STORAGE | PROPERTY_USAGE_EDITOR))) {
		return false;
	}

	// Avoid otherwise acceptable types if we marked them as irrelevant.
	if (p_property.hint == PROPERTY_HINT_NO_NODEPATH) {
		return false;
	}

	for (Variant::Type type : property_type_check) {
		if (p_property.type == type) {
			return true;
		}
	}
	return false;
}

void SceneTreeDock::_check_object_properties_recursive(Node *p_root_node, Object *p_obj, HashMap<Node *, NodePath> *p_renames, bool p_inside_resource) const {
	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();

	List<PropertyInfo> properties;
	p_obj->get_property_list(&properties);

	for (const PropertyInfo &E : properties) {
		if (!_recurse_into_property(E)) {
			continue;
		}

		StringName propertyname = E.name;

		Variant old_variant = p_obj->get(propertyname);
		Variant updated_variant = old_variant;
		if (_check_node_path_recursive(p_root_node, updated_variant, p_renames, p_inside_resource)) {
			undo_redo->add_do_property(p_obj, propertyname, updated_variant);
			undo_redo->add_undo_property(p_obj, propertyname, old_variant);
		}
	}
}

bool SceneTreeDock::_check_node_path_recursive(Node *p_root_node, Variant &r_variant, HashMap<Node *, NodePath> *p_renames, bool p_inside_resource) const {
	switch (r_variant.get_type()) {
		case Variant::NODE_PATH: {
			NodePath node_path = r_variant;
			if (p_inside_resource && !p_root_node->has_node(node_path)) {
				// Resources may have NodePaths to nodes that aren't on the scene, so skip them.
				return false;
			}

			if (!node_path.is_empty() && _update_node_path(p_root_node, node_path, p_renames)) {
				r_variant = node_path;
				return true;
			}
		} break;

		case Variant::ARRAY: {
			Array a = r_variant;
			bool updated = false;
			for (int i = 0; i < a.size(); i++) {
				Variant value = a[i];
				if (_check_node_path_recursive(p_root_node, value, p_renames, p_inside_resource)) {
					if (!updated) {
						a = a.duplicate(); // Need to duplicate for undo-redo to work.
						updated = true;
					}
					a[i] = value;
				}
			}
			if (updated) {
				r_variant = a;
				return true;
			}
		} break;

		case Variant::DICTIONARY: {
			Dictionary d = r_variant;
			bool updated = false;
			for (int i = 0; i < d.size(); i++) {
				Variant value = d.get_value_at_index(i);
				if (_check_node_path_recursive(p_root_node, value, p_renames, p_inside_resource)) {
					if (!updated) {
						d = d.duplicate(); // Need to duplicate for undo-redo to work.
						updated = true;
					}
					d[d.get_key_at_index(i)] = value;
				}
			}
			if (updated) {
				r_variant = d;
				return true;
			}
		} break;

		case Variant::OBJECT: {
			Resource *resource = Object::cast_to<Resource>(r_variant);
			if (!resource) {
				break;
			}

			if (Object::cast_to<Animation>(resource)) {
				// Animation resources are handled by animation editor.
				break;
			}

			if (Object::cast_to<Material>(resource)) {
				// For performance reasons, assume that Materials don't have NodePaths in them.
				// TODO This check could be removed when String performance has improved.
				break;
			}

			if (!resource->is_built_in()) {
				// For performance reasons, assume that scene paths are no concern for external resources.
				break;
			}

			_check_object_properties_recursive(p_root_node, resource, p_renames, true);
		} break;

		default: {
		}
	}

	return false;
}

void SceneTreeDock::perform_node_renames(Node *p_base, HashMap<Node *, NodePath> *p_renames, HashMap<Ref<Animation>, HashSet<int>> *r_rem_anims, LocalVector<Pair<StringName, StringName>> *r_folded_group_renames) {
	HashMap<Ref<Animation>, HashSet<int>> rem_anims;
	if (!r_rem_anims) {
		r_rem_anims = &rem_anims;
	}

	if (!p_base) {
		p_base = edited_scene;
	}

	if (!p_base) {
		return;
	}

	// No renaming if base node is deleted.
	HashMap<Node *, NodePath>::Iterator found_base_path = p_renames->find(p_base);
	if (found_base_path && found_base_path->value.is_empty()) {
		return;
	}

	bool autorename_animation_tracks = bool(EDITOR_GET("editors/animation/autorename_animation_tracks"));

	// key.get_path() of p_renames is like:
	//  /root/@EditorNode@18033/@Panel@14/.../Scene/TheOldName
	// value of p_renames is like:
	//  /root/@EditorNode@18033/@Panel@14/.../Scene/TheNewName
	LocalVector<Pair<StringName, StringName>> folded_group_renames;
	if (!r_folded_group_renames) {
		r_folded_group_renames = &folded_group_renames;
		if (autorename_animation_tracks) {
			for (const KeyValue<Node *, NodePath> &rename : *p_renames) {
				if (rename.value.get_name_count() == 0) {
					continue; // Node will be deleted (empty path), not renamed.
				}
				const StringName old_node_name = rename.key->get_name();
				const StringName new_node_name = rename.value.get_name(rename.value.get_name_count() - 1);
				if (old_node_name == new_node_name) {
					continue; // Only the parent path changed; the name itself didn't.
				}
				r_folded_group_renames->push_back(Pair<StringName, StringName>(old_node_name, new_node_name));
			}
		}
	}

	AnimationMixer *mixer = Object::cast_to<AnimationMixer>(p_base);
	if (autorename_animation_tracks && mixer) {
		// Don't rename if we're an AnimationTree pointing to an AnimationPlayer
		bool points_to_other_animation_player = false;
		AnimationTree *at = Object::cast_to<AnimationTree>(mixer);
		if (at) {
			AnimationPlayer *ap = Object::cast_to<AnimationPlayer>(at->get_node_or_null(at->get_animation_player()));
			if (ap) {
				points_to_other_animation_player = true;
			}
		}

		if (!points_to_other_animation_player) {
			Node *root = mixer->get_node(mixer->get_root_node());

			if (root) {
				HashMap<Node *, NodePath>::Iterator found_root_path = p_renames->find(root);
				NodePath new_root_path = found_root_path ? found_root_path->value : root->get_path();
				if (!new_root_path.is_empty()) { // No renaming if root node is deleted.
					for (const StringName &E : mixer->get_sorted_animation_list()) {
						Ref<Animation> anim = mixer->get_animation(E);
						if (!r_rem_anims->has(anim)) {
							r_rem_anims->insert(anim, HashSet<int>());
							HashSet<int> &ran = r_rem_anims->find(anim)->value;
							for (int i = 0; i < anim->get_track_count(); i++) {
								ran.insert(i);
							}
						}

						HashSet<int> &ran = r_rem_anims->find(anim)->value;

						if (anim.is_null() || EditorNode::get_singleton()->is_resource_read_only(anim)) {
							continue;
						}

						int tracks_removed = 0;

						for (int i = 0; i < anim->get_track_count(); i++) {
							if (anim->track_is_imported(i)) {
								continue;
							}

							NodePath track_np = anim->track_get_path(i);

							Node *n = root->get_node_or_null(track_np);
							if (!n) {
								continue;
							}

							if (!ran.has(i)) {
								continue; //channel was removed
							}

							HashMap<Node *, NodePath>::Iterator found_path = p_renames->find(n);
							EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
							if (found_path) {
								if (found_path->value.is_empty()) {
									//will be erased

									int idx = i - tracks_removed;
									tracks_removed++;

									undo_redo->add_do_method(anim.ptr(), "remove_track", idx);
									undo_redo->add_undo_method(anim.ptr(), "add_track", anim->track_get_type(i), idx);
									undo_redo->add_undo_method(anim.ptr(), "track_set_path", idx, track_np);
									undo_redo->add_undo_method(anim.ptr(), "track_set_interpolation_type", idx, anim->track_get_interpolation_type(i));
									for (int j = 0; j < anim->track_get_key_count(i); j++) {
										undo_redo->add_undo_method(anim.ptr(), "track_insert_key", idx, anim->track_get_key_time(i, j), anim->track_get_key_value(i, j), anim->track_get_key_transition(i, j));
									}

									ran.erase(i); //byebye channel

								} else {
									//will be renamed
									NodePath rel_path = new_root_path.rel_path_to(found_path->value);

									NodePath new_path = NodePath(rel_path.get_names(), track_np.get_subnames(), false);
									if (new_path == track_np) {
										continue; //bleh
									}
									undo_redo->add_do_method(anim.ptr(), "track_set_path", i, new_path);
									undo_redo->add_undo_method(anim.ptr(), "track_set_path", i, track_np);
								}
							}
						}

						// Prevent to rewrite an editable child's inner fold state by parent renaming.
						if (p_base == edited_scene || (p_base->get_owner() == edited_scene && p_base->get_scene_file_path().is_empty())) {
							for (const Pair<StringName, StringName> &group_rename : *r_folded_group_renames) {
								if (anim->editor_is_group_folded(group_rename.first)) {
									anim->editor_set_group_folded(group_rename.second, true);
									anim->editor_set_group_folded(group_rename.first, false);
								}
							}
						}
					}
				}
			}
		}
	}

	// Renaming node paths used in node properties.
	_check_object_properties_recursive(p_base, p_base, p_renames);

	for (int i = 0; i < p_base->get_child_count(); i++) {
		perform_node_renames(p_base->get_child(i), p_renames, r_rem_anims, r_folded_group_renames);
	}
}

void SceneTreeDock::_node_prerenamed(Node *p_node, const String &p_new_name) {
	HashMap<Node *, NodePath> path_renames;

	Vector<StringName> base_path;
	Node *n = p_node->get_parent();
	while (n) {
		base_path.push_back(n->get_name());
		n = n->get_parent();
	}
	base_path.reverse();

	Vector<StringName> new_base_path = base_path;
	base_path.push_back(p_node->get_name());

	new_base_path.push_back(p_new_name);

	NodePath new_path(new_base_path, true);
	path_renames[p_node] = new_path;

	for (int i = 0; i < p_node->get_child_count(); i++) {
		_fill_path_renames(base_path, new_base_path, p_node->get_child(i), &path_renames);
	}

	perform_node_renames(nullptr, &path_renames);
}

bool SceneTreeDock::_validate_no_foreign_selected(const List<Node *> &p_selected) {
	for (Node *E : p_selected) {
		if (E != edited_scene && E->get_owner() != edited_scene) {
			accept->set_text(TTR("Can't operate on nodes from a foreign scene!"));
			accept->popup_centered();
			return false;
		}

		if (edited_scene->get_scene_inherited_state().is_valid()) {
			// When edited_scene inherits from another one the root Node will be the parent Scene,
			// we don't want to consider that Node a foreign one otherwise we would not be able to
			// delete it.
			if (edited_scene == E && current_option != TOOL_CHANGE_TYPE) {
				continue;
			}

			if (edited_scene == E || edited_scene->get_scene_inherited_state()->find_node_by_path(edited_scene->get_path_to(E)) >= 0) {
				accept->set_text(TTR("Can't operate on nodes the current scene inherits from!"));
				accept->popup_centered();
				return false;
			}
		}
	}

	return true;
}

bool SceneTreeDock::_validate_no_instance_selected(const List<Node *> &p_selected) {
	for (Node *E : p_selected) {
		if (E != edited_scene && E->is_instance()) {
			accept->set_text(TTR("This operation can't be done on instantiated scenes."));
			accept->popup_centered();
			return false;
		}
	}

	return true;
}

void SceneTreeDock::_node_reparent(NodePath p_path, bool p_keep_global_xform) {
	Node *new_parent = scene_root->get_node(p_path);
	ERR_FAIL_NULL(new_parent);

	const List<Node *> selection = editor_selection->get_top_selected_node_list();

	if (selection.is_empty()) {
		return; // Nothing to reparent.
	}

	Vector<Node *> nodes;

	for (Node *E : selection) {
		nodes.push_back(E);
	}

	_do_reparent(new_parent, -1, nodes, p_keep_global_xform);
}

void SceneTreeDock::_do_reparent(Node *p_new_parent, int p_position_in_parent, Vector<Node *> p_nodes, bool p_keep_global_xform) {
	ERR_FAIL_NULL(p_new_parent);

	if (p_nodes.is_empty()) {
		return; // Nothing to reparent.
	}

	p_nodes.sort_custom<Node::Comparator>(); //Makes result reliable.

	const int first_idx = p_position_in_parent == -1 ? p_new_parent->get_child_count(false) : p_position_in_parent;
	int nodes_before = first_idx;
	bool no_change = true;
	for (int ni = 0; ni < p_nodes.size(); ni++) {
		if (p_nodes[ni] == p_new_parent) {
			return; // Attempt to reparent to itself.
		}
		// `move_child` + `get_index` doesn't really work for internal nodes.
		ERR_FAIL_COND_MSG(p_nodes[ni]->is_internal(), "Trying to move internal node, this is not supported.");

		if (p_nodes[ni]->get_index(false) < first_idx) {
			nodes_before--;
		}

		if (p_nodes[ni]->get_parent() != p_new_parent) {
			no_change = false;
		}
	}

	for (int ni = 0; ni < p_nodes.size() && no_change; ni++) {
		if (p_nodes[ni]->get_index(false) != nodes_before + ni) {
			no_change = false;
		}
	}

	if (no_change) {
		return; // Position and parent didn't change.
	}

	Node *validate = p_new_parent;
	while (validate) {
		ERR_FAIL_COND_MSG(p_nodes.has(validate), "Selection changed at some point. Can't reparent.");
		validate = validate->get_parent();
	}

	// Sort by tree order, so re-adding is easy.
	p_nodes.sort_custom<Node::Comparator>();

	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	undo_redo->create_action(TTR("Reparent Node"), UndoRedo::MERGE_DISABLE, p_nodes[0]);

	HashMap<Node *, NodePath> path_renames;
	Vector<StringName> former_names;

	int inc = 0;

	for (int ni = 0; ni < p_nodes.size(); ni++) {
		// No undo implemented for this yet.
		Node *node = p_nodes[ni];

		fill_path_renames(node, p_new_parent, &path_renames);
		former_names.push_back(node->get_name());

		List<Node *> owned;
		node->get_owned_by(node->get_owner(), &owned);
		Array owners;
		for (Node *E : owned) {
			owners.push_back(E);
		}

		bool same_parent = p_new_parent == node->get_parent();
		if (same_parent && node->get_index(false) < p_position_in_parent + ni) {
			inc--; // If the child will generate a gap when moved, adjust.
		}

		if (!same_parent) {
			undo_redo->add_do_method(node->get_parent(), "remove_child", node);
			undo_redo->add_do_method(p_new_parent, "add_child", node, true);
		}

		int new_position_in_parent = p_position_in_parent == -1 ? -1 : p_position_in_parent + inc;
		if (new_position_in_parent >= 0 || same_parent) {
			undo_redo->add_do_method(p_new_parent, "move_child", node, new_position_in_parent);
		}

		EditorDebuggerNode *ed = EditorDebuggerNode::get_singleton();
		String old_name = former_names[ni];
		String new_name = p_new_parent->validate_child_name(node);

		// Name was modified, fix the path renames.
		if (old_name.casecmp_to(new_name) != 0) {
			// Fix the to name to have the new name.
			HashMap<Node *, NodePath>::Iterator found_path = path_renames.find(node);
			if (found_path) {
				NodePath old_new_name = found_path->value;

				Vector<StringName> unfixed_new_names = old_new_name.get_names();
				Vector<StringName> fixed_new_names;

				// Get last name and replace with fixed new name.
				for (int a = 0; a < (unfixed_new_names.size() - 1); a++) {
					fixed_new_names.push_back(unfixed_new_names[a]);
				}
				fixed_new_names.push_back(new_name);

				NodePath fixed_node_path = NodePath(fixed_new_names, true);
				path_renames[node] = fixed_node_path;
			} else {
				ERR_PRINT("Internal error. Can't find renamed path for node '" + String(node->get_path()) + "'");
			}
		}

		// FIXME: Live editing for "Reparent to New Node" option is broken.
		// We must get the path to `p_new_parent` *after* it was added to the scene.
		if (p_new_parent->is_inside_tree()) {
			undo_redo->add_do_method(ed, "live_debug_reparent_node", edited_scene->get_path_to(node), edited_scene->get_path_to(p_new_parent), new_name, new_position_in_parent);
			undo_redo->add_undo_method(ed, "live_debug_reparent_node", NodePath(String(edited_scene->get_path_to(p_new_parent)).path_join(new_name)), edited_scene->get_path_to(node->get_parent()), node->get_name(), node->get_index(false));
		}

		if (p_keep_global_xform) {
			if (Object::cast_to<Node2D>(node)) {
				undo_redo->add_do_method(node, "set_global_transform", Object::cast_to<Node2D>(node)->get_global_transform());
			}
			if (Object::cast_to<Node3D>(node)) {
				undo_redo->add_do_method(node, "set_global_transform", Object::cast_to<Node3D>(node)->get_global_transform());
			}
			if (Object::cast_to<Control>(node)) {
				undo_redo->add_do_method(node, "set_global_position", Object::cast_to<Control>(node)->get_global_position());
			}
		}

		undo_redo->add_do_method(this, "_set_owners", edited_scene, owners);

		if (AnimationPlayerEditor::get_singleton()->get_track_editor()->get_root() == node) {
			undo_redo->add_do_method(AnimationPlayerEditor::get_singleton()->get_track_editor(), "set_root", node);
		}

		undo_redo->add_undo_method(p_new_parent, "remove_child", node);
		undo_redo->add_undo_method(node, "set_name", former_names[ni]);

		inc++;
	}

	// Add and move in a second step (so old order is preserved).
	for (int ni = 0; ni < p_nodes.size(); ni++) {
		Node *node = p_nodes[ni];

		List<Node *> owned;
		node->get_owned_by(node->get_owner(), &owned);
		Array owners;
		for (Node *E : owned) {
			owners.push_back(E);
		}

		int child_pos = node->get_index(false);
		bool reparented_to_container = Object::cast_to<Container>(p_new_parent) && Object::cast_to<Control>(node);

		undo_redo->add_undo_method(node->get_parent(), "add_child", node, true);
		undo_redo->add_undo_method(node->get_parent(), "move_child", node, child_pos);
		undo_redo->add_undo_method(this, "_set_owners", edited_scene, owners);
		if (AnimationPlayerEditor::get_singleton()->get_track_editor()->get_root() == node) {
			undo_redo->add_undo_method(AnimationPlayerEditor::get_singleton()->get_track_editor(), "set_root", node);
		}

		if (p_keep_global_xform) {
			if (Object::cast_to<Node2D>(node)) {
				undo_redo->add_undo_method(node, "set_transform", Object::cast_to<Node2D>(node)->get_transform());
			}
			if (Object::cast_to<Node3D>(node)) {
				undo_redo->add_undo_method(node, "set_transform", Object::cast_to<Node3D>(node)->get_transform());
			}
			if (!reparented_to_container && Object::cast_to<Control>(node)) {
				undo_redo->add_undo_method(node, "set_position", Object::cast_to<Control>(node)->get_position());
			}
		}

		if (reparented_to_container) {
			undo_redo->add_undo_method(node, "_edit_set_state", Object::cast_to<Control>(node)->_edit_get_state());
		}
	}

	perform_node_renames(nullptr, &path_renames);

	undo_redo->add_do_method(editor_selection, "clear");
	undo_redo->add_undo_method(editor_selection, "clear");
	List<Node *> full_selection = editor_selection->get_full_selected_node_list();
	for (Node *E : full_selection) {
		undo_redo->add_do_method(editor_selection, "add_node", E);
		undo_redo->add_undo_method(editor_selection, "add_node", E);
	}

	undo_redo->commit_action();
}

void SceneTreeDock::_script_created(Ref<Script> p_script) {
	const List<Node *> &selection = editor_selection->get_top_selected_node_list();

	if (selection.is_empty()) {
		return;
	}

	if (p_script->is_built_in()) {
		EditorNode::setup_built_in_resource(p_script, edited_scene->get_scene_file_path());
	}

	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	undo_redo->create_action(TTR("Attach Script"), UndoRedo::MERGE_DISABLE, selection.front()->get());
	for (Node *E : selection) {
		Ref<Script> existing = E->get_script();
		undo_redo->add_do_method(InspectorDock::get_singleton(), "store_script_properties", E);
		undo_redo->add_undo_method(InspectorDock::get_singleton(), "store_script_properties", E);
		undo_redo->add_do_method(E, "set_script", p_script);
		undo_redo->add_undo_method(E, "set_script", existing);
		undo_redo->add_do_method(InspectorDock::get_singleton(), "apply_script_properties", E);
		undo_redo->add_undo_method(InspectorDock::get_singleton(), "apply_script_properties", E);
		undo_redo->add_do_method(this, "_queue_update_script_button");
		undo_redo->add_undo_method(this, "_queue_update_script_button");
	}
	undo_redo->commit_action();

	// Avoid changing the currently edited object.
	Object *edited_object = InspectorDock::get_inspector_singleton()->get_edited_object();

	EditorNode::get_singleton()->push_item_no_inspector(p_script.ptr());
	_queue_update_script_button();

	InspectorDock::get_inspector_singleton()->edit(edited_object);
}

void SceneTreeDock::_shader_created(Ref<Shader> p_shader) {
	if (selected_shader_material.is_null()) {
		return;
	}

	Ref<Shader> existing = selected_shader_material->get_shader();

	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	undo_redo->create_action(TTR("Set Shader"));
	undo_redo->add_do_method(selected_shader_material.ptr(), "set_shader", p_shader);
	undo_redo->add_undo_method(selected_shader_material.ptr(), "set_shader", existing);
	undo_redo->commit_action();

	EditorNode::get_singleton()->edit_item(p_shader.ptr(), this);
}

void SceneTreeDock::_script_creation_closed() {
	script_create_dialog->disconnect("script_created", callable_mp(this, &SceneTreeDock::_script_created));
	script_create_dialog->disconnect(SceneStringName(confirmed), callable_mp(this, &SceneTreeDock::_script_creation_closed));
	script_create_dialog->disconnect("canceled", callable_mp(this, &SceneTreeDock::_script_creation_closed));
}

void SceneTreeDock::_shader_creation_closed() {
	shader_create_dialog->disconnect("shader_created", callable_mp(this, &SceneTreeDock::_shader_created));
	shader_create_dialog->disconnect(SceneStringName(confirmed), callable_mp(this, &SceneTreeDock::_shader_creation_closed));
	shader_create_dialog->disconnect("canceled", callable_mp(this, &SceneTreeDock::_shader_creation_closed));
}

void SceneTreeDock::_toggle_editable_children_from_selection(bool p_reload) {
	List<Node *> selection = editor_selection->get_full_selected_node_list();
	_toggle_editable_children(selection, STATE_INDETERMINATE, p_reload);
}

void SceneTreeDock::_toggle_placeholder_from_selection(bool p_reload) {
	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	List<Node *> selection = editor_selection->get_full_selected_node_list();

	if (p_reload) {
		for (Node *node : selection) {
			if (node) {
				node->set_scene_instance_load_placeholder(true);
			}
		}
	} else {
		// Explicit context is needed to workaround a bug with nesting actions in the undo manager.
		undo_redo->create_action(TTR("Toggle Load as Placeholder"), UndoRedo::MERGE_DISABLE, edited_scene);

		for (Node *node : selection) {
			if (node) {
				undo_redo->add_do_method(node, "set_scene_instance_load_placeholder", true);
				undo_redo->add_undo_method(node, "set_scene_instance_load_placeholder", node->get_scene_instance_load_placeholder());
			}
		}
	}

	_toggle_editable_children(selection, STATE_CHECKED, p_reload);

	if (!p_reload) {
		undo_redo->commit_action();
	}
}

void SceneTreeDock::_reparent_nodes_to_root(Node *p_root, const Array &p_nodes, Node *p_owner) {
	List<Node *> nodes;
	for (int i = 0; i < p_nodes.size(); i++) {
		Node *node = Object::cast_to<Node>(p_nodes[i]);
		ERR_FAIL_NULL(node);
		nodes.push_back(node);
	}

	for (Node *node : nodes) {
		node->set_owner(p_owner);
		List<Node *> owned;
		node->get_owned_by(p_owner, &owned);
		String original_name = node->get_name();
		node->reparent(p_root);
		node->set_name(original_name);

		for (Node *F : owned) {
			F->set_owner(p_owner);
		}
	}
}

void SceneTreeDock::_reparent_nodes_to_paths_with_name(Node *p_root, const Array &p_nodes, const Array &p_paths, const Array &p_names, Node *p_owner) {
	ERR_FAIL_COND(p_nodes.size() != p_paths.size());
	ERR_FAIL_COND(p_nodes.size() != p_names.size());

	for (int i = 0; i < p_nodes.size(); i++) {
		Node *node = Object::cast_to<Node>(p_nodes[i]);
		ERR_FAIL_NULL(node);
		const NodePath &np = p_paths[i];
		Node *parent_node = p_root->get_node_or_null(np);
		ERR_FAIL_NULL(parent_node);

		List<Node *> owned;
		node->get_owned_by(p_owner, &owned);
		node->reparent(parent_node);
		node->set_name(p_names[i]);

		for (Node *F : owned) {
			F->set_owner(p_owner);
		}
	}
}

void SceneTreeDock::_toggle_editable_children(List<Node *> &p_nodes, ItemCheckState p_current_state, bool p_reload) {
	bool is_indeterminate = p_current_state == STATE_INDETERMINATE;
	ItemCheckState editable_state = is_indeterminate ? _is_editable_children(p_nodes) : p_current_state;
	bool editable = editable_state != STATE_CHECKED;

	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	if (editable || !p_reload) {
		undo_redo->create_action(TTR("Toggle Editable Children"));
	}

	for (Node *node : p_nodes) {
		if (!node) {
			continue;
		}

		if (editable) {
			undo_redo->add_do_method(edited_scene, "set_editable_instance", node, true);
			undo_redo->add_undo_method(edited_scene, "set_editable_instance", node, edited_scene->is_editable_instance(node));

			undo_redo->add_do_method(node, "set_scene_instance_load_placeholder", false);
			undo_redo->add_undo_method(node, "set_scene_instance_load_placeholder", node->get_scene_instance_load_placeholder());

			undo_redo->add_do_method(Node3DEditor::get_singleton(), "update_all_gizmos", node);
			undo_redo->add_undo_method(Node3DEditor::get_singleton(), "update_all_gizmos", node);
		} else if (edited_scene->is_editable_instance(node)) {
			if (p_reload) {
				// No need for undo, as the history will be cleared with the scene reloaded.
				edited_scene->set_editable_instance(node, false);
			} else {
				undo_redo->add_do_method(edited_scene, "set_editable_instance", node, false);
				undo_redo->add_undo_method(edited_scene, "set_editable_instance", node, true);
			}

			List<Node *> owned;
			node->get_owned_by(edited_scene, &owned);

			// Get the original paths, transforms, and names for undo.
			Array owned_nodes_array;
			Array paths_array;
			Array name_array;

			for (Node *owned_node : owned) {
				if (owned_node != node && owned_node != edited_scene && owned_node->get_owner() == edited_scene && owned_node->get_parent()->get_owner() != edited_scene) {
					owned_nodes_array.push_back(owned_node);

					if (!p_reload) {
						paths_array.push_back(node->get_path_to(owned_node->get_parent()));
						name_array.push_back(owned_node->get_name());
					}
				}
			}

			if (!owned_nodes_array.is_empty()) {
				if (p_reload) {
					_reparent_nodes_to_root(node, owned_nodes_array, edited_scene);
				} else {
					undo_redo->add_do_method(this, "_reparent_nodes_to_root", node, owned_nodes_array, edited_scene);
					undo_redo->add_undo_method(this, "_reparent_nodes_to_paths_with_name", node, owned_nodes_array, paths_array, name_array, edited_scene);
				}
			}
		}
	}

	if (editable || !p_reload) {
		undo_redo->add_undo_method(scene_tree, "update_tree");
		undo_redo->add_do_method(scene_tree, "update_tree");
		undo_redo->commit_action();
	} else {
		EditorNode::get_singleton()->soft_reload_edited_scene();
	}
}

bool SceneTreeDock::_is_external(Node *p_node) const {
	return p_node->is_instance();
}

bool SceneTreeDock::_is_top_level(Node *p_node) const {
	return !p_node->get_owner();
}

SceneTreeDock::ItemCheckState SceneTreeDock::_is_editable_children(List<Node *> &p_nodes) {
	int editable_count = 0;

	// Filter valid nodes first.
	List<Node *> valid_nodes;
	for (Node *node : p_nodes) {
		if (node) {
			bool is_external = _is_external(node);
			bool is_top_level = _is_top_level(node);
			if (is_external && !is_top_level) {
				valid_nodes.push_back(node);
			}
		}
	}

	p_nodes = valid_nodes;

	for (const Node *node : valid_nodes) {
		if (EditorNode::get_singleton()->get_edited_scene()->is_editable_instance(node)) {
			editable_count++;
		}
	}
	return (editable_count == 0) ? STATE_UNCHECKED : (editable_count == p_nodes.size() ? STATE_CHECKED : STATE_INDETERMINATE);
}

SceneTreeDock::ItemCheckState SceneTreeDock::_is_placeholder(List<Node *> &p_nodes) {
	int placeholder_count = 0;

	// Filter valid nodes first.
	List<Node *> valid_nodes;
	for (Node *node : p_nodes) {
		if (node) {
			bool is_external = _is_external(node);
			bool is_top_level = _is_top_level(node);
			if (is_external && !is_top_level) {
				valid_nodes.push_back(node);
			}
		}
	}

	p_nodes = valid_nodes;

	for (const Node *node : valid_nodes) {
		if (node->get_scene_instance_load_placeholder()) {
			placeholder_count++;
		}
	}
	return (placeholder_count == 0) ? STATE_UNCHECKED : (placeholder_count == p_nodes.size() ? STATE_CHECKED : STATE_INDETERMINATE);
}

SceneTreeDock::ItemCheckState SceneTreeDock::_is_unique_name(List<Node *> &p_nodes) {
	int unique_name_count = 0;

	for (Node *node : p_nodes) {
		if (node) {
			if (node->is_unique_name_in_owner()) {
				unique_name_count++;
			}
		}
	}

	return (unique_name_count == 0) ? STATE_UNCHECKED : (unique_name_count == p_nodes.size() ? STATE_CHECKED : STATE_INDETERMINATE);
}

void SceneTreeDock::_delete_confirm(bool p_cut) {
	List<Node *> selection = editor_selection->get_top_selected_node_list();

	if (selection.is_empty()) {
		return;
	}

	bool entire_scene = false;

	for (const Node *E : selection) {
		if (E == edited_scene) {
			entire_scene = true;
			break;
		}
	}

	if (!entire_scene) {
		for (const Node *E : selection) {
			// `move_child` + `get_index` doesn't really work for internal nodes.
			ERR_FAIL_COND_MSG(E->is_internal(), "Trying to remove internal node, this is not supported.");
		}
	}

	EditorNode::get_singleton()->hide_unused_editors(this);

	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	undo_redo->create_action(p_cut ? TTR("Cut Node(s)") : TTR("Remove Node(s)"), UndoRedo::MERGE_DISABLE, selection.front()->get());

	if (entire_scene) {
		undo_redo->add_do_method(EditorNode::get_singleton(), "set_edited_scene", (Object *)nullptr);
		undo_redo->add_undo_method(EditorNode::get_singleton(), "set_edited_scene", edited_scene);
		undo_redo->add_undo_method(edited_scene, "set_owner", edited_scene->get_owner());
		undo_redo->add_undo_method(scene_tree, "update_tree");
		undo_redo->add_undo_reference(edited_scene);
	} else {
		selection.sort_custom<Node::Comparator>();
		// Delete nodes.
		for (Node *n : selection) {
			if (!n->is_inside_tree() || !n->get_parent()) {
				continue;
			}

			List<Node *> owned;
			n->get_owned_by(n->get_owner(), &owned);
			Array owners;
			for (Node *F : owned) {
				owners.push_back(F);
			}

			undo_redo->add_do_method(n->get_parent(), "remove_child", n);
			undo_redo->add_undo_method(n->get_parent(), "add_child", n, true);
			undo_redo->add_undo_method(n->get_parent(), "move_child", n, n->get_index(false));
			if (AnimationPlayerEditor::get_singleton()->get_track_editor()->get_root() == n) {
				undo_redo->add_undo_method(AnimationPlayerEditor::get_singleton()->get_track_editor(), "set_root", n);
			}
			undo_redo->add_undo_method(this, "_set_owners", edited_scene, owners);
			undo_redo->add_undo_reference(n);

			EditorDebuggerNode *ed = EditorDebuggerNode::get_singleton();
			undo_redo->add_do_method(ed, "live_debug_remove_and_keep_node", edited_scene->get_path_to(n), n->get_instance_id());
			undo_redo->add_undo_method(ed, "live_debug_restore_node", n->get_instance_id(), edited_scene->get_path_to(n->get_parent()), n->get_index(false));
		}

		if (delete_tracks_checkbox->is_pressed() || p_cut) {
			HashMap<Node *, NodePath> path_renames;

			// Delete from animations.
			for (Node *n : selection) {
				if (!n->is_inside_tree() || !n->get_parent()) {
					continue;
				}

				fill_path_renames(n, nullptr, &path_renames);
			}

			// This must be done after node deletion, otherwise properties that rely
			// on paths will be set before the nodes are added when undoing the action.
			perform_node_renames(nullptr, &path_renames);
		}
	}
	undo_redo->commit_action();

	// hack, force 2d editor viewport to refresh after deletion
	if (CanvasItemEditor *editor = CanvasItemEditor::get_singleton()) {
		editor->get_viewport_control()->queue_redraw();
	}

	_push_item(nullptr);

	// Fixes the EditorSelectionHistory from still offering deleted notes
	EditorSelectionHistory *editor_history = EditorNode::get_singleton()->get_editor_selection_history();
	editor_history->cleanup_history();
	InspectorDock::get_singleton()->call("_prepare_history");
	InspectorDock::get_singleton()->update(nullptr);
	SignalsDock::get_singleton()->set_object(nullptr);
	GroupsDock::get_singleton()->set_selection(Vector<Node *>());
}

void SceneTreeDock::_update_script_button() {
	bool can_create_script = false;
	bool can_detach_script = false;
	bool can_extend_script = false;

	if (profile_allow_script_editing) {
		Array selection = editor_selection->get_selected_nodes();

		for (int i = 0; i < selection.size(); i++) {
			Node *n = Object::cast_to<Node>(selection[i]);
			Ref<Script> s = n->get_script();
			Ref<Script> cts;

			if (n->has_meta(SceneStringName(_custom_type_script))) {
				cts = PropertyUtils::get_custom_type_script(n);
			}

			if (selection.size() == 1) {
				if (s.is_valid()) {
					if (cts.is_valid() && s == cts) {
						can_extend_script = true;
					}
				} else {
					can_create_script = true;
				}
			}

			if (s.is_valid()) {
				if (cts.is_valid()) {
					if (s != cts) {
						can_detach_script = true;
						break;
					}
				} else {
					can_detach_script = true;
					break;
				}
			}
		}
	}

	button_create_script->set_visible(can_create_script);
	button_detach_script->set_visible(can_detach_script);
	button_extend_script->set_visible(can_extend_script);

	update_script_button_queued = false;
}

void SceneTreeDock::_queue_update_script_button() {
	if (update_script_button_queued) {
		return;
	}
	update_script_button_queued = true;
	callable_mp(this, &SceneTreeDock::_update_script_button).call_deferred();
}

void SceneTreeDock::_cancel_highlight() {
	if (highlighted_item.is_null()) {
		return;
	}
	highlighted_item = ObjectID();
	scene_tree->get_scene_tree()->queue_redraw();
	set_process_internal(false);
}

void SceneTreeDock::_selection_changed() {
	int selection_size = editor_selection->get_selection().size();
	if (selection_size > 1) {
		//automatically turn on multi-edit
		_tool_selected(TOOL_MULTI_EDIT);
	} else if (selection_size == 1) {
		Node *node = ObjectDB::get_instance<Node>(editor_selection->get_selection().begin()->key);
		if (node) {
			_handle_select(node);
		}
	} else if (selection_size == 0) {
		_push_item(nullptr);
	}

	// Untrack script changes in previously selected nodes.
	clear_previous_node_selection();

	// Track script changes in newly selected nodes.
	node_previous_selection.reserve(editor_selection->get_selection().size());
	for (const KeyValue<ObjectID, Object *> &E : editor_selection->get_selection()) {
		Node *node = ObjectDB::get_instance<Node>(E.key);
		if (node) {
			node_previous_selection.push_back(E.key);
			node->connect(CoreStringName(script_changed), callable_mp(this, &SceneTreeDock::_queue_update_script_button));
		}
	}
	_queue_update_script_button();
}

Node *SceneTreeDock::_do_create(Node *p_parent) {
	Node *child = create_dialog->instantiate_selected<Node>();
	ERR_FAIL_NULL_V(child, nullptr);

	String new_name = child->get_name();
	if (new_name.is_empty()) {
		new_name = child->get_class();
	}
	if (GLOBAL_GET("editor/naming/node_name_casing").operator int() != NAME_CASING_PASCAL_CASE) {
		new_name = adjust_name_casing(new_name);
	}
	new_name = p_parent->prevalidate_child_name(child, new_name);
	child->set_name(new_name);

	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	undo_redo->create_action_for_history(TTR("Create Node"), editor_data->get_current_edited_scene_history_id());

	if (edited_scene) {
		undo_redo->add_do_method(p_parent, "add_child", child, true);
		undo_redo->add_do_method(child, "set_owner", edited_scene);
		undo_redo->add_do_reference(child);
		undo_redo->add_undo_method(p_parent, "remove_child", child);

		EditorDebuggerNode *ed = EditorDebuggerNode::get_singleton();
		undo_redo->add_do_method(ed, "live_debug_create_node", edited_scene->get_path_to(p_parent), child->get_class(), new_name);
		undo_redo->add_undo_method(ed, "live_debug_remove_node", NodePath(String(edited_scene->get_path_to(p_parent)).path_join(new_name)));

	} else {
		undo_redo->add_do_method(EditorNode::get_singleton(), "set_edited_scene", child);
		undo_redo->add_do_method(scene_tree, "update_tree");
		undo_redo->add_do_reference(child);
		undo_redo->add_undo_method(EditorNode::get_singleton(), "set_edited_scene", (Object *)nullptr);
	}

	undo_redo->add_do_method(this, "_post_do_create", child);
	undo_redo->commit_action();

	return child;
}

Node *SceneTreeDock::_do_create_multi(Ref<MultiNodeEdit> p_parent) {
	Node *last_created = nullptr;
	Ref<MultiNodeEdit> mne = memnew(MultiNodeEdit);
	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	undo_redo->create_action_for_history(TTR("Create Node(s)"), editor_data->get_current_edited_scene_history_id());

	for (int i = 0; i < p_parent->get_node_count(); i++) {
		Node *parent = edited_scene->get_node(p_parent->get_node(i));
		Variant c = create_dialog->instantiate_selected();
		Node *child = Object::cast_to<Node>(c);
		ERR_FAIL_NULL_V(child, nullptr);

		String new_name = parent->validate_child_name(child);
		if (GLOBAL_GET("editor/naming/node_name_casing").operator int() != NAME_CASING_PASCAL_CASE) {
			new_name = adjust_name_casing(new_name);
		}
		child->set_name(new_name);

		if (edited_scene) {
			parent->add_child(child, true);
			child->set_owner(edited_scene);
			undo_redo->add_do_method(parent, "add_child", child, true);
			undo_redo->add_do_method(child, "set_owner", edited_scene);
			undo_redo->add_do_reference(child);
			undo_redo->add_undo_method(parent, "remove_child", child);

			EditorDebuggerNode *ed = EditorDebuggerNode::get_singleton();
			ed->live_debug_create_node(edited_scene->get_path_to(parent), child->get_class(), new_name);

			undo_redo->add_do_method(ed, "live_debug_create_node", edited_scene->get_path_to(parent), child->get_class(), new_name);
			undo_redo->add_undo_method(ed, "live_debug_remove_node", NodePath(String(edited_scene->get_path_to(parent)).path_join(new_name)));

		} else {
			EditorNode::get_singleton()->set_edited_scene(child);
			scene_tree->update_tree();

			undo_redo->add_do_method(EditorNode::get_singleton(), "set_edited_scene", child);
			undo_redo->add_do_method(scene_tree, "update_tree");
			undo_redo->add_do_reference(child);
			undo_redo->add_undo_method(EditorNode::get_singleton(), "set_edited_scene", (Object *)nullptr);
		}
		mne->add_node(edited_scene->get_path_to(child));
		last_created = child;
	}
	_post_do_create_multi(mne);

	undo_redo->add_do_method(this, "_post_do_create_multi", mne);
	undo_redo->commit_action(false);

	return last_created;
}

void SceneTreeDock::_post_do_create(Node *p_child) {
	editor_selection->clear();
	editor_selection->add_node(p_child);
	_push_item(p_child);

	// Make editor more comfortable, so some controls don't appear super shrunk.
	Control *control = Object::cast_to<Control>(p_child);
	if (control) {
		Size2 ms = control->get_minimum_size();
		if (ms.width < 4) {
			ms.width = 40;
		}
		if (ms.height < 4) {
			ms.height = 40;
		}
		if (control->is_layout_rtl()) {
			control->set_position(control->get_position() - Vector2(ms.x, 0));
		}
		control->set_size(ms);
	}
}

void SceneTreeDock::_post_do_create_multi(Ref<MultiNodeEdit> p_child) {
	editor_selection->clear();
	for (int i = 0; i < p_child->get_node_count(); i++) {
		Node *child = edited_scene->get_node(p_child->get_node(i));
		editor_selection->add_node(child);

		// Make editor more comfortable, so some controls don't appear super shrunk.
		Control *control = Object::cast_to<Control>(child);
		if (control) {
			Size2 ms = control->get_minimum_size();
			if (ms.width < 4) {
				ms.width = 40;
			}
			if (ms.height < 4) {
				ms.height = 40;
			}
			if (control->is_layout_rtl()) {
				control->set_position(control->get_position() - Vector2(ms.x, 0));
			}
			control->set_size(ms);
		}
	}
	_push_item(p_child.ptr());

	emit_signal(SNAME("node_created"), p_child);
}

void SceneTreeDock::_create() {
	if (current_option == TOOL_NEW) {
		if (edited_scene) {
			Ref<MultiNodeEdit> mne = memnew(MultiNodeEdit);
			// If root exists in edited scene
			const HashMap<ObjectID, Object *> &selection = editor_selection->get_selection();
			if (selection.size() > 1) {
				for (const KeyValue<ObjectID, Object *> &E : selection) {
					if (Node *node = ObjectDB::get_instance<Node>(E.key)) {
						mne->add_node(edited_scene->get_path_to(node));
					}
				}
				_do_create_multi(mne);
			} else {
				Node *parent = selection.is_empty()
						? edited_scene
						: ObjectDB::get_instance<Node>(selection.begin()->key);
				_do_create(parent);
			}
		} else {
			// If no root exist in edited scene
			Node *parent = scene_root;
			ERR_FAIL_NULL(parent);
			_do_create(parent);
		}

	} else if (current_option == TOOL_CHANGE_TYPE) {
		const List<Node *> full_selection = editor_selection->get_full_selected_node_list();
		ERR_FAIL_COND(full_selection.is_empty());

		EditorUndoRedoManager *ur = EditorUndoRedoManager::get_singleton();
		ur->create_action(TTR("Change type of node(s)"), UndoRedo::MERGE_DISABLE, full_selection.front()->get());

		for (Node *n : full_selection) {
			ERR_FAIL_NULL(n);

			Node *new_node = create_dialog->instantiate_selected<Node>();
			ERR_FAIL_NULL(new_node);
			replace_node(n, new_node);
		}

		ur->commit_action(false);
	} else if (current_option == TOOL_REPARENT_TO_NEW_NODE) {
		const List<Node *> selection = editor_selection->get_top_selected_node_list();
		ERR_FAIL_COND(selection.is_empty());

		// Find top level node in selection
		bool only_one_top_node = true;

		Node *first = selection.front()->get();
		ERR_FAIL_NULL(first);
		int smaller_path_to_top = first->get_path_to(scene_root).get_name_count();
		Node *top_node = first;

		bool center_parent = EDITOR_GET("docks/scene_tree/center_node_on_reparent");
		Vector<Node *> top_level_nodes;

		for (const List<Node *>::Element *E = selection.front()->next(); E; E = E->next()) {
			Node *n = E->get();
			ERR_FAIL_NULL(n);

			int path_length = n->get_path_to(scene_root).get_name_count();

			if (top_node != n) {
				if (smaller_path_to_top > path_length) {
					top_node = n;
					smaller_path_to_top = path_length;
					only_one_top_node = true;
					if (center_parent) {
						top_level_nodes.clear();
						top_level_nodes.append(n);
					}
				} else if (smaller_path_to_top == path_length) {
					if (only_one_top_node && top_node->get_parent() != n->get_parent()) {
						only_one_top_node = false;
					}
					if (only_one_top_node && n->get_index(false) < top_node->get_index(false)) {
						top_node = n;
					}
					if (center_parent) {
						top_level_nodes.append(n);
					}
				}
			}
		}

		Node *parent = nullptr;
		int original_position = -1;
		if (only_one_top_node) {
			parent = top_node->get_parent();
			original_position = top_node->get_index(false);
		} else {
			parent = top_node->get_parent()->get_parent();
		}

		EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
		undo_redo->create_action_for_history(TTR("Reparent to New Node"), editor_data->get_current_edited_scene_history_id());

		Node *last_created = _do_create(parent);

		Vector<Node *> nodes;
		for (Node *E : selection) {
			nodes.push_back(E);
		}

		if (center_parent) {
			// Find parent type and only average positions of relevant nodes.
			Node3D *parent_node_3d = Object::cast_to<Node3D>(last_created);
			if (parent_node_3d) {
				Vector3 position;
				uint32_t node_count = 0;
				for (const Node *node : nodes) {
					const Node3D *node_3d = Object::cast_to<Node3D>(node);
					if (node_3d) {
						position += node_3d->get_global_position();
						node_count++;
					}
				}

				if (node_count > 0) {
					parent_node_3d->set_global_position(position / node_count);
				}
			}

			Node2D *parent_node_2d = Object::cast_to<Node2D>(last_created);
			if (parent_node_2d) {
				Vector2 position;
				uint32_t node_count = 0;
				for (const Node *node : nodes) {
					const Node2D *node_2d = Object::cast_to<Node2D>(node);
					if (node_2d) {
						position += node_2d->get_global_position();
						node_count++;
					}
				}

				if (node_count > 0) {
					parent_node_2d->set_global_position(position / (real_t)node_count);
				}
			}
		}

		_do_reparent(last_created, -1, nodes, true);

		if (only_one_top_node) {
			undo_redo->add_do_method(parent, "move_child", last_created, original_position);
		}
		undo_redo->commit_action();
	}

	scene_tree->get_scene_tree()->grab_focus(true);
}

void SceneTreeDock::replace_node(Node *p_node, Node *p_by_node) {
	EditorUndoRedoManager *ur = EditorUndoRedoManager::get_singleton();
	ur->create_action(TTR("Change type of node(s)"), UndoRedo::MERGE_DISABLE, p_node);

	ur->add_do_method(this, "replace_node", p_node, p_by_node, true);
	ur->add_do_reference(p_by_node);

	_replace_node(p_node, p_by_node, true);

	ur->add_undo_method(this, "replace_node", p_by_node, p_node, false);
	ur->add_undo_reference(p_node);

	perform_node_replace(nullptr, p_node, p_by_node);

	ur->commit_action(false);
}

void SceneTreeDock::_replace_node(Node *p_node, Node *p_by_node, bool p_keep_properties) {
	ERR_FAIL_COND_MSG(!p_node->is_inside_tree(), "_replace_node() can't be called on a node outside of tree. You might have called it twice.");
	Node *oldnode = p_node;
	Node *newnode = p_by_node;

	if (p_keep_properties) {
		Node *default_oldnode = nullptr;

		// If we're dealing with a custom node type, we need to create a default instance of the custom type instead of the native type for property comparison.
		if (oldnode->has_meta(SceneStringName(_custom_type_script))) {
			Ref<Script> cts = PropertyUtils::get_custom_type_script(oldnode);
			ERR_FAIL_COND_MSG(cts.is_null(), "Invalid custom type script.");
			default_oldnode = Object::cast_to<Node>(get_editor_data()->script_class_instance(cts->get_global_name()));
			if (default_oldnode) {
				default_oldnode->set_name(cts->get_global_name());
				get_editor_data()->instantiate_object_properties(default_oldnode);
			} else {
				// Legacy custom type, registered with "add_custom_type()".
				// TODO: Should probably be deprecated in 4.x.
				const EditorData::CustomType *custom_type = get_editor_data()->get_custom_type_by_path(cts->get_path());
				if (custom_type) {
					default_oldnode = Object::cast_to<Node>(get_editor_data()->instantiate_custom_type(custom_type->name, cts->get_instance_base_type()));
				}
			}
		}

		if (!default_oldnode) {
			default_oldnode = Object::cast_to<Node>(ClassDB::instantiate(oldnode->get_class()));
		}

		List<PropertyInfo> pinfo;
		oldnode->get_property_list(&pinfo);

		for (const PropertyInfo &E : pinfo) {
			if (!(E.usage & PROPERTY_USAGE_STORAGE)) {
				continue;
			}

			bool valid;
			const Variant &default_val = default_oldnode->get(E.name, &valid);
			if (!valid || default_val != oldnode->get(E.name)) {
				newnode->set(E.name, oldnode->get(E.name));
			}
		}

		memdelete(default_oldnode);
	}

	_push_item(nullptr);

	//reconnect signals
	List<MethodInfo> sl;

	oldnode->get_signal_list(&sl);
	for (const MethodInfo &E : sl) {
		List<Object::Connection> cl;
		oldnode->get_signal_connection_list(E.name, &cl);

		for (const Object::Connection &c : cl) {
			if (!(c.flags & Object::CONNECT_PERSIST)) {
				continue;
			}
			newnode->connect(c.signal.get_name(), c.callable, c.flags);
		}
	}

	// HACK: Remember size of anchored control.
	Control *old_control = Object::cast_to<Control>(oldnode);
	Size2 size;
	if (old_control) {
		size = old_control->get_size();
	}

	String newname = oldnode->get_name();
	if (oldnode == edited_scene) {
		EditorNode::get_singleton()->set_edited_scene_root(newnode, false);
	}
	oldnode->replace_by(newnode, true);

	// Re-apply size of anchored control.
	Control *new_control = Object::cast_to<Control>(newnode);
	if (old_control && new_control) {
		new_control->set_size(size);
	}

	//small hack to make collisionshapes and other kind of nodes to work
	for (int i = 0; i < newnode->get_child_count(); i++) {
		Node *c = newnode->get_child(i);
		c->call("set_transform", c->call("get_transform"));
	}
	newnode->set_name(newname);

	_push_item(newnode);
}

void SceneTreeDock::perform_node_replace(Node *p_base, Node *p_node, Node *p_by_node) {
	if (!p_base) {
		p_base = edited_scene;
	}

	if (!p_base) {
		return;
	}

	// Renaming node used in node properties.
	List<PropertyInfo> properties;
	p_base->get_property_list(&properties);

	for (const PropertyInfo &E : properties) {
		if (!(E.usage & (PROPERTY_USAGE_STORAGE | PROPERTY_USAGE_EDITOR))) {
			continue;
		}
		String propertyname = E.name;
		Variant old_variant = p_base->get(propertyname);
		Variant updated_variant = old_variant;
		String warn_message;

		if (_check_node_recursive(updated_variant, p_node, p_by_node, E.hint_string, warn_message)) {
			EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
			undo_redo->add_do_property(p_base, propertyname, updated_variant);
			undo_redo->add_undo_property(p_base, propertyname, old_variant);
			if (!warn_message.is_empty()) {
				String node_path = (String(edited_scene->get_name()) + "/" + String(edited_scene->get_path_to(p_base))).trim_suffix("/.");
				WARN_PRINT(warn_message + vformat("Removing the node from variable \"%s\" on node \"%s\".", propertyname, node_path));
			}
		}
	}

	for (int i = 0; i < p_base->get_child_count(); i++) {
		perform_node_replace(p_base->get_child(i), p_node, p_by_node);
	}
}

bool SceneTreeDock::_check_node_recursive(Variant &r_variant, Node *p_node, Node *p_by_node, const String type_hint, String &r_warn_message) {
	switch (r_variant.get_type()) {
		case Variant::OBJECT: {
			if (p_node == r_variant) {
				if (p_by_node->is_class(type_hint) || EditorNode::get_singleton()->is_object_of_custom_type(p_by_node, type_hint)) {
					r_variant = p_by_node;
				} else {
					r_variant = memnew(Object);
					r_warn_message = vformat("The node's new type is incompatible with an exported variable (expected %s, but type is %s).", type_hint, p_by_node->get_class());
				}
				return true;
			}
		} break;

		case Variant::ARRAY: {
			Array a = r_variant;
			bool updated = false;
			for (int i = 0; i < a.size(); i++) {
				Variant value = a[i];
				if (_check_node_recursive(value, p_node, p_by_node, type_hint.get_slicec(':', 1), r_warn_message)) {
					if (!updated) {
						a = a.duplicate(); // Need to duplicate for undo-redo to work.
						updated = true;
					}
					a[i] = value;
				}
			}
			if (updated) {
				r_variant = a;
				return true;
			}
		} break;
		default: {
		}
	}

	return false;
}

void SceneTreeDock::set_edited_scene(Node *p_scene) {
	edited_scene = p_scene;
	scene_tree->clear_tree();
	_update_create_root_dialog_visibility();
}

static bool _is_same_selection(const Vector<Node *> &p_first, const HashMap<ObjectID, Object *> &p_second) {
	if (p_first.size() != p_second.size()) {
		return false;
	}
	for (Node *node : p_first) {
		if (!p_second.has(node->get_instance_id())) {
			return false;
		}
	}
	return true;
}

void SceneTreeDock::clear_previous_node_selection() {
	for (const ObjectID &id : node_previous_selection) {
		Node *node = ObjectDB::get_instance<Node>(id);
		if (node) {
			node->disconnect(CoreStringName(script_changed), callable_mp(this, &SceneTreeDock::_queue_update_script_button));
		}
	}
	node_previous_selection.clear();
}

void SceneTreeDock::set_selection(const Vector<Node *> &p_nodes) {
	// If the nodes selected are the same independently of order then return early.
	if (_is_same_selection(p_nodes, editor_selection->get_selection())) {
		return;
	}
	editor_selection->clear();
	for (Node *node : p_nodes) {
		editor_selection->add_node(node);
	}
}

void SceneTreeDock::set_selected(Node *p_node, bool p_emit_selected) {
	scene_tree->set_selected(p_node, p_emit_selected);
}

void SceneTreeDock::highlight_node(Node *p_node) {
	TreeItem *item = scene_tree->get_node_item(p_node);
	ERR_FAIL_NULL(item);

	TreeItem *parent = item->get_parent();
	while (parent) {
		parent->set_collapsed(false);
		parent = parent->get_parent();
	}

	Tree *tree = scene_tree->get_scene_tree();
	tree->scroll_to_item(item);
	tree->queue_redraw();
	highlighted_item = item->get_instance_id();

	highlight_timer = 3.5;
	set_process_internal(true);
}

void SceneTreeDock::_new_scene_from(const String &p_file) {
	const List<Node *> selection = editor_selection->get_top_selected_node_list();

	if (selection.size() != 1) {
		accept->set_text(TTR("This operation requires a single selected node."));
		accept->popup_centered();
		return;
	}

	if (EditorNode::get_singleton()->is_scene_open(p_file)) {
		accept->set_text(TTR("Can't overwrite scene that is still open!"));
		accept->popup_centered();
		return;
	}

	Node *base = selection.front()->get();

	HashMap<const Node *, Node *> duplimap;
	HashMap<const Node *, Node *> inverse_duplimap;
	Node *copy = base->duplicate_from_editor(duplimap);

	for (const KeyValue<const Node *, Node *> &item : duplimap) {
		inverse_duplimap[item.value] = const_cast<Node *>(item.key);
	}

	if (copy) {
		// Handle Unique Nodes.
		for (int i = 0; i < copy->get_child_count(false); i++) {
			_set_node_owner_recursive(copy->get_child(i, false), copy, inverse_duplimap);
		}
		// Root node cannot ever be unique name in its own Scene!
		copy->set_unique_name_in_owner(false);

		const Dictionary dict = new_scene_from_dialog->get_selected_options();
		bool reset_position = dict.get(TTR("Reset Position"), true);
		bool reset_scale = dict.get(TTR("Reset Scale"), false);
		bool reset_rotation = dict.get(TTR("Reset Rotation"), false);

		Node2D *copy_2d = Object::cast_to<Node2D>(copy);
		if (copy_2d != nullptr) {
			if (reset_position) {
				copy_2d->set_position(Vector2(0, 0));
			}
			if (reset_rotation) {
				copy_2d->set_rotation(0);
			}
			if (reset_scale) {
				copy_2d->set_scale(Size2(1, 1));
			}
		}
		Node3D *copy_3d = Object::cast_to<Node3D>(copy);
		if (copy_3d != nullptr) {
			if (reset_position) {
				copy_3d->set_position(Vector3(0, 0, 0));
			}
			if (reset_rotation) {
				copy_3d->set_rotation(Vector3(0, 0, 0));
			}
			if (reset_scale) {
				copy_3d->set_scale(Vector3(1, 1, 1));
			}
		}

		Ref<PackedScene> sdata = memnew(PackedScene);
		Error err = sdata->pack(copy);
		memdelete(copy);

		if (err != OK) {
			accept->set_text(TTR("Couldn't save new scene. Likely dependencies (instances) couldn't be satisfied."));
			accept->popup_centered();
			return;
		}

		int flg = 0;
		if (EDITOR_GET("filesystem/on_save/compress_binary_resources")) {
			flg |= ResourceSaver::FLAG_COMPRESS;
		}

		err = ResourceSaver::save(sdata, p_file, flg);
		if (err != OK) {
			accept->set_text(TTR("Error saving scene."));
			accept->popup_centered();
			return;
		}
		_replace_with_branch_scene(p_file, base);
	} else {
		accept->set_text(TTR("Error duplicating scene to save it."));
		accept->popup_centered();
		return;
	}
}

void SceneTreeDock::_set_node_owner_recursive(Node *p_node, Node *p_owner, const HashMap<const Node *, Node *> &p_inverse_duplimap) {
	HashMap<const Node *, Node *>::ConstIterator E = p_inverse_duplimap.find(p_node);

	if (E) {
		const Node *original = E->value;
		if (original->get_owner()) {
			p_node->set_owner(p_owner);
		}
	}

	for (int i = 0; i < p_node->get_child_count(false); i++) {
		_set_node_owner_recursive(p_node->get_child(i, false), p_owner, p_inverse_duplimap);
	}
}

static bool _is_node_visible(Node *p_node) {
	if (!p_node->get_owner()) {
		return false;
	}
	if (p_node->get_owner() != EditorNode::get_singleton()->get_edited_scene() && !EditorNode::get_singleton()->get_edited_scene()->is_editable_instance(p_node->get_owner())) {
		return false;
	}

	return true;
}

void SceneTreeDock::_normalize_drop(Node *&to_node, int &to_pos, int p_type) {
	// Drop as last child, by default.
	to_pos = -1;

	if (p_type == -1) {
		// Drop as sibling, above.
		if (to_node == EditorNode::get_singleton()->get_edited_scene()) {
			to_node = nullptr;
			ERR_FAIL_MSG("Cannot perform drop above the root node!");
		}

		to_pos = to_node->get_index(false);
		to_node = to_node->get_parent();
	} else if (p_type == 1) {
		// Drop as child of root node if out of bounds.
		if (to_node == EditorNode::get_singleton()->get_edited_scene()) {
			to_pos = -1;
			return;
		}

		// Drop as sibling, below, by using indent space or when children are collapsed.
		Node *lower_sibling = nullptr;

		for (int i = to_node->get_index(false) + 1; i < to_node->get_parent()->get_child_count(false); i++) {
			Node *c = to_node->get_parent()->get_child(i, false);
			if (_is_node_visible(c)) {
				lower_sibling = c;
				break;
			}
		}

		if (lower_sibling) {
			to_pos = lower_sibling->get_index(false);
		}

		to_node = to_node->get_parent();
	} else if (p_type == 2) {
		// Drop as first visible child, among others.
		to_pos = 0;
		int sibling_count = to_node->get_child_count();
		while (to_pos < sibling_count && !_is_node_visible(to_node->get_child(to_pos, false))) {
			to_pos++;
		}
	}
}

void SceneTreeDock::_files_dropped(const Vector<String> &p_files, Node *p_to_node, int p_type) {
	ERR_FAIL_NULL(p_to_node);
	ERR_FAIL_COND(p_files.is_empty());

	const String &res_path = p_files[0];
	const StringName res_type = EditorFileSystem::get_singleton()->get_file_type(res_path);
	const bool is_dropping_scene = ClassDB::is_parent_class(res_type, "PackedScene");

	// Dropping as property.
	if (p_type == 0 && p_files.size() == 1 && !is_dropping_scene) {
		List<String> valid_properties;

		List<PropertyInfo> pinfo;
		p_to_node->get_property_list(&pinfo);

		for (const PropertyInfo &p : pinfo) {
			if (!(p.usage & PROPERTY_USAGE_EDITOR) || !(p.usage & PROPERTY_USAGE_STORAGE) || p.hint != PROPERTY_HINT_RESOURCE_TYPE) {
				continue;
			}
			Vector<String> valid_types = p.hint_string.split(",");

			for (const String &prop_type : valid_types) {
				if (res_type == prop_type || ClassDB::is_parent_class(res_type, prop_type) || EditorNode::get_editor_data().script_class_is_parent(res_type, prop_type)) {
					valid_properties.push_back(p.name);
					break;
				}
			}
		}

		if (valid_properties.size() > 1) {
			property_drop_node = p_to_node;
			resource_drop_path = res_path;

			const EditorPropertyNameProcessor::Style style = InspectorDock::get_singleton()->get_property_name_style();
			menu_properties->clear();
			for (const String &p : valid_properties) {
				menu_properties->add_item(EditorPropertyNameProcessor::get_singleton()->process_name(p, style, p, p_to_node->get_class_name()));
				menu_properties->set_item_metadata(-1, p);
			}

			menu_properties->reset_size();
			menu_properties->set_position(get_screen_position() + get_local_mouse_position());
			menu_properties->popup();
			return;
		}
		if (!valid_properties.is_empty()) {
			_perform_property_drop(p_to_node, valid_properties.front()->get(), ResourceLoader::load(res_path));
			return;
		}
	}

	// Either instantiate scenes or create AudioStreamPlayers.
	int to_pos = -1;
	_normalize_drop(p_to_node, to_pos, p_type);
	if (is_dropping_scene) {
		_perform_instantiate_scenes(p_files, p_to_node, to_pos);
	} else if (ClassDB::is_parent_class(res_type, "AudioStream")) {
		_perform_create_audio_stream_players(p_files, p_to_node, to_pos);
	}
}

void SceneTreeDock::_script_dropped(const String &p_file, Node *p_to_node) {
	ERR_FAIL_NULL(p_to_node);

	Ref<Script> scr = ResourceLoader::load(p_file);
	ERR_FAIL_COND(scr.is_null());

	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	if (Input::get_singleton()->is_key_pressed(Key::CMD_OR_CTRL)) {
		Object *obj = ClassDB::instantiate(scr->get_instance_base_type());
		ERR_FAIL_NULL(obj);

		Node *new_node = Object::cast_to<Node>(obj);
		if (!new_node) {
			if (!obj->is_ref_counted()) {
				memdelete(obj);
			}
			ERR_FAIL_MSG("Script does not extend Node-derived type.");
		}
		new_node->set_name(Node::adjust_name_casing(p_file.get_file().get_basename()));
		new_node->set_script(scr);

		undo_redo->create_action(TTR("Instantiate Script"));
		undo_redo->add_do_method(p_to_node, "add_child", new_node, true);
		undo_redo->add_do_method(new_node, "set_owner", edited_scene);
		undo_redo->add_do_method(editor_selection, "clear");
		undo_redo->add_do_method(editor_selection, "add_node", new_node);
		undo_redo->add_do_reference(new_node);
		undo_redo->add_undo_method(p_to_node, "remove_child", new_node);

		EditorDebuggerNode *ed = EditorDebuggerNode::get_singleton();
		undo_redo->add_do_method(ed, "live_debug_create_node", edited_scene->get_path_to(p_to_node), new_node->get_class(), new_node->get_name());
		undo_redo->add_undo_method(ed, "live_debug_remove_node", NodePath(String(edited_scene->get_path_to(p_to_node)).path_join(new_node->get_name())));
		undo_redo->commit_action();
	} else {
		// Check if dropped script is compatible.
		if (p_to_node->has_meta(SceneStringName(_custom_type_script))) {
			Ref<Script> ct_scr = PropertyUtils::get_custom_type_script(p_to_node);
			if (!scr->inherits_script(ct_scr)) {
				String custom_type_name = ct_scr->get_global_name();

				// Legacy custom type, registered with "add_custom_type()".
				if (custom_type_name.is_empty()) {
					const EditorData::CustomType *custom_type = get_editor_data()->get_custom_type_by_path(ct_scr->get_path());
					if (custom_type) {
						custom_type_name = custom_type->name;
					} else {
						custom_type_name = TTR("<unknown>");
					}
				}

				WARN_PRINT_ED(vformat("Script does not extend type: '%s'.", custom_type_name));
				return;
			}
		}

		undo_redo->create_action(TTR("Attach Script"), UndoRedo::MERGE_DISABLE, p_to_node);
		undo_redo->add_do_method(InspectorDock::get_singleton(), "store_script_properties", p_to_node);
		undo_redo->add_undo_method(InspectorDock::get_singleton(), "store_script_properties", p_to_node);
		undo_redo->add_do_method(p_to_node, "set_script", scr);
		undo_redo->add_undo_method(p_to_node, "set_script", p_to_node->get_script());
		undo_redo->add_do_method(InspectorDock::get_singleton(), "apply_script_properties", p_to_node);
		undo_redo->add_undo_method(InspectorDock::get_singleton(), "apply_script_properties", p_to_node);
		undo_redo->add_do_method(this, "_queue_update_script_button");
		undo_redo->add_undo_method(this, "_queue_update_script_button");
		undo_redo->commit_action();
	}
}

void SceneTreeDock::_nodes_dragged(const Array &p_nodes, Node *p_to_node, int p_type) {
	if (!p_to_node) {
		return;
	}

	const List<Node *> selection = editor_selection->get_top_selected_node_list();

	if (!_validate_no_foreign_selected(selection)) {
		return;
	}

	if (selection.is_empty()) {
		return; //nothing to reparent
	}

	Vector<Node *> nodes;
	for (Node *E : selection) {
		nodes.push_back(E);
	}

	int to_pos = -1;

	_normalize_drop(p_to_node, to_pos, p_type);
	_do_reparent(p_to_node, to_pos, nodes, !Input::get_singleton()->is_key_pressed(Key::SHIFT));
}

void SceneTreeDock::_add_children_to_popup(Object *p_obj, int p_depth) {
	if (p_depth > 8) {
		return;
	}

	List<PropertyInfo> pinfo;
	p_obj->get_property_list(&pinfo);
	for (const PropertyInfo &E : pinfo) {
		if (!(E.usage & PROPERTY_USAGE_EDITOR)) {
			continue;
		}
		if (E.hint != PROPERTY_HINT_RESOURCE_TYPE) {
			continue;
		}

		Variant value = p_obj->get(E.name);
		if (value.get_type() != Variant::OBJECT) {
			continue;
		}
		Object *obj = value;
		if (!obj) {
			continue;
		}

		Ref<Texture2D> icon = EditorNode::get_singleton()->get_object_icon(obj);

		if (menu->get_item_count() == 0) {
			menu->add_submenu_node_item(TTRC("Sub-Resources"), menu_subresources);
		}
		menu_subresources->add_icon_item(icon, E.name.capitalize(), EDIT_SUBRESOURCE_BASE + subresources.size());
		menu_subresources->set_item_indent(-1, p_depth);
		subresources.push_back(obj->get_instance_id());

		_add_children_to_popup(obj, p_depth + 1);
	}
}

void SceneTreeDock::_tree_rmb(const Vector2 &p_menu_pos) {
	ERR_FAIL_COND(!EditorNode::get_singleton()->get_edited_scene());
	menu->clear(false);

	const List<Node *> selection = editor_selection->get_top_selected_node_list(); // Only the top-level selected nodes.
	List<Node *> full_selection = editor_selection->get_full_selected_node_list(); // All selected nodes.

	scene_tree->get_scene_tree()->grab_focus(true);

	if (selection.is_empty()) {
		if (!profile_allow_editing) {
			return;
		}

		menu->add_icon_shortcut(get_editor_theme_icon(SNAME("Add")), ED_GET_SHORTCUT("scene_tree/add_child_node"), TOOL_NEW);
		menu->add_icon_shortcut(get_editor_theme_icon(SNAME("Instance")), ED_GET_SHORTCUT("scene_tree/instantiate_scene"), TOOL_INSTANTIATE);

		if (EditorContextMenuPluginManager::get_singleton()->has_plugins_for_slot(EditorContextMenuPlugin::CONTEXT_SLOT_SCENE_TREE)) {
			EditorContextMenuPluginManager::get_singleton()->add_options_from_plugins(menu, EditorContextMenuPlugin::CONTEXT_SLOT_SCENE_TREE, SceneTreeDock::_get_context_data(List<Node *>()));
#ifndef DISABLE_DEPRECATED
			EditorContextMenuPluginManager::get_singleton()->add_options_from_plugins(menu, EditorContextMenuPlugin::CONTEXT_SLOT_SCENE_TREE, PackedStringArray(), TypedArray<Node>(), 500);
#endif
		}

		menu->reset_size();
		menu->set_position(p_menu_pos);
		menu->popup();
		return;
	}

	bool section_started = false;
	bool section_ended = false;

// Marks beginning of a new separated section. When used multiple times in a row, only first use has effect.
#define BEGIN_SECTION() \
	{ \
		if (section_ended) { \
			section_ended = false; \
			menu->add_separator(); \
		} \
		section_started = true; \
	}
// Marks end of a section.
#define END_SECTION() \
	{ \
		if (section_started) { \
			section_ended = true; \
			section_started = false; \
		} \
	}

	Ref<Script> existing_script;
	bool existing_script_removable = true;
	bool allow_attach_new_script = true;
	if (selection.size() > 0) {
		BEGIN_SECTION()
		Node *selected = selection.front()->get();

		if (profile_allow_editing) {
			subresources.clear();
			menu_subresources->clear();
			menu_subresources->reset_size();
			if (selection.size() == 1) {
				_add_children_to_popup(selected, 0);
				if (menu->get_item_count() > 0) {
					menu->add_separator();
				}
			}

			menu->add_icon_shortcut(get_editor_theme_icon(SNAME("Add")), ED_GET_SHORTCUT("scene_tree/add_child_node"), TOOL_NEW);
			menu->add_icon_shortcut(get_editor_theme_icon(SNAME("Instance")), ED_GET_SHORTCUT("scene_tree/instantiate_scene"), TOOL_INSTANTIATE);
		}
		menu->add_icon_shortcut(get_editor_theme_icon(SNAME("Collapse")), ED_GET_SHORTCUT("scene_tree/expand_collapse_all"), TOOL_EXPAND_COLLAPSE);

		if (selection.size() == 1) {
			existing_script = selected->get_script();
		}

		if (EditorNode::get_singleton()->get_object_custom_type_base(selected) == existing_script) {
			existing_script_removable = false;
		}

		if (selected->has_meta(SceneStringName(_custom_type_script))) {
			allow_attach_new_script = false;
		}
		END_SECTION()
	}

	bool can_rename = true;
	bool can_replace = true;

	if (profile_allow_editing) {
		for (Node *E : full_selection) {
			if (E != edited_scene && E->is_instance()) {
				// E is a scene instance.
				can_replace = false;
			}

			if (E != edited_scene && E->get_owner() != edited_scene) {
				// E is a foreign node (editable children).
				can_replace = false;
				can_rename = false;
			}

			if (edited_scene->get_scene_inherited_state().is_valid()) {
				if (E == edited_scene) {
					// E is the root node in an inherited scene.
					can_replace = false;
				} else if (edited_scene->get_scene_inherited_state()->find_node_by_path(edited_scene->get_path_to(E)) >= 0) {
					// E is a child node in an inherited scene.
					can_replace = false;
					can_rename = false;
				}
			}

			if (!can_rename && !can_replace) {
				break;
			}
		}

		BEGIN_SECTION()
		menu->add_icon_shortcut(get_editor_theme_icon(SNAME("ActionCut")), ED_GET_SHORTCUT("scene_tree/cut_node"), TOOL_CUT);
		menu->add_icon_shortcut(get_editor_theme_icon(SNAME("ActionCopy")), ED_GET_SHORTCUT("scene_tree/copy_node"), TOOL_COPY);

		if (!node_clipboard.is_empty()) {
			bool is_paste_icon_added = false; // Only add an icon to the first "paste" option.

			if (selection.size() == 1) {
				menu->add_icon_shortcut(get_editor_theme_icon(SNAME("ActionPaste")), ED_GET_SHORTCUT("scene_tree/paste_node"), TOOL_PASTE);
				is_paste_icon_added = true;

				if (selection.front()->get() != edited_scene) {
					menu->add_shortcut(ED_GET_SHORTCUT("scene_tree/paste_node_as_sibling"), TOOL_PASTE_AS_SIBLING);
				}
			}

			if (selection.size() >= 1) {
				if ((selection.front()->get() != edited_scene) && (can_rename || can_replace)) {
					menu->add_shortcut(ED_GET_SHORTCUT("scene_tree/paste_node_as_replacement"), TOOL_PASTE_AS_REPLACEMENT);
					if (!is_paste_icon_added) {
						menu->set_item_icon(-1, get_editor_theme_icon(SNAME("ActionPaste")));
						is_paste_icon_added = true;
					}
				}
			}
		}

		if (scene_tree->get_selected() != edited_scene) {
			menu->add_icon_shortcut(get_editor_theme_icon(SNAME("Duplicate")), ED_GET_SHORTCUT("scene_tree/duplicate"), TOOL_DUPLICATE);
		}
		END_SECTION()
	}

	if (profile_allow_script_editing) {
		if (full_selection.size() == 1) {
			BEGIN_SECTION()
			if (allow_attach_new_script) {
				menu->add_icon_shortcut(get_editor_theme_icon(SNAME("ScriptCreate")), ED_GET_SHORTCUT("scene_tree/attach_script"), TOOL_ATTACH_SCRIPT);
			}

			if (existing_script.is_valid() && !existing_script->is_built_in()) {
				menu->add_icon_shortcut(get_editor_theme_icon(SNAME("ScriptExtend")), ED_GET_SHORTCUT("scene_tree/extend_script"), TOOL_EXTEND_SCRIPT);
			}
		}
		if (existing_script.is_valid() && existing_script_removable) {
			BEGIN_SECTION()
			menu->add_icon_shortcut(get_editor_theme_icon(SNAME("ScriptRemove")), ED_GET_SHORTCUT("scene_tree/detach_script"), TOOL_DETACH_SCRIPT);
		} else if (full_selection.size() > 1) {
			bool script_exists = false;
			for (Node *E : full_selection) {
				if (!E->get_script().is_null()) {
					script_exists = true;
					break;
				}
			}

			if (script_exists) {
				BEGIN_SECTION()
				menu->add_icon_shortcut(get_editor_theme_icon(SNAME("ScriptRemove")), ED_GET_SHORTCUT("scene_tree/detach_script"), TOOL_DETACH_SCRIPT);
			}
		}
		END_SECTION()
	}

	if (profile_allow_editing) {
		if (can_rename || can_replace) {
			BEGIN_SECTION()
			if (can_rename) {
				menu->add_icon_shortcut(get_editor_theme_icon(SNAME("Rename")), ED_GET_SHORTCUT("scene_tree/rename"), TOOL_RENAME);
				if (full_selection.size() > 1) {
					menu->add_shortcut(ED_GET_SHORTCUT("scene_tree/batch_rename"), TOOL_BATCH_RENAME);
				}
			}

			if (can_replace) {
				menu->add_icon_shortcut(get_editor_theme_icon(SNAME("Reload")), ED_GET_SHORTCUT("scene_tree/change_node_type"), TOOL_CHANGE_TYPE);
			}
			END_SECTION()
		}

		if (scene_tree->get_selected() != edited_scene) {
			BEGIN_SECTION()
			menu->add_icon_shortcut(get_editor_theme_icon(SNAME("MoveUp")), ED_GET_SHORTCUT("scene_tree/move_up"), TOOL_MOVE_UP);
			menu->add_icon_shortcut(get_editor_theme_icon(SNAME("MoveDown")), ED_GET_SHORTCUT("scene_tree/move_down"), TOOL_MOVE_DOWN);
			menu->add_icon_shortcut(get_editor_theme_icon(SNAME("MoveLeft")), ED_GET_SHORTCUT("scene_tree/move_left"), TOOL_MOVE_LEFT);
			menu->add_icon_shortcut(get_editor_theme_icon(SNAME("MoveRight")), ED_GET_SHORTCUT("scene_tree/move_right"), TOOL_MOVE_RIGHT);
			menu->add_icon_shortcut(get_editor_theme_icon(SNAME("Reparent")), ED_GET_SHORTCUT("scene_tree/reparent"), TOOL_REPARENT);
			menu->add_icon_shortcut(get_editor_theme_icon(SNAME("ReparentToNewNode")), ED_GET_SHORTCUT("scene_tree/reparent_to_new_node"), TOOL_REPARENT_TO_NEW_NODE);
			if (selection.size() == 1) {
				menu->add_icon_shortcut(get_editor_theme_icon(SNAME("NewRoot")), ED_GET_SHORTCUT("scene_tree/make_root"), TOOL_MAKE_ROOT);
			}
			END_SECTION()
		}
	}

	bool is_tool_scene_open_available = false;
	bool is_tool_scene_open_inherited_available = false;
	bool is_top_level = false;
	bool is_external = false;
	if (selection.size() == 1) {
		if (profile_allow_editing) {
			BEGIN_SECTION()
			menu->add_icon_shortcut(get_editor_theme_icon(SNAME("CreateNewSceneFrom")), ED_GET_SHORTCUT("scene_tree/save_branch_as_scene"), TOOL_NEW_SCENE_FROM);
		}
		is_external = _is_external(selection.front()->get());
		is_top_level = _is_top_level(selection.front()->get());
		if (is_external) {
			bool is_inherited = selection.front()->get()->get_scene_inherited_state().is_valid();
			if (is_inherited && is_top_level) {
				if (profile_allow_editing) {
					BEGIN_SECTION()
					menu->add_item(TTR("Clear Inheritance"), TOOL_SCENE_CLEAR_INHERITANCE);
					END_SECTION()
				}
				is_tool_scene_open_inherited_available = true;
			}
			is_tool_scene_open_inherited_available = true;
		}
	}

	TypedArray<Node> selected_nodes = editor_selection->get_selected_nodes();
	is_top_level = selected_nodes.all(callable_mp(this, &SceneTreeDock::_is_top_level));
	is_external = selected_nodes.all(callable_mp(this, &SceneTreeDock::_is_external));

	if (is_external) {
		if (!is_top_level) {
			List<Node *> full_selection_list = editor_selection->get_full_selected_node_list();
			ItemCheckState editable_state = _is_editable_children(full_selection_list);
			ItemCheckState placeholder_state = _is_placeholder(full_selection_list);
			if (profile_allow_editing) {
				BEGIN_SECTION()
				menu->add_item(TTR("Make Local"), TOOL_SCENE_MAKE_LOCAL);

				menu->add_check_item(TTR("Editable Children"), TOOL_SCENE_EDITABLE_CHILDREN);
				menu->set_item_shortcut(-1, ED_GET_SHORTCUT("scene_tree/toggle_editable_children"));
				if (editable_state != STATE_INDETERMINATE) {
					menu->set_item_checked(-1, bool(editable_state));
				} else {
					menu->set_item_indeterminate(-1, true);
				}

				menu->add_check_item(TTR("Load as Placeholder"), TOOL_SCENE_USE_PLACEHOLDER);
				if (placeholder_state != STATE_INDETERMINATE) {
					menu->set_item_checked(-1, bool(placeholder_state));
				} else {
					menu->set_item_indeterminate(-1, true);
				}

				END_SECTION()
			}
			is_tool_scene_open_available = true;
		}
	}

	if (selection.size() == 1) {
		if (full_selection.size() == 1) {
			BEGIN_SECTION()
			menu->add_icon_shortcut(get_editor_theme_icon(SNAME("CopyNodePath")), ED_GET_SHORTCUT("scene_tree/copy_node_path"), TOOL_COPY_NODE_PATH);
			END_SECTION()
		}
	}

	if (profile_allow_editing) {
		// Allow multi-toggling scene unique names but only if all selected nodes are owned by the edited scene root.
		bool all_owned = true;
		for (Node *node : full_selection) {
			if (node->get_owner() != EditorNode::get_singleton()->get_edited_scene()) {
				all_owned = false;
				break;
			}
		}
		if (all_owned) {
			// Group "toggle_unique_name" with "copy_node_path", if it is available.
			if (menu->get_item_index(TOOL_COPY_NODE_PATH) == -1) {
				BEGIN_SECTION()
			}
			ItemCheckState unique_name_state = _is_unique_name(full_selection);
			menu->add_icon_check_item(get_editor_theme_icon(SNAME("SceneUniqueName")), TTRC("Access as Unique Name"), TOOL_TOGGLE_SCENE_UNIQUE_NAME);
			menu->set_item_shortcut(-1, ED_GET_SHORTCUT("scene_tree/toggle_unique_name"));
			if (unique_name_state != STATE_INDETERMINATE) {
				menu->set_item_checked(-1, bool(unique_name_state));
			} else {
				menu->set_item_indeterminate(-1, true);
			}
		}
		END_SECTION()
	}

	BEGIN_SECTION()
	// Group "open_in_editor" with "show_in_file_system", if it is available.
	if (is_tool_scene_open_inherited_available) {
		menu->add_icon_item(get_editor_theme_icon(SNAME("Load")), TTRC("Open in Editor"), TOOL_SCENE_OPEN_INHERITED);
		menu->set_item_shortcut(-1, ED_GET_SHORTCUT("scene_tree/open_scene_in_editor"));
	} else if (is_tool_scene_open_available) {
		menu->add_icon_item(get_editor_theme_icon(SNAME("Load")), TTRC("Open in Editor"), TOOL_SCENE_OPEN);
		menu->set_item_shortcut(-1, ED_GET_SHORTCUT("scene_tree/open_scene_in_editor"));
	}

	if (full_selection.size() == 1) {
		bool is_show_in_file_system_icon_added = false; // Only add an icon to the first "show_in_file_system" option.
		Node *selected_node = selection.front()->get();

		if (selected_node->is_instance()) {
			menu->add_icon_shortcut(get_editor_theme_icon(SNAME("ShowInFileSystem")), ED_GET_SHORTCUT("scene_tree/show_in_file_system"), TOOL_SHOW_IN_FILE_SYSTEM);
			is_show_in_file_system_icon_added = true;
		}

		if (selected_node == edited_scene && selected_node->get_scene_inherited_state().is_valid()) {
			menu->add_shortcut(ED_GET_SHORTCUT("scene_tree/show_in_file_system_inherited"), TOOL_SHOW_IN_FILE_SYSTEM_INHERITED);
			if (!is_show_in_file_system_icon_added) {
				menu->set_item_icon(-1, get_editor_theme_icon(SNAME("ShowInFileSystem")));
				is_show_in_file_system_icon_added = true;
			}
		}
	}

	menu->add_icon_item(get_editor_theme_icon(SNAME("Help")), TTRC("Open Documentation"), TOOL_OPEN_DOCUMENTATION);

	if (profile_allow_editing) {
		menu->add_separator();
		menu->add_icon_shortcut(get_editor_theme_icon(SNAME("Remove")), ED_GET_SHORTCUT("scene_tree/delete"), TOOL_ERASE);
	}
	END_SECTION()

#undef BEGIN_SECTION
#undef END_SECTION

	if (EditorContextMenuPluginManager::get_singleton()->has_plugins_for_slot(EditorContextMenuPlugin::CONTEXT_SLOT_SCENE_TREE)) {
		EditorContextMenuPlugin::OptionsData context_data = SceneTreeDock::_get_context_data(selection);
		EditorContextMenuPluginManager::get_singleton()->add_options_from_plugins(menu, EditorContextMenuPlugin::CONTEXT_SLOT_SCENE_TREE, context_data);

#ifndef DISABLE_DEPRECATED
		Vector<String> p_paths;
		Node *root = EditorNode::get_singleton()->get_edited_scene();
		for (const Node *node : selection) {
			const String node_path = (String)root->get_path().rel_path_to(node->get_path());
			p_paths.push_back(node_path);
		}
		EditorContextMenuPluginManager::get_singleton()->add_options_from_plugins(menu, EditorContextMenuPlugin::CONTEXT_SLOT_SCENE_TREE, p_paths, context_data["selected_nodes"], 500);
#endif
	}

	menu->reset_size();
	menu->set_position(p_menu_pos);
	menu->popup();
}

void SceneTreeDock::_setup_tree_menu() {
	PopupMenu *tree_menu = button_tree_menu->get_popup();

	tree_menu->add_check_item(TTRC("Auto Expand to Selected"), TOOL_AUTO_EXPAND);

	tree_menu->add_check_item(TTRC("Center Node on Reparent"), TOOL_CENTER_PARENT);
	tree_menu->set_item_tooltip(-1, TTRC("If enabled, Reparent to New Node will create the new node in the center of the selected nodes, if possible."));

	tree_menu->add_check_item(TTRC("Hide Filtered Out Parents"), TOOL_HIDE_FILTERED_OUT_PARENTS);

	tree_menu->add_separator();
	tree_menu->add_check_item(TTRC("Show Accessibility Warnings"), TOOL_ACCESSIBILITY_WARNINGS);

	PopupMenu *resource_list = memnew(PopupMenu);
	resource_list->set_auto_translate_mode(AUTO_TRANSLATE_MODE_DISABLED);
	resource_list->connect("about_to_popup", callable_mp(this, &SceneTreeDock::_list_all_subresources).bind(resource_list));
	resource_list->connect("index_pressed", callable_mp(this, &SceneTreeDock::_edit_subresource).bind(resource_list));
	tree_menu->add_submenu_node_item(TTRC("All Scene Sub-Resources"), resource_list);

	_append_filter_options_to(tree_menu);
}

void SceneTreeDock::_update_tree_menu() {
	PopupMenu *tree_menu = button_tree_menu->get_popup();
	tree_menu->set_item_checked(tree_menu->get_item_index(TOOL_AUTO_EXPAND), EDITOR_GET("docks/scene_tree/auto_expand_to_selected"));
	tree_menu->set_item_checked(tree_menu->get_item_index(TOOL_CENTER_PARENT), EDITOR_GET("docks/scene_tree/center_node_on_reparent"));
	tree_menu->set_item_checked(tree_menu->get_item_index(TOOL_HIDE_FILTERED_OUT_PARENTS), EDITOR_GET("docks/scene_tree/hide_filtered_out_parents"));
	tree_menu->set_item_checked(tree_menu->get_item_index(TOOL_ACCESSIBILITY_WARNINGS), EDITOR_GET("docks/scene_tree/accessibility_warnings"));
}

void SceneTreeDock::_filter_changed(const String &p_filter) {
	scene_tree->set_filter(p_filter);

	String warning = scene_tree->get_filter_term_warning();
	if (!warning.is_empty()) {
		filter->add_theme_icon_override(SNAME("clear"), get_editor_theme_icon(SNAME("NodeWarning")));
		filter->set_tooltip_text(warning);
	} else {
		filter->remove_theme_icon_override(SNAME("clear"));
		filter->set_tooltip_text(TTRC("Filter nodes by entering a part of their name, type (if prefixed with \"type:\" or \"t:\")\nor group (if prefixed with \"group:\" or \"g:\"). Filtering is case-insensitive."));
	}
}

void SceneTreeDock::_filter_gui_input(const Ref<InputEvent> &p_event) {
	Ref<InputEventMouseButton> mb = p_event;
	if (mb.is_null()) {
		return;
	}

	if (mb->is_pressed() && mb->get_button_index() == MouseButton::MIDDLE) {
		if (filter_quick_menu == nullptr) {
			filter_quick_menu = memnew(PopupMenu);
			filter_quick_menu->set_theme_type_variation("FlatMenuButton");
			_append_filter_options_to(filter_quick_menu);
			filter_quick_menu->connect(SceneStringName(id_pressed), callable_mp(this, &SceneTreeDock::_filter_option_selected));
			filter->add_child(filter_quick_menu);
		}

		filter_quick_menu->set_position(get_screen_position() + get_local_mouse_position());
		filter_quick_menu->reset_size();
		filter_quick_menu->popup();
		filter_quick_menu->grab_focus();
		accept_event();
	}
}

void SceneTreeDock::_filter_option_selected(int p_option) {
	String filter_parameter;
	switch (p_option) {
		case FILTER_BY_TYPE: {
			filter_parameter = "type";
		} break;
		case FILTER_BY_GROUP: {
			filter_parameter = "group";
		} break;
	}

	if (!filter_parameter.is_empty()) {
		set_filter((get_filter() + " " + filter_parameter + ":").strip_edges());
		filter->set_caret_column(filter->get_text().length());
		filter->grab_focus();
	}
}

void SceneTreeDock::_append_filter_options_to(PopupMenu *p_menu) {
	if (p_menu->get_item_count() > 0) {
		p_menu->add_separator();
	}

	p_menu->add_item(TTRC("Filter by Type"), FILTER_BY_TYPE);
	p_menu->set_item_tooltip(-1, TTRC("Selects all Nodes of the given type.\nInserts \"type:\". You can also use the shorthand \"t:\"."));

	p_menu->add_item(TTRC("Filter by Group"), FILTER_BY_GROUP);
	p_menu->set_item_tooltip(-1, TTRC("Selects all Nodes belonging to the given group.\nIf empty, selects any Node belonging to any group.\nInserts \"group:\". You can also use the shorthand \"g:\"."));
}

String SceneTreeDock::get_filter() {
	return filter->get_text();
}

void SceneTreeDock::set_filter(const String &p_filter) {
	filter->set_text(p_filter);
	scene_tree->set_filter(p_filter);
}

void SceneTreeDock::save_branch_to_file(const String &p_directory) {
	new_scene_from_dialog->set_current_dir(p_directory);
	determine_path_automatically = false;
	_tool_selected(TOOL_NEW_SCENE_FROM);
}

void SceneTreeDock::_focus_node() {
	Node *node = scene_tree->get_selected();
	// This method handles the item_icon_double_clicked signal and there is no guarantee anything is actually selected.
	if (!node) {
		return;
	}

	if (node->is_class("CanvasItem")) {
		CanvasItemEditorPlugin *editor = Object::cast_to<CanvasItemEditorPlugin>(editor_data->get_editor_by_name("2D"));
		editor->get_canvas_item_editor()->focus_selection();
	} else {
		Node3DEditorPlugin *editor = Object::cast_to<Node3DEditorPlugin>(editor_data->get_editor_by_name("3D"));
		editor->get_spatial_editor()->get_editor_viewport(0)->focus_selection();
	}
}

void SceneTreeDock::attach_script_to_selected(bool p_extend) {
	if (ScriptServer::get_language_count() == 0) {
		EditorNode::get_singleton()->show_warning(TTR("Cannot attach a script: there are no languages registered.\nThis is probably because this editor was built with all language modules disabled."));
		return;
	}

	if (!profile_allow_script_editing) {
		return;
	}

	const List<Node *> selection = editor_selection->get_top_selected_node_list();
	if (selection.is_empty()) {
		return;
	}

	Node *selected = scene_tree->get_selected();
	if (!selected) {
		selected = selection.front()->get();
	}

	Ref<Script> existing = selected->get_script();

	String path = selected->get_scene_file_path();
	if (path.is_empty()) {
		String root_path = editor_data->get_edited_scene_root()->get_scene_file_path();
		if (root_path.is_empty()) {
			path = String("res://").path_join(selected->get_name());
		} else {
			path = root_path.get_base_dir().path_join(selected->get_name());
		}
	}

	String inherits = selected->get_class();

	if (p_extend && existing.is_valid() && !existing->is_built_in()) {
		ScriptLanguage *language = existing->get_language();
		String name = language->get_global_class_name(existing->get_path());
		if (!name.is_empty() && EDITOR_GET("docks/scene_tree/derive_script_globals_by_name").operator bool()) {
			inherits = name;
		} else if (language->can_inherit_from_file()) {
			inherits = "\"" + existing->get_path() + "\"";
		}
	} else if (p_extend) {
		return;
	}

	script_create_dialog->connect("script_created", callable_mp(this, &SceneTreeDock::_script_created));
	script_create_dialog->connect(SceneStringName(confirmed), callable_mp(this, &SceneTreeDock::_script_creation_closed));
	script_create_dialog->connect("canceled", callable_mp(this, &SceneTreeDock::_script_creation_closed));
	script_create_dialog->set_inheritance_base_type("Node");
	script_create_dialog->config(inherits, path);
	script_create_dialog->popup_centered();
}

void SceneTreeDock::open_script_dialog(Node *p_for_node, bool p_extend) {
	scene_tree->set_selected(p_for_node, false);

	if (p_extend) {
		_tool_selected(TOOL_EXTEND_SCRIPT);
	} else {
		_tool_selected(TOOL_ATTACH_SCRIPT);
	}
}

void SceneTreeDock::attach_shader_to_selected(int p_preferred_mode) {
	if (selected_shader_material.is_null()) {
		return;
	}

	String path = selected_shader_material->get_path();
	if (path.get_base_dir().is_empty()) {
		String root_path;
		if (editor_data->get_edited_scene_root()) {
			root_path = editor_data->get_edited_scene_root()->get_scene_file_path();
		}
		String shader_name;
		if (selected_shader_material->get_name().is_empty()) {
			shader_name = root_path.get_file();
		} else {
			shader_name = selected_shader_material->get_name();
		}
		if (shader_name.is_empty()) {
			shader_name = "new_shader";
		}
		if (root_path.is_empty()) {
			path = String("res://").path_join(shader_name);
		} else {
			path = root_path.get_base_dir().path_join(shader_name);
		}
	}

	shader_create_dialog->connect("shader_created", callable_mp(this, &SceneTreeDock::_shader_created));
	shader_create_dialog->connect(SceneStringName(confirmed), callable_mp(this, &SceneTreeDock::_shader_creation_closed));
	shader_create_dialog->connect("canceled", callable_mp(this, &SceneTreeDock::_shader_creation_closed));
	shader_create_dialog->config(path, true, true, "", p_preferred_mode);
	shader_create_dialog->popup_centered();
}

void SceneTreeDock::open_shader_dialog(const Ref<ShaderMaterial> &p_for_material, int p_preferred_mode) {
	selected_shader_material = p_for_material;
	attach_shader_to_selected(p_preferred_mode);
}

List<Node *> SceneTreeDock::paste_nodes(bool p_paste_as_sibling) {
	List<Node *> pasted_nodes;

	if (node_clipboard.is_empty()) {
		return pasted_nodes;
	}

	bool has_cycle = false;
	if (edited_scene && !edited_scene->get_scene_file_path().is_empty()) {
		for (Node *E : node_clipboard) {
			if (edited_scene->get_scene_file_path() == E->get_scene_file_path()) {
				has_cycle = true;
				break;
			}
		}
	}

	if (has_cycle) {
		current_option = -1;
		accept->set_text(TTR("Can't paste root node into the same scene."));
		accept->popup_centered();
		return pasted_nodes;
	}

	Node *paste_parent = edited_scene;
	Node *paste_sibling = nullptr;

	const List<Node *> selection = editor_selection->get_top_selected_node_list();
	if (selection.size() > 0) {
		paste_parent = selection.back()->get();
	}

	if (p_paste_as_sibling) {
		if (paste_parent == edited_scene) {
			return pasted_nodes; // Don't paste as sibling of scene root.
		}

		paste_sibling = paste_parent;
		paste_parent = paste_parent->get_parent();
	}

	Node *owner = nullptr;
	if (paste_parent) {
		owner = paste_parent->get_owner();
	}
	if (!owner) {
		owner = paste_parent;
	}

	EditorUndoRedoManager *ur = EditorUndoRedoManager::get_singleton();
	if (paste_parent) {
		ur->create_action(vformat(p_paste_as_sibling ? TTR("Paste Node(s) as Sibling of %s") : TTR("Paste Node(s) as Child of %s"), paste_sibling ? paste_sibling->get_name() : paste_parent->get_name()), UndoRedo::MERGE_DISABLE, edited_scene);
	} else {
		ur->create_action(TTR("Paste Node(s) as Root"), UndoRedo::MERGE_DISABLE, edited_scene);
	}
	ur->add_do_method(editor_selection, "clear");

	String target_scene;
	if (edited_scene) {
		target_scene = edited_scene->get_scene_file_path();
	}
	HashMap<Node *, HashMap<Ref<Resource>, Ref<Resource>>> &resources_local_to_scenes = clipboard_resource_remap[target_scene]; // Record the mappings in the sub-scene.
	if (target_scene != clipboard_source_scene) {
		if (!resources_local_to_scenes.has(nullptr)) {
			HashMap<Ref<Resource>, Ref<Resource>> remap;
			for (Node *E : node_clipboard) {
				_create_remap_for_node(E, remap);
			}
			resources_local_to_scenes[nullptr] = remap;
		}
	}

	for (Node *node : node_clipboard) {
		HashMap<const Node *, Node *> duplimap;

		Node *dup = node->duplicate_from_editor(duplimap, edited_scene, resources_local_to_scenes);
		ERR_CONTINUE(!dup);

		pasted_nodes.push_back(dup);

		if (!paste_parent) {
			paste_parent = dup;
			owner = dup;
			dup->set_scene_file_path(String()); // Make sure the scene path is empty, to avoid accidental references.
			ur->add_do_method(EditorNode::get_singleton(), "set_edited_scene", dup);
		} else {
			ur->add_do_method(paste_parent, "add_child", dup, true);
			if (paste_sibling) {
				ur->add_do_method(paste_parent, "move_child", dup, paste_sibling->get_index() + 1);
			}
		}

		for (KeyValue<const Node *, Node *> &E2 : duplimap) {
			Node *d = E2.value;
			// When copying, all nodes that should have an owner assigned here were given nullptr as an owner
			// and added to the node_clipboard_edited_scene_owned list.
			if (d != dup && E2.key->get_owner() == nullptr) {
				if (node_clipboard_edited_scene_owned.has(const_cast<Node *>(E2.key))) {
					ur->add_do_method(d, "set_owner", owner);
				}
			}
		}

		if (dup != owner) {
			ur->add_do_method(dup, "set_owner", edited_scene);
		}
		ur->add_do_method(editor_selection, "add_node", dup);

		if (dup == paste_parent) {
			ur->add_undo_method(EditorNode::get_singleton(), "set_edited_scene", (Object *)nullptr);
		} else {
			ur->add_undo_method(paste_parent, "remove_child", dup);
		}
		ur->add_do_reference(dup);

		if (node_clipboard.size() == 1) {
			ur->add_do_method(EditorNode::get_singleton(), "push_item", dup);
		}
	}

	ur->commit_action();

	for (KeyValue<Node *, HashMap<Ref<Resource>, Ref<Resource>>> &KV : resources_local_to_scenes) {
		for (KeyValue<Ref<Resource>, Ref<Resource>> &R : KV.value) {
			if (R.value->is_local_to_scene()) {
				R.value->setup_local_to_scene();
			}
		}
	}

	return pasted_nodes;
}

void SceneTreeDock::paste_node_as_replacement() {
	List<Node *> selection = editor_selection->get_top_selected_node_list();
	Node *clipboard_node = node_clipboard.front()->get();

	EditorUndoRedoManager *ur = EditorUndoRedoManager::get_singleton();
	ur->create_action(TTR("Paste Node(s) as Replacement"), UndoRedo::MERGE_DISABLE, edited_scene);

	for (Node *selected : selection) {
		HashMap<const Node *, Node *> duplimap;
		Node *new_node = clipboard_node->duplicate_from_editor(duplimap);
		if (!new_node) {
			continue;
		}
		ur->add_do_reference(new_node);
		ur->add_undo_reference(selected);

		String old_scene_file_path = selected->get_scene_file_path();
		String new_scene_file_path = clipboard_node->get_scene_file_path();

		bool old_is_scene = !old_scene_file_path.is_empty();
		bool new_is_scene = !new_scene_file_path.is_empty();

		LocalVector<Node *> old_children;
		Dictionary owners_map;

		int child_count = selected->get_child_count();
		for (int i = 0; i < child_count; i++) {
			Node *child = selected->get_child(0);
			_make_owners_map(child, owners_map);
			old_children.push_back(child);

			ur->add_do_method(selected, "remove_child", child);
			selected->remove_child(child);
		}

		const bool is_missing_node_selected = Object::cast_to<MissingNode>(selected) != nullptr;
		const CanvasItem *selected_canvas_item = Object::cast_to<CanvasItem>(selected);
		const Node3D *selected_node_3d = Object::cast_to<Node3D>(selected);
		Transform2D selected_transform_2d;
		Transform3D selected_transform_3d;
		if (selected_canvas_item) {
			selected_transform_2d = selected_canvas_item->get_transform();
		} else if (selected_node_3d) {
			selected_transform_3d = selected_node_3d->get_transform();
		}

		if (selected_canvas_item) {
			Node2D *new_node_2d = Object::cast_to<Node2D>(new_node);
			Control *new_control = Object::cast_to<Control>(new_node);
			if (new_node_2d) {
				new_node_2d->set_transform(selected_transform_2d);
			} else if (new_control) {
				new_control->set_position(selected_transform_2d.get_origin());
				new_control->set_rotation(selected_transform_2d.get_rotation());
				new_control->set_scale(selected_transform_2d.get_scale());
			}
		} else if (selected_node_3d) {
			Node3D *new_node_3d = Object::cast_to<Node3D>(new_node);
			if (new_node_3d) {
				new_node_3d->set_transform(selected_transform_3d);
			}
		}

		for (Node *child : new_node->iterate_children()) {
			ur->add_do_reference(child);
			ur->add_do_method(new_node, "add_child", child);
			ur->add_undo_method(new_node, "remove_child", child);
		}

		// Note that due to the new node possibly having child nodes, it's not possible to unify the operations to use only do methods.
		_replace_node(selected, new_node, is_missing_node_selected);
		ur->add_do_method(this, "replace_node", selected, new_node, false);
		if (old_is_scene || new_is_scene) {
			new_node->set_scene_file_path(new_scene_file_path);
			ur->add_do_method(new_node, "set_scene_file_path", new_scene_file_path);
		}

		for (KeyValue<const Node *, Node *> &E2 : duplimap) {
			Node *d = E2.value;
			// When copying, all nodes that should have an owner assigned here were given nullptr as an owner
			// and added to the node_clipboard_edited_scene_owned list.
			if (d != new_node && E2.key->get_owner() == nullptr) {
				if (node_clipboard_edited_scene_owned.has(const_cast<Node *>(E2.key))) {
					d->set_owner(edited_scene);
					ur->add_do_method(d, "set_owner", edited_scene);
				}
			}
		}

		ur->add_undo_method(this, "replace_node", new_node, selected, false);
		if (old_is_scene || new_is_scene) {
			ur->add_undo_method(selected, "set_scene_file_path", old_scene_file_path);
		}

		for (Node *child : old_children) {
			ur->add_undo_method(selected, "add_child", child);
			ur->add_undo_method(this, "_apply_owners_map", child, owners_map);
			ur->add_undo_reference(child);
		}
	}
	ur->commit_action(false);
	// FIXME: This shouldn't be needed, but children of the pasted node do not appear immediately for some reason.
	scene_tree->clear_cache();
	scene_tree->update_tree();
}

List<Node *> SceneTreeDock::get_node_clipboard() const {
	return List<Node *>(node_clipboard);
}

void SceneTreeDock::add_remote_tree_editor(Tree *p_remote) {
	ERR_FAIL_COND(remote_tree != nullptr);
	main_mc->add_child(p_remote);
	remote_tree = p_remote;
	remote_tree->set_scroll_hint_mode(Tree::SCROLL_HINT_MODE_TOP);
	remote_tree->hide();
	remote_tree->connect("open", callable_mp(this, &SceneTreeDock::_load_request));
}

void SceneTreeDock::show_remote_tree() {
	_remote_tree_selected();
}

void SceneTreeDock::hide_remote_tree() {
	_local_tree_selected();
}

void SceneTreeDock::show_tab_buttons() {
	button_panel->show();
}

void SceneTreeDock::hide_tab_buttons() {
	button_panel->hide();
}

void SceneTreeDock::_remote_tree_selected() {
	main_mc->set_theme_type_variation("NoBorderHorizontalBottom");
	scene_tree->hide();
	create_root_dialog->hide();
	if (remote_tree) {
		remote_tree->show();
	}
	edit_remote->set_pressed(true);
	edit_local->set_pressed(false);

	emit_signal(SNAME("remote_tree_selected"));
}

void SceneTreeDock::_local_tree_selected() {
	if (remote_tree) {
		remote_tree->hide();
	}
	_update_create_root_dialog_visibility();
	edit_remote->set_pressed(false);
	edit_local->set_pressed(true);
}

void SceneTreeDock::_update_create_root_dialog_visibility() {
	if (remote_tree && remote_tree->is_visible()) {
		return;
	}
	if (edited_scene == nullptr) {
		main_mc->set_theme_type_variation("");
		create_root_dialog->show();
		scene_tree->hide();
	} else {
		main_mc->set_theme_type_variation("NoBorderBottomPanel");
		create_root_dialog->hide();
		scene_tree->show();
	}
}

void SceneTreeDock::_update_create_root_dialog(bool p_initializing) {
	for (int i = 0; i < favorite_node_shortcuts->get_child_count(); i++) {
		favorite_node_shortcuts->get_child(i)->queue_free();
	}

	bool favorite_node_shortcuts_empty = true;

	Ref<FileAccess> f = FileAccess::open(EditorPaths::get_singleton()->get_project_settings_dir().path_join("favorites.Node"), FileAccess::READ);
	if (f.is_valid()) {
		while (!f->eof_reached()) {
			String l = f->get_line().strip_edges();

			if (!l.is_empty()) {
				favorite_node_shortcuts_empty = false;

				Button *button = memnew(Button);
				button->set_text(l);
				button->set_clip_text(true);
				String name = l.get_slicec(' ', 0);
				if (ScriptServer::is_global_class(name)) {
					name = ScriptServer::get_global_class_native_base(name);
				}
				button->set_button_icon(EditorNode::get_singleton()->get_class_icon(name));
				favorite_node_shortcuts->add_child(button);
				button->connect(SceneStringName(pressed), callable_mp(this, &SceneTreeDock::_favorite_root_selected).bind(l));
				button->connect(SceneStringName(draw), callable_mp(this, &SceneTreeDock::_draw_favorite_decoration).bind(button));
			}
		}
	}
	favorite_node_shortcuts->set_visible(!favorite_node_shortcuts_empty);
}

void SceneTreeDock::_favorite_root_selected(const String &p_class) {
	selected_favorite_root = p_class;
	_tool_selected(TOOL_CREATE_FAVORITE);
}

void SceneTreeDock::_draw_favorite_decoration(Button *p_button) {
	const Ref<Texture2D> &fav_icon = theme_cache.favorite_icon;
	real_t pos_x = p_button->is_layout_rtl() ? 8 * EDSCALE : p_button->get_size().x - fav_icon->get_width() - 8 * EDSCALE;
	p_button->draw_texture(fav_icon, Vector2(pos_x, p_button->get_size().y * 0.5 - fav_icon->get_height() * 0.5), Color(1, 1, 1, 0.2));
}

void SceneTreeDock::_feature_profile_changed() {
	Ref<EditorFeatureProfile> profile = EditorFeatureProfileManager::get_singleton()->get_current_profile();

	if (profile.is_valid()) {
		profile_allow_editing = !profile->is_feature_disabled(EditorFeatureProfile::FEATURE_SCENE_TREE);
		profile_allow_script_editing = !profile->is_feature_disabled(EditorFeatureProfile::FEATURE_SCRIPT);
		bool profile_allow_3d = !profile->is_feature_disabled(EditorFeatureProfile::FEATURE_3D);

		button_3d->set_visible(profile_allow_3d);
		button_add->set_visible(profile_allow_editing);
		button_instance->set_visible(profile_allow_editing);
		scene_tree->set_can_rename(profile_allow_editing);

	} else {
		button_3d->set_visible(true);
		button_add->set_visible(true);
		button_instance->set_visible(true);
		scene_tree->set_can_rename(true);
		profile_allow_editing = true;
		profile_allow_script_editing = true;
	}

	_queue_update_script_button();
}

void SceneTreeDock::_clear_clipboard() {
	for (Node *E : node_clipboard) {
		memdelete(E);
	}
	node_clipboard.clear();
	node_clipboard_edited_scene_owned.clear();
	clipboard_resource_remap.clear();
}

void SceneTreeDock::_create_remap_for_node(Node *p_node, HashMap<Ref<Resource>, Ref<Resource>> &r_remap) {
	List<PropertyInfo> props;
	p_node->get_property_list(&props);

	Vector<SceneState::PackState> states_stack;
	bool states_stack_ready = false;

	for (const PropertyInfo &E : props) {
		if (!(E.usage & PROPERTY_USAGE_STORAGE)) {
			continue;
		}

		Variant v = p_node->get(E.name);
		if (v.is_ref_counted()) {
			Ref<Resource> res = v;
			if (res.is_valid()) {
				if (!states_stack_ready) {
					states_stack = PropertyUtils::get_node_states_stack(p_node);
					states_stack_ready = true;
				}

				bool is_valid_default = false;
				Variant orig = PropertyUtils::get_property_default_value(p_node, E.name, &is_valid_default, &states_stack);
				if (is_valid_default && !PropertyUtils::is_property_value_different(p_node, v, orig)) {
					continue;
				}

				if (res->is_built_in() && !r_remap.has(res)) {
					_create_remap_for_resource(res, r_remap);
				}
			}
		}
	}

	for (int i = 0; i < p_node->get_child_count(); i++) {
		_create_remap_for_node(p_node->get_child(i), r_remap);
	}
}

void SceneTreeDock::_create_remap_for_resource(Ref<Resource> p_resource, HashMap<Ref<Resource>, Ref<Resource>> &r_remap) {
	r_remap[p_resource] = p_resource->duplicate();

	List<PropertyInfo> props;
	p_resource->get_property_list(&props);

	for (const PropertyInfo &E : props) {
		if (!(E.usage & PROPERTY_USAGE_STORAGE)) {
			continue;
		}

		Variant v = p_resource->get(E.name);
		if (v.is_ref_counted()) {
			Ref<Resource> res = v;
			if (res.is_valid()) {
				if (res->is_built_in() && !r_remap.has(res)) {
					_create_remap_for_resource(res, r_remap);
				}
			}
		}
	}
}

void SceneTreeDock::_list_all_subresources(PopupMenu *p_menu) {
	p_menu->clear();

	List<Pair<Ref<Resource>, Node *>> all_resources;
	if (edited_scene) {
		_gather_resources(edited_scene, all_resources);
	}

	HashMap<String, List<Pair<Ref<Resource>, Node *>>> resources_by_type;
	HashMap<Ref<Resource>, int> unique_resources;

	for (const Pair<Ref<Resource>, Node *> &pair : all_resources) {
		if (!unique_resources.has(pair.first)) {
			resources_by_type[pair.first->get_class()].push_back(pair);
		}
		unique_resources[pair.first]++;
	}

	for (KeyValue<String, List<Pair<Ref<Resource>, Node *>>> kv : resources_by_type) {
		p_menu->add_icon_item(EditorNode::get_singleton()->get_class_icon(kv.key), kv.key);
		p_menu->set_item_as_separator(-1, true);

		for (const Pair<Ref<Resource>, Node *> &pair : kv.value) {
			String display_text;
			if (pair.first->get_name().is_empty()) {
				display_text = vformat(TTR("<Unnamed> at %s"), pair.second->get_name());
			} else {
				display_text = pair.first->get_name();
			}

			if (unique_resources[pair.first] > 1) {
				display_text += " " + vformat(TTR("(used %d times)"), unique_resources[pair.first]);
			}

			p_menu->add_item(display_text);
			p_menu->set_item_tooltip(-1, pair.first->get_path());
			p_menu->set_item_metadata(-1, pair.first->get_instance_id());
		}
	}

	if (resources_by_type.is_empty()) {
		p_menu->add_item(TTR("None"));
		p_menu->set_item_disabled(-1, true);
	}

	p_menu->reset_size();
}

void SceneTreeDock::_gather_resources(Node *p_node, List<Pair<Ref<Resource>, Node *>> &r_resources) {
	if (p_node != edited_scene && p_node->get_owner() != edited_scene) {
		return;
	}

	List<PropertyInfo> pinfo;
	p_node->get_property_list(&pinfo);
	for (const PropertyInfo &E : pinfo) {
		if (!(E.usage & PROPERTY_USAGE_EDITOR)) {
			continue;
		}
		if (E.hint != PROPERTY_HINT_RESOURCE_TYPE) {
			continue;
		}

		Variant value = p_node->get(E.name);
		if (value.get_type() != Variant::OBJECT) {
			continue;
		}
		Ref<Resource> res = value;
		if (res.is_null()) {
			continue;
		}

		if (!res->is_built_in() || res->get_path().get_slice("::", 0) != edited_scene->get_scene_file_path()) {
			// Ignore external and foreign resources.
			continue;
		}

		const Pair<Ref<Resource>, Node *> pair(res, p_node);
		r_resources.push_back(pair);
	}

	for (int i = 0; i < p_node->get_child_count(); i++) {
		_gather_resources(p_node->get_child(i), r_resources);
	}
}

void SceneTreeDock::_edit_subresource(int p_idx, const PopupMenu *p_from_menu) {
	const ObjectID &id = p_from_menu->get_item_metadata(p_idx);

	Object *obj = ObjectDB::get_instance(id);
	ERR_FAIL_NULL(obj);

	_push_item(obj);
}

void SceneTreeDock::_bind_methods() {
	ClassDB::bind_method(D_METHOD("_post_do_create"), &SceneTreeDock::_post_do_create);
	ClassDB::bind_method(D_METHOD("_post_do_create_multi"), &SceneTreeDock::_post_do_create_multi);
	ClassDB::bind_method(D_METHOD("_apply_owners_map"), &SceneTreeDock::_apply_owners_map);
	ClassDB::bind_method(D_METHOD("_set_owners"), &SceneTreeDock::_set_owners);
	ClassDB::bind_method(D_METHOD("_reparent_nodes_to_root"), &SceneTreeDock::_reparent_nodes_to_root);
	ClassDB::bind_method(D_METHOD("_reparent_nodes_to_paths_with_name"), &SceneTreeDock::_reparent_nodes_to_paths_with_name);

	ClassDB::bind_method(D_METHOD("_queue_update_script_button"), &SceneTreeDock::_queue_update_script_button);

	ClassDB::bind_method(D_METHOD("instantiate"), &SceneTreeDock::instantiate);
	ClassDB::bind_method(D_METHOD("get_tree_editor"), &SceneTreeDock::get_tree_editor);
	ClassDB::bind_method(D_METHOD("replace_node"), &SceneTreeDock::_replace_node);

	ADD_SIGNAL(MethodInfo("remote_tree_selected"));
}

SceneTreeDock *SceneTreeDock::singleton = nullptr;

void SceneTreeDock::_update_configuration_warning() {
	if (singleton) {
		callable_mp(singleton->scene_tree, &SceneTreeEditor::update_warning).call_deferred();
	}
}

Dictionary SceneTreeDock::_get_context_data(const List<Node *> &p_selected_nodes) {
	TypedArray<Node> selected_nodes;
	selected_nodes.reserve(p_selected_nodes.size());
	for (const Node *node : p_selected_nodes) {
		selected_nodes.append(node);
	}
	EditorContextMenuPlugin::OptionsData context_data;
	context_data["selected_nodes"] = selected_nodes;
	return context_data;
}

SceneTreeDock::SceneTreeDock(Node *p_scene_root, EditorSelection *p_editor_selection, EditorData &p_editor_data) {
	set_name(TTRC("Scene"));
	set_icon_name("PackedScene");
	set_dock_shortcut(ED_SHORTCUT_AND_COMMAND("docks/open_scene", TTRC("Open Scene Dock")));
	set_default_slot(EditorDock::DOCK_SLOT_LEFT_UR);

	singleton = this;
	editor_data = &p_editor_data;
	editor_selection = p_editor_selection;
	scene_root = p_scene_root;

	VBoxContainer *main_vbox = memnew(VBoxContainer);
	add_child(main_vbox);

	HBoxContainer *filter_hbc = memnew(HBoxContainer);
	filter_hbc->add_theme_constant_override("separate", 0);

	ED_SHORTCUT("scene_tree/rename", TTRC("Rename"), Key::F2);
	ED_SHORTCUT_OVERRIDE("scene_tree/rename", "macos", Key::ENTER);

	ED_SHORTCUT("scene_tree/batch_rename", TTRC("Batch Rename..."), KeyModifierMask::SHIFT | Key::F2);
	ED_SHORTCUT_OVERRIDE("scene_tree/batch_rename", "macos", KeyModifierMask::SHIFT | Key::ENTER);

	ED_SHORTCUT("scene_tree/add_child_node", TTRC("Add Child Node..."), KeyModifierMask::CMD_OR_CTRL | Key::A);
	ED_SHORTCUT("scene_tree/instantiate_scene", TTRC("Instantiate Child Scene..."), KeyModifierMask::CMD_OR_CTRL | KeyModifierMask::SHIFT | Key::A);
	ED_SHORTCUT("scene_tree/expand_collapse_all", TTRC("Expand/Collapse Branch"));
	ED_SHORTCUT("scene_tree/cut_node", TTRC("Cut"), KeyModifierMask::CMD_OR_CTRL | Key::X);
	ED_SHORTCUT("scene_tree/copy_node", TTRC("Copy"), KeyModifierMask::CMD_OR_CTRL | Key::C);
	ED_SHORTCUT("scene_tree/paste_node", TTRC("Paste (as Child)"), KeyModifierMask::CMD_OR_CTRL | Key::V);
	ED_SHORTCUT("scene_tree/paste_node_as_sibling", TTRC("Paste as Sibling"), KeyModifierMask::CMD_OR_CTRL | KeyModifierMask::SHIFT | Key::V);
	ED_SHORTCUT("scene_tree/paste_node_as_replacement", TTRC("Paste as Replacement"), KeyModifierMask::ALT | Key::V);
	ED_SHORTCUT("scene_tree/change_node_type", TTRC("Change Type..."));
	ED_SHORTCUT("scene_tree/attach_script", TTRC("Attach Script..."));
	ED_SHORTCUT("scene_tree/extend_script", TTRC("Extend Script..."));
	ED_SHORTCUT("scene_tree/detach_script", TTRC("Detach Script"));
	ED_SHORTCUT("scene_tree/move_left", TTRC("Move Left"), KeyModifierMask::CMD_OR_CTRL | Key::J);
	ED_SHORTCUT("scene_tree/move_right", TTRC("Move Right"), KeyModifierMask::CMD_OR_CTRL | Key::K);
	ED_SHORTCUT("scene_tree/move_up", TTRC("Move Up"), KeyModifierMask::CMD_OR_CTRL | Key::UP);
	ED_SHORTCUT("scene_tree/move_down", TTRC("Move Down"), KeyModifierMask::CMD_OR_CTRL | Key::DOWN);
	ED_SHORTCUT("scene_tree/duplicate", TTRC("Duplicate"), KeyModifierMask::CMD_OR_CTRL | Key::D);
	ED_SHORTCUT("scene_tree/reparent", TTRC("Reparent..."));
	ED_SHORTCUT("scene_tree/reparent_to_new_node", TTRC("Reparent to New Node..."));
	ED_SHORTCUT("scene_tree/make_root", TTRC("Make Scene Root"));
	ED_SHORTCUT("scene_tree/save_branch_as_scene", TTRC("Save Branch as Scene..."));
	ED_SHORTCUT("scene_tree/copy_node_path", TTRC("Copy Node Path"), KeyModifierMask::CMD_OR_CTRL | KeyModifierMask::SHIFT | Key::C);
	ED_SHORTCUT("scene_tree/show_in_file_system", TTRC("Show in FileSystem"));
	ED_SHORTCUT("scene_tree/show_in_file_system_inherited", TTRC("Show Base Scene in FileSystem"));
	ED_SHORTCUT("scene_tree/toggle_unique_name", TTRC("Toggle Access as Unique Name"));
	ED_SHORTCUT("scene_tree/toggle_editable_children", TTRC("Toggle Editable Children"));
	ED_SHORTCUT_ARRAY("scene_tree/open_scene_in_editor", TTRC("Open Scene in Editor"), { int32_t(Key::SLASH), int32_t(KeyModifierMask::SHIFT | Key::COLON) });
	ED_SHORTCUT("scene_tree/delete_no_confirm", TTRC("Delete (No Confirm)"), KeyModifierMask::SHIFT | Key::KEY_DELETE);
	ED_SHORTCUT("scene_tree/delete", TTRC("Delete"), Key::KEY_DELETE);

	button_add = memnew(Button);
	button_add->set_theme_type_variation("FlatMenuButton");
	button_add->connect(SceneStringName(pressed), callable_mp(this, &SceneTreeDock::_tool_selected).bind(TOOL_NEW, false));
	button_add->set_tooltip_text(TTRC("Add/Create a New Node."));
	button_add->set_shortcut(ED_GET_SHORTCUT("scene_tree/add_child_node"));
	filter_hbc->add_child(button_add);

	button_instance = memnew(Button);
	button_instance->set_theme_type_variation("FlatMenuButton");
	button_instance->connect(SceneStringName(pressed), callable_mp(this, &SceneTreeDock::_tool_selected).bind(TOOL_INSTANTIATE, false));
	button_instance->set_tooltip_text(TTRC("Instantiate a scene file as a Node. Creates an inherited scene if no root node exists."));
	button_instance->set_shortcut(ED_GET_SHORTCUT("scene_tree/instantiate_scene"));
	filter_hbc->add_child(button_instance);
	main_vbox->add_child(filter_hbc);

	// The "Filter Nodes" text input above the Scene Tree Editor.
	filter = memnew(LineEdit);
	filter->set_h_size_flags(SIZE_EXPAND_FILL);
	filter->set_placeholder(TTRC("Filter Nodes"));
	filter->set_accessibility_name(TTRC("Filter Nodes"));
	filter->set_tooltip_text(TTRC("Filter nodes by entering a part of their name, type (if prefixed with \"type:\" or \"t:\")\nor group (if prefixed with \"group:\" or \"g:\"). Filtering is case-insensitive."));
	filter_hbc->add_child(filter);
	filter->add_theme_constant_override("minimum_character_width", 0);
	filter->connect(SceneStringName(text_changed), callable_mp(this, &SceneTreeDock::_filter_changed));
	filter->connect(SceneStringName(gui_input), callable_mp(this, &SceneTreeDock::_filter_gui_input));
	filter->get_menu()->connect(SceneStringName(id_pressed), callable_mp(this, &SceneTreeDock::_filter_option_selected));
	_append_filter_options_to(filter->get_menu());

	button_create_script = memnew(Button);
	button_create_script->set_theme_type_variation("FlatMenuButton");
	button_create_script->connect(SceneStringName(pressed), callable_mp(this, &SceneTreeDock::_tool_selected).bind(TOOL_ATTACH_SCRIPT, false));
	button_create_script->set_tooltip_text(TTRC("Attach a new or existing script to the selected node."));
	button_create_script->set_shortcut(ED_GET_SHORTCUT("scene_tree/attach_script"));
	filter_hbc->add_child(button_create_script);
	button_create_script->hide();

	button_detach_script = memnew(Button);
	button_detach_script->set_theme_type_variation("FlatMenuButton");
	button_detach_script->connect(SceneStringName(pressed), callable_mp(this, &SceneTreeDock::_tool_selected).bind(TOOL_DETACH_SCRIPT, false));
	button_detach_script->set_tooltip_text(TTRC("Detach the script from the selected node."));
	button_detach_script->set_shortcut(ED_GET_SHORTCUT("scene_tree/detach_script"));
	filter_hbc->add_child(button_detach_script);
	button_detach_script->hide();

	button_extend_script = memnew(Button);
	button_extend_script->set_theme_type_variation("FlatMenuButton");
	button_extend_script->connect(SceneStringName(pressed), callable_mp(this, &SceneTreeDock::_tool_selected).bind(TOOL_EXTEND_SCRIPT, false));
	button_extend_script->set_tooltip_text(TTRC("Extend the script of the selected node."));
	button_extend_script->set_shortcut(ED_GET_SHORTCUT("scene_tree/extend_script"));
	filter_hbc->add_child(button_extend_script);
	button_extend_script->hide();

	button_tree_menu = memnew(MenuButton);
	button_tree_menu->set_flat(false);
	button_tree_menu->set_theme_type_variation("FlatMenuButton");
	button_tree_menu->set_tooltip_text(TTRC("Extra scene options."));
	_setup_tree_menu();
	button_tree_menu->connect("about_to_popup", callable_mp(this, &SceneTreeDock::_update_tree_menu));
	filter_hbc->add_child(button_tree_menu);

	PopupMenu *tree_menu = button_tree_menu->get_popup();
	tree_menu->connect(SceneStringName(id_pressed), callable_mp(this, &SceneTreeDock::_tool_selected).bind(false));

	button_panel = memnew(PanelContainer);
	button_panel->set_theme_type_variation("PanelContainerButtonGroup");
	main_vbox->add_child(button_panel);

	HBoxContainer *button_hb = memnew(HBoxContainer);
	button_panel->add_child(button_hb);

	edit_remote = memnew(Button);
	edit_remote->set_theme_type_variation(SceneStringName(FlatButton));
	edit_remote->set_h_size_flags(SIZE_EXPAND_FILL);
	edit_remote->set_text(TTRC("Remote"));
	edit_remote->set_toggle_mode(true);
	edit_remote->set_tooltip_text(TTRC("If selected, the Remote scene tree dock will cause the project to stutter every time it updates.\nSwitch back to the Local scene tree dock to improve performance."));
	button_hb->add_child(edit_remote);
	edit_remote->connect(SceneStringName(pressed), callable_mp(this, &SceneTreeDock::_remote_tree_selected));

	edit_local = memnew(Button);
	edit_local->set_theme_type_variation(SceneStringName(FlatButton));
	edit_local->set_h_size_flags(SIZE_EXPAND_FILL);
	edit_local->set_text(TTRC("Local"));
	edit_local->set_toggle_mode(true);
	edit_local->set_pressed(true);
	button_hb->add_child(edit_local);
	edit_local->connect(SceneStringName(pressed), callable_mp(this, &SceneTreeDock::_local_tree_selected));

	remote_tree = nullptr;
	button_panel->hide();

	main_mc = memnew(MarginContainer);
	main_vbox->add_child(main_mc);
	main_mc->set_theme_type_variation("NoBorderHorizontalBottom");
	main_mc->set_v_size_flags(Control::SIZE_EXPAND_FILL);

	create_root_dialog = memnew(VBoxContainer);
	main_mc->add_child(create_root_dialog);
	create_root_dialog->set_v_size_flags(SIZE_EXPAND_FILL);
	create_root_dialog->hide();

	scene_tree = memnew(SceneTreeEditor(false, true, true));
	main_mc->add_child(scene_tree);
	scene_tree->get_scene_tree()->set_scroll_hint_mode(Tree::SCROLL_HINT_MODE_TOP);
	scene_tree->connect("rmb_pressed", callable_mp(this, &SceneTreeDock::_tree_rmb));

	scene_tree->connect("node_selected", callable_mp(this, &SceneTreeDock::_node_selected), CONNECT_DEFERRED);
	scene_tree->connect("node_renamed", callable_mp(this, &SceneTreeDock::_node_renamed), CONNECT_DEFERRED);
	scene_tree->connect("node_prerename", callable_mp(this, &SceneTreeDock::_node_prerenamed));
	scene_tree->connect("open", callable_mp(this, &SceneTreeDock::_load_request));
	scene_tree->connect("open_script", callable_mp(this, &SceneTreeDock::_script_open_request));
	scene_tree->connect("nodes_rearranged", callable_mp(this, &SceneTreeDock::_nodes_dragged));
	scene_tree->connect("files_dropped", callable_mp(this, &SceneTreeDock::_files_dropped));
	scene_tree->connect("script_dropped", callable_mp(this, &SceneTreeDock::_script_dropped));
	scene_tree->connect("nodes_dragged", callable_mp(this, &SceneTreeDock::_nodes_drag_begin));
	scene_tree->get_scene_tree()->get_vscroll_bar()->connect(SceneStringName(value_changed), callable_mp(this, &SceneTreeDock::_reset_hovering_timer).unbind(1));
	scene_tree->get_scene_tree()->get_vscroll_bar()->connect(SceneStringName(value_changed), callable_mp(this, &SceneTreeDock::_cancel_highlight).unbind(1));

	scene_tree->get_scene_tree()->connect(SceneStringName(gui_input), callable_mp(this, &SceneTreeDock::_scene_tree_gui_input));
	scene_tree->get_scene_tree()->connect(SceneStringName(draw), callable_mp(this, &SceneTreeDock::_scene_tree_draw));
	scene_tree->get_scene_tree()->connect("cell_selected", callable_mp(this, &SceneTreeDock::_scene_tree_item_selected));
	scene_tree->get_scene_tree()->connect("item_icon_double_clicked", callable_mp(this, &SceneTreeDock::_focus_node));

	editor_selection->connect("selection_changed", callable_mp(this, &SceneTreeDock::_selection_changed));

	scene_tree->set_as_scene_tree_dock();
	scene_tree->set_editor_selection(editor_selection);

	inspect_hovered_node_delay = memnew(Timer);
	inspect_hovered_node_delay->connect("timeout", callable_mp(this, &SceneTreeDock::_inspect_hovered_node));
	inspect_hovered_node_delay->set_one_shot(true);
	add_child(inspect_hovered_node_delay);

	create_dialog = memnew(CreateDialog);
	create_dialog->set_base_type("Node");
	add_child(create_dialog);
	create_dialog->connect("create", callable_mp(this, &SceneTreeDock::_create));
	create_dialog->connect("favorites_updated", callable_mp(this, &SceneTreeDock::_update_create_root_dialog).bind(false));

	rename_dialog = memnew(RenameDialog(scene_tree));
	add_child(rename_dialog);

	script_create_dialog = memnew(ScriptCreateDialog);
	script_create_dialog->set_inheritance_base_type("Node");
	add_child(script_create_dialog);

	shader_create_dialog = memnew(ShaderCreateDialog);
	add_child(shader_create_dialog);

	reparent_dialog = memnew(ReparentDialog);
	add_child(reparent_dialog);
	reparent_dialog->connect("reparent_requested", callable_mp(this, &SceneTreeDock::_node_reparent));

	accept = memnew(AcceptDialog);
	add_child(accept);

	set_process_shortcut_input(true);

	delete_dialog = memnew(ConfirmationDialog);
	delete_dialog->set_ok_button_text(TTRC("Delete"));
	add_child(delete_dialog);
	delete_dialog->connect(SceneStringName(confirmed), callable_mp(this, &SceneTreeDock::_delete_confirm).bind(false));

	VBoxContainer *vb = memnew(VBoxContainer);
	delete_dialog->add_child(vb);

	delete_dialog_label = memnew(Label);
	delete_dialog_label->set_focus_mode(FOCUS_ACCESSIBILITY);
	vb->add_child(delete_dialog_label);

	delete_tracks_checkbox = memnew(CheckBox(TTRC("Delete Related Animation Tracks")));
	delete_tracks_checkbox->set_pressed(true);
	vb->add_child(delete_tracks_checkbox);

	editable_instance_remove_dialog = memnew(ConfirmationDialog);
	editable_instance_remove_dialog->set_text(TTRC("Disabling \"Editable Children\" will cause all properties of this subscene's descendant nodes to be reverted to their default.\nFor the reversion to be immediate, the scene needs to be reloaded (changes won't be discarded, but there's no undo)."));
	editable_instance_remove_dialog->add_button(TTRC("OK (No Reload)"), false, "no_reload");
	editable_instance_remove_dialog->set_flag(Window::FLAG_RESIZE_DISABLED, true);
	add_child(editable_instance_remove_dialog);
	editable_instance_remove_dialog->connect(SceneStringName(confirmed), callable_mp(this, &SceneTreeDock::_toggle_editable_children_from_selection).bind(true));
	editable_instance_remove_dialog->connect("custom_action", callable_mp(this, &SceneTreeDock::_toggle_editable_children_from_selection).bind(false).unbind(1));
	editable_instance_remove_dialog->connect("custom_action", callable_mp((Window *)editable_instance_remove_dialog, &ConfirmationDialog::hide).unbind(1));

	placeholder_editable_instance_remove_dialog = memnew(ConfirmationDialog);
	placeholder_editable_instance_remove_dialog->set_text(TTRC("Enabling \"Load as Placeholder\" will disable \"Editable Children\" and cause all properties of the node to be reverted to their default.\nFor the reversion to be immediate, the scene needs to be reloaded (changes won't be discarded, but there's no undo)"));
	placeholder_editable_instance_remove_dialog->add_button(TTRC("OK (No Reload)"), false, "no_reload");
	placeholder_editable_instance_remove_dialog->set_flag(Window::FLAG_RESIZE_DISABLED, true);
	add_child(placeholder_editable_instance_remove_dialog);
	placeholder_editable_instance_remove_dialog->connect(SceneStringName(confirmed), callable_mp(this, &SceneTreeDock::_toggle_placeholder_from_selection).bind(true));
	placeholder_editable_instance_remove_dialog->connect("custom_action", callable_mp(this, &SceneTreeDock::_toggle_placeholder_from_selection).bind(false).unbind(1));
	placeholder_editable_instance_remove_dialog->connect("custom_action", callable_mp((Window *)placeholder_editable_instance_remove_dialog, &ConfirmationDialog::hide).unbind(1));

	new_scene_from_dialog = memnew(EditorFileDialog);
	new_scene_from_dialog->set_title(TTRC("Save New Scene As..."));
	new_scene_from_dialog->set_file_mode(EditorFileDialog::FILE_MODE_SAVE_FILE);
	new_scene_from_dialog->add_option(TTRC("Reset Position"), Vector<String>(), true);
	new_scene_from_dialog->add_option(TTRC("Reset Rotation"), Vector<String>(), false);
	new_scene_from_dialog->add_option(TTRC("Reset Scale"), Vector<String>(), false);
	add_child(new_scene_from_dialog);
	new_scene_from_dialog->connect("file_selected", callable_mp(this, &SceneTreeDock::_new_scene_from));

	menu = memnew(PopupMenu);
	add_child(menu);
	menu->connect(SceneStringName(id_pressed), callable_mp(this, &SceneTreeDock::_tool_selected).bind(false));

	menu_subresources = memnew(PopupMenu);
	menu_subresources->connect(SceneStringName(id_pressed), callable_mp(this, &SceneTreeDock::_tool_selected).bind(false));
	menu->add_child(menu_subresources);

	menu_properties = memnew(PopupMenu);
	add_child(menu_properties);
	menu_properties->connect(SceneStringName(id_pressed), callable_mp(this, &SceneTreeDock::_property_selected));

	clear_inherit_confirm = memnew(ConfirmationDialog);
	clear_inherit_confirm->set_flag(Window::FLAG_RESIZE_DISABLED, true);
	clear_inherit_confirm->set_text(TTRC("Clear Inheritance? (No Undo!)"));
	clear_inherit_confirm->set_ok_button_text(TTRC("Clear"));
	add_child(clear_inherit_confirm);

	set_process_input(true);

	EDITOR_DEF("_use_favorites_root_selection", false);

	Resource::_update_configuration_warning = _update_configuration_warning;
}

SceneTreeDock::~SceneTreeDock() {
	singleton = nullptr;
	if (!node_clipboard.is_empty()) {
		_clear_clipboard();
	}
}
