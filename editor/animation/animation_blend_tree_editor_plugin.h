/**************************************************************************/
/*  animation_blend_tree_editor_plugin.h                                  */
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

#include "core/object/script_language.h"
#include "editor/animation/animation_tree_editor_plugin.h"
#include "editor/gui/filter_line_edit.h"
#include "editor/inspector/editor_inspector.h"
#include "scene/animation/animation_blend_tree.h"
#include "scene/gui/button.h"
#include "scene/gui/dialogs.h"
#include "scene/gui/graph_edit.h"
#include "scene/gui/tree.h"

class AcceptDialog;
class CheckBox;
class ProgressBar;
class EditorFileDialog;
class EditorProperty;
class MenuButton;
class PanelContainer;
class RichTextLabel;
class EditorInspectorPluginAnimationNodeAnimation;

class AnimationNodeBlendTreeEditor : public AnimationTreeNodeEditorPlugin {
	GDCLASS(AnimationNodeBlendTreeEditor, AnimationTreeNodeEditorPlugin);

	Ref<AnimationNodeBlendTree> blend_tree;

	bool read_only = false;

	GraphEdit *graph = nullptr;
	Button *add_node = nullptr;

	ConfirmationDialog *members_dialog = nullptr;
	Tree *members = nullptr;
	FilterLineEdit *node_filter = nullptr;
	Vector2 graph_mouse_position = Vector2();

	PopupMenu *popup_menu = nullptr;
	Vector2 saved_node_pos = Vector2();
	bool saved_node_pos_dirty = false;
	bool has_input_ports = false;

	AcceptDialog *filter_dialog = nullptr;
	Tree *filters = nullptr;
	CheckBox *filter_enabled = nullptr;
	Button *filter_fill_selection = nullptr;
	Button *filter_invert_selection = nullptr;
	Button *filter_clear_selection = nullptr;

	HashMap<StringName, ProgressBar *> animations;
	Vector<EditorProperty *> visible_properties;

	String to_node = "";
	int to_slot = -1;
	String from_node = "";

	struct AddOption {
		String name;
		String type;
		Ref<Script> script;
		int input_port_count;
		AddOption(const String &p_name = String(), const String &p_type = String(), int p_input_port_count = 0) :
				name(p_name),
				type(p_type),
				input_port_count(p_input_port_count) {
		}
	};

	struct CopyItem {
		String id;
		Ref<AnimationNode> node;
		Vector2 position;
	};

	static Vector2 selection_center;
	static List<CopyItem> copy_items_buffer;
	static List<AnimationNodeBlendTree::NodeConnection> copy_connections_buffer;

	Vector<AddOption> add_options;
	int custom_node_option_idx = 0;
	float cached_theme_base_scale = 1.0f;

	void _copy_nodes(bool p_cut);
	void _paste_nodes(bool p_use_custom_position, const Point2 &p_custom_position);
	void _duplicate_nodes();
	void _clear_copy_buffer();

	void _dup_copy_nodes(List<CopyItem> &r_items, List<AnimationNodeBlendTree::NodeConnection> &r_connections);
	void _dup_paste_nodes(const List<CopyItem> &p_items, const List<AnimationNodeBlendTree::NodeConnection> &p_connections, const Vector2 &p_offset, bool p_duplicate);

	void _create_node_from_index(int idx);
	void _add_node(Ref<AnimationNode> p_node, const String &p_base_name, bool p_create_action);
	void _node_menu_id_pressed(int p_idx);
	void _update_popup_menu();
	void _update_tree_members();
	void _show_members_dialog(bool p_at_mouse_pos, bool p_has_input_ports = false);
	void _member_filter_changed(const String &p_text);
	void _member_create();
	void _member_cancel();
	void _member_selected();

	StringName animation_node_name_meta = StringName("_animation_node_name");
	static AnimationNodeBlendTreeEditor *singleton;

	void _node_dragged(const Vector2 &p_from, const Vector2 &p_to, const StringName &p_which);
	void _node_renamed(const String &p_text, Ref<AnimationNode> p_node, const StringName &p_name);
	void _node_renamed_focus_out(Ref<AnimationNode> p_node, const StringName &p_name);
	void _node_rename_lineedit_changed(const String &p_text);
	void _node_changed(const StringName &p_node_name);
	void _graph_gui_input(const Ref<InputEvent> &p_event);

	String current_node_rename_text;
	bool graph_update_queued = false;
	bool updating = false;
	HashSet<String> added_set;

	void _connection_request(const String &p_from, int p_from_index, const String &p_to, int p_to_index);
	void _disconnection_request(const String &p_from, int p_from_index, const String &p_to, int p_to_index);

	Variant get_drag_data_fw(const Point2 &p_point, Control *p_from);
	bool can_drop_data_fw(const Point2 &p_point, const Variant &p_data, Control *p_from) const;
	void drop_data_fw(const Point2 &p_point, const Variant &p_data, Control *p_from);

	void _scroll_changed(const Vector2 &p_scroll);
	void _node_selected(Object *p_node);
	void _node_deselected(Object *p_node);
	void _open_in_editor(const String &p_which);
	void _anim_selected(int p_index, const Array &p_options, const String &p_node);
	void _delete_node_request(const String &p_which, bool p_create_action);
	void _delete_nodes_request(const TypedArray<StringName> &p_nodes, bool p_create_action);

	bool _update_filters(const Ref<AnimationNode> &anode);
	void _inspect_filters(const String &p_which);
	void _filter_edited();
	void _filter_toggled();
	void _filter_fill_selection();
	void _filter_invert_selection();
	void _filter_clear_selection();
	void _filter_fill_selection_recursive(EditorUndoRedoManager *p_undo_redo, TreeItem *p_item, bool p_parent_filtered);
	void _filter_invert_selection_recursive(EditorUndoRedoManager *p_undo_redo, TreeItem *p_item);
	void _filter_clear_selection_recursive(EditorUndoRedoManager *p_undo_redo, TreeItem *p_item);
	Ref<AnimationNode> _filter_edit;

	void _popup(bool p_has_input_ports, const Vector2 &p_node_position);
	void _popup_request(const Vector2 &p_position);
	void _connection_to_empty(const String &p_from, int p_from_slot, const Vector2 &p_release_position);
	void _connection_from_empty(const String &p_to, int p_to_slot, const Vector2 &p_release_position);
	void _popup_hide();

	void _property_changed(const StringName &p_property, const Variant &p_value, const String &p_field, bool p_changing);

	void _update_editor_settings();

	EditorFileDialog *open_file = nullptr;
	Ref<AnimationNode> file_loaded;

	void _file_load_node();
	void _file_opened(const String &p_file);

	enum class MenuOptions {
		ADD,
		_SEPARATOR, // ignore
		CUT,
		COPY,
		PASTE,
		DEL,
		DUPLICATE,
		CLEAR_COPY_BUFFER,
		_SEPARATOR2, // ignore
		LOAD,
	};

	Ref<EditorInspectorPluginAnimationNodeAnimation>
			animation_node_inspector_plugin;
	Ref<Tween> pan_to_tween;

protected:
	void _notification(int p_what);
	static void _bind_methods();

public:
	static AnimationNodeBlendTreeEditor *get_singleton() { return singleton; }

	void add_custom_type(const String &p_name, const Ref<Script> &p_script);
	void remove_custom_type(const Ref<Script> &p_script);

	virtual Size2 get_minimum_size() const override;

	virtual bool can_edit(const Ref<AnimationNode> &p_node) override;
	virtual void edit(const Ref<AnimationNode> &p_node) override;

	void update_graph();
	void update_graph_immediately();

	void pan_to_node(const StringName &p_node_name, int p_input_index = -1);
	AnimationNodeBlendTreeEditor();
};

// EditorPluginAnimationNodeAnimation

class EditorInspectorPluginAnimationNodeAnimation : public EditorInspectorPlugin {
	GDCLASS(EditorInspectorPluginAnimationNodeAnimation, EditorInspectorPlugin);

public:
	virtual bool can_handle(Object *p_object) override;
	virtual bool parse_property(Object *p_object, const Variant::Type p_type, const String &p_path, const PropertyHint p_hint, const String &p_hint_text, const BitField<PropertyUsageFlags> p_usage, const bool p_wide) override;
};

class AnimationNodeAnimationEditorDialog : public ConfirmationDialog {
	GDCLASS(AnimationNodeAnimationEditorDialog, ConfirmationDialog);

	friend class AnimationNodeAnimationEditor;

	OptionButton *select_start = nullptr;
	OptionButton *select_end = nullptr;

public:
	AnimationNodeAnimationEditorDialog();
};

class AnimationNodeAnimationEditor : public VBoxContainer {
	GDCLASS(AnimationNodeAnimationEditor, VBoxContainer);

	Ref<AnimationNodeAnimation> animation_node_animation;
	Button *button = nullptr;
	AnimationNodeAnimationEditorDialog *dialog = nullptr;
	void _open_set_custom_timeline_from_marker_dialog();
	void _validate_markers(int p_id);
	void _confirm_set_custom_timeline_from_marker_dialog();

public:
	AnimationNodeAnimationEditor(Ref<AnimationNodeAnimation> p_animation_node_animation);

protected:
	void _notification(int p_what);
};
