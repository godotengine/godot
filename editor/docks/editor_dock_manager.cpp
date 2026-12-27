/**************************************************************************/
/*  editor_dock_manager.cpp                                               */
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

#include "editor_dock_manager.h"

#include "core/object/callable_mp.h"
#include "editor/docks/dock_tab_container.h"
#include "editor/docks/editor_dock.h"
#include "editor/editor_main_screen.h"
#include "editor/editor_node.h"
#include "editor/editor_string_names.h"
#include "editor/gui/editor_toaster.h"
#include "editor/gui/window_wrapper.h"
#include "editor/settings/editor_settings.h"
#include "editor/themes/editor_scale.h"
#include "scene/gui/box_container.h"
#include "scene/gui/button.h"
#include "scene/gui/label.h"
#include "scene/gui/popup_menu.h"
#include "scene/gui/split_container.h"
#include "scene/gui/tab_container.h"
#include "scene/main/window.h"
#include "servers/display/display_server.h"

////////////////////////////////////////////////
////////////////////////////////////////////////

void DockSplitContainer::_notification(int p_what) {
	switch (p_what) {
		case EditorSettings::NOTIFICATION_EDITOR_SETTINGS_CHANGED: {
			if (!EditorSettings::get_singleton()->check_changed_settings_in_group("interface/touchscreen")) {
				return;
			}
			set_touch_dragger_enabled(EDITOR_GET("interface/touchscreen/enable_touch_optimizations"));
		} break;
	}
}

void DockSplitContainer::_update_visibility() {
	if (is_updating) {
		return;
	}
	is_updating = true;
	bool any_visible = false;
	for (int i = 0; i < get_child_count(false); i++) {
		Control *c = Object::cast_to<Control>(get_child(i, false));
		if (!c || !c->is_visible() || c->is_set_as_top_level()) {
			continue;
		}
		any_visible = c;
		break;
	}
	set_visible(any_visible);
	is_updating = false;
}

void DockSplitContainer::add_child_notify(Node *p_child) {
	SplitContainer::add_child_notify(p_child);

	Control *child_control = nullptr;
	for (int i = 0; i < get_child_count(false); i++) {
		Control *c = Object::cast_to<Control>(get_child(i, false));
		if (!c || c->is_set_as_top_level()) {
			continue;
		}
		if (p_child == c) {
			child_control = c;
			break;
		}
	}
	if (!child_control) {
		return;
	}

	child_control->connect(SceneStringName(visibility_changed), callable_mp(this, &DockSplitContainer::_update_visibility));
	_update_visibility();
}

void DockSplitContainer::remove_child_notify(Node *p_child) {
	SplitContainer::remove_child_notify(p_child);

	Control *child_control = nullptr;
	for (int i = 0; i < get_child_count(false); i++) {
		Control *c = Object::cast_to<Control>(get_child(i, false));
		if (!c || c->is_set_as_top_level()) {
			continue;
		}
		if (p_child == c) {
			child_control = c;
			break;
		}
	}
	if (!child_control) {
		return;
	}

	child_control->disconnect(SceneStringName(visibility_changed), callable_mp(this, &DockSplitContainer::_update_visibility));
	_update_visibility();
}

Control *DockSplitContainer::get_child_as_control(int p_index) const {
	return Object::cast_to<Control>(get_child(p_index));
}

DockSplitContainer::DockSplitContainer() {
	if (EDITOR_GET("interface/touchscreen/enable_touch_optimizations")) {
		callable_mp((SplitContainer *)this, &SplitContainer::set_touch_dragger_enabled).call_deferred(true);
	}
	set_drag_nested_intersections(true);
}

////////////////////////////////////////////////
////////////////////////////////////////////////

EditorDock *EditorDockManager::_get_dock_tab_dragged() {
	if (dock_tab_dragged) {
		return dock_tab_dragged;
	}

	Dictionary dock_drop_data = EditorNode::get_singleton()->get_viewport()->gui_get_drag_data();

	// Check if we are dragging a dock.
	if (dock_drop_data.get("type", "").operator String() != "tab") {
		return nullptr;
	}

	const String tab_type = dock_drop_data.get("tab_type", "");
	if (tab_type == "tab_container_tab") {
		Node *source_tab_bar = EditorNode::get_singleton()->get_node(dock_drop_data["from_path"]);
		DockTabContainer *source_tab_container = Object::cast_to<DockTabContainer>(TabContainer::get_tab_bar_container(Object::cast_to<TabBar>(source_tab_bar)));
		if (!source_tab_container) {
			return nullptr;
		}

		dock_tab_dragged = source_tab_container->get_dock(dock_drop_data["tab_index"]);
		if (!dock_tab_dragged) {
			return nullptr;
		}

		for (int i = 0; i < EditorDock::DOCK_SLOT_MAX; i++) {
			dock_slots[i]->show_drag_hint();
		}
		for (const KeyValue<int, DockTabContainer *> &KV : extended_slots) {
			KV.value->show_drag_hint();
		}

		return dock_tab_dragged;
	}
	return nullptr;
}

void EditorDockManager::_dock_drag_stopped() {
	dock_tab_dragged = nullptr;
}

void EditorDockManager::_dock_split_dragged(int p_offset) {
	EditorNode::get_singleton()->save_editor_layout_delayed();
}

void EditorDockManager::_update_layout() {
	if (!dock_context_popup->is_inside_tree() || EditorNode::get_singleton()->is_exiting()) {
		return;
	}
	dock_context_popup->docks_updated();
	update_docks_menu();
	EditorNode::get_singleton()->save_editor_layout_delayed();
}

DockTabContainer *EditorDockManager::get_dock_container(int p_slot) const {
	if (p_slot >= EditorDock::DOCK_SLOT_BASE_EXTENDED) {
		DockTabContainer *const *slot = extended_slots.getptr(p_slot);
		ERR_FAIL_NULL_V_MSG(slot, nullptr, vformat("No extended slot with ID %d.", p_slot));
		return *slot;
	}
	ERR_FAIL_INDEX_V(p_slot, EditorDock::DOCK_SLOT_MAX, nullptr);
	return dock_slots[p_slot];
}

EditorDock *EditorDockManager::get_dock_by_name(const String &p_name) const {
	for (EditorDock *dock : all_docks) {
		if (dock->get_display_title() == p_name) {
			return dock;
		}
	}
	return nullptr;
}

void EditorDockManager::update_docks_menu() {
	docks_menu->clear();
	docks_menu->reset_size();

	const Ref<Texture2D> default_icon = docks_menu->get_editor_theme_icon(SNAME("Window"));
	const Color closed_icon_color_mod = Color(1, 1, 1, 0.5);

	bool global_menu = !bool(EDITOR_GET("interface/editor/appearance/use_embedded_menu")) && NativeMenu::get_singleton()->has_feature(NativeMenu::FEATURE_GLOBAL_MENU);
	bool dark_mode = DisplayServer::get_singleton()->is_dark_mode_supported() && DisplayServer::get_singleton()->is_dark_mode();
	int icon_max_width = EditorNode::get_singleton()->get_editor_theme()->get_constant(SNAME("class_icon_size"), EditorStringName(Editor));

	// Add docks.
	docks_menu_docks.clear();
	int id = 0;
	const Callable icon_fetch = callable_mp(EditorNode::get_singleton(), &EditorNode::get_editor_theme_native_menu_icon).bind(global_menu, dark_mode);
	for (EditorDock *dock : all_docks) {
		if (!dock->enabled || !dock->global) {
			continue;
		}
		if (dock->shortcut.is_valid()) {
			docks_menu->add_shortcut(dock->shortcut, id);
			docks_menu->set_item_text(id, dock->get_display_title());
		} else {
			docks_menu->add_item(dock->get_display_title(), id);
		}
		docks_menu->set_item_icon_max_width(id, icon_max_width);

		const Ref<Texture2D> icon = dock->get_effective_icon(icon_fetch);
		docks_menu->set_item_icon(id, icon.is_valid() ? icon : default_icon);
		if (!dock->is_open) {
			docks_menu->set_item_icon_modulate(id, closed_icon_color_mod);
			docks_menu->set_item_tooltip(id, vformat(TTR("Open the %s dock."), TTR(dock->get_display_title())));
		} else {
			docks_menu->set_item_tooltip(id, vformat(TTR("Focus on the %s dock."), TTR(dock->get_display_title())));
		}
		docks_menu_docks.push_back(dock);
		id++;
	}
}

void EditorDockManager::_docks_menu_option(int p_id) {
	EditorDock *dock = docks_menu_docks[p_id];
	ERR_FAIL_NULL(dock);
	ERR_FAIL_COND_MSG(!all_docks.has(dock), vformat("Menu option for unknown dock '%s'.", dock->get_display_title()));
	if (dock->enabled && dock->is_open) {
		PopupMenu *parent_menu = Object::cast_to<PopupMenu>(docks_menu->get_parent());
		ERR_FAIL_NULL(parent_menu);
		parent_menu->hide();
	}
	force_focus_dock(dock);
}

void EditorDockManager::_window_close_request(WindowWrapper *p_wrapper) {
	// Give the dock back to the original owner.
	EditorDock *dock = _close_window(p_wrapper);
	ERR_FAIL_COND(!all_docks.has(dock));

	if (dock->dock_slot_index != EditorDock::DOCK_SLOT_NONE) {
		dock->is_open = false;
		force_focus_dock(dock);
	} else {
		close_dock(dock);
	}
}

EditorDock *EditorDockManager::_close_window(WindowWrapper *p_wrapper) {
	p_wrapper->set_block_signals(true);
	EditorDock *dock = Object::cast_to<EditorDock>(p_wrapper->release_wrapped_control());
	p_wrapper->set_block_signals(false);
	ERR_FAIL_COND_V(!all_docks.has(dock), nullptr);

	dock->dock_window = nullptr;
	dock_windows.erase(p_wrapper);
	p_wrapper->queue_free();
	return dock;
}

void EditorDockManager::_open_dock_in_window(EditorDock *p_dock, bool p_show_window, bool p_reset_size) {
	ERR_FAIL_NULL(p_dock);

	DockTabContainer *parent_container = p_dock->get_parent_container();
	const Rect2 floating_rect = parent_container
			? parent_container->get_floating_dock_rect(p_dock)
			: DockTabContainer::get_default_floating_dock_rect(p_dock);
	Size2 dock_size = floating_rect.size;
	Point2 dock_screen_pos = floating_rect.position;

	WindowWrapper *wrapper = memnew(WindowWrapper);
	wrapper->set_window_title(vformat(TTR("%s - Godot Engine"), TTR(p_dock->get_display_title())));
	wrapper->set_margins_enabled(true);
	wrapper->set_fullscreen_enabled(true);

	EditorNode::get_singleton()->get_gui_base()->add_child(wrapper);

	_move_dock(p_dock, nullptr);
	p_dock->update_layout(EditorDock::DOCK_LAYOUT_FLOATING, EditorDock::DOCK_SLOT_NONE);
	p_dock->current_layout = EditorDock::DOCK_LAYOUT_FLOATING;
	wrapper->set_wrapped_control(p_dock);

	p_dock->dock_window = wrapper;
	p_dock->is_open = true;
	p_dock->show();

	wrapper->connect("window_close_requested", callable_mp(this, &EditorDockManager::_window_close_request).bind(wrapper));
	dock_windows.push_back(wrapper);

	if (p_show_window) {
		wrapper->restore_window(Rect2i(dock_screen_pos, dock_size), EditorNode::get_singleton()->get_gui_base()->get_window()->get_current_screen());
		_update_layout();
		if (p_reset_size) {
			// Use a default size of one third the current window size.
			Size2i popup_size = EditorNode::get_singleton()->get_window()->get_size() / 3.0;
			p_dock->get_window()->set_size(popup_size);
			p_dock->get_window()->move_to_center();
		}
		focus_dock(p_dock);
	}
}

void EditorDockManager::_restore_dock_to_saved_window(EditorDock *p_dock, const Dictionary &p_window_dump) {
	if (!p_dock->dock_window) {
		_open_dock_in_window(p_dock, false);
	}

	p_dock->dock_window->restore_window_from_saved_position(
			p_window_dump.get("window_rect", Rect2i()),
			p_window_dump.get("window_screen", -1),
			p_window_dump.get("window_screen_rect", Rect2i()));
}

void EditorDockManager::_load_docks_in_slot(DockTabContainer *p_slot, const Ref<ConfigFile> &p_layout, const String &p_section, const HashMap<String, EditorDock *> &p_dock_map, const Array &p_closed_docks, const Dictionary &p_floating_docks_dump) {
	int idx = p_slot ? p_slot->dock_slot : -1;

	const String key = DockTabContainer::get_config_key(idx);
	if (!p_layout->has_section_key(p_section, key)) {
		return;
	}

	Vector<String> names = String(p_layout->get_value(p_section, key)).split(",");
	for (int j = names.size() - 1; j >= 0; j--) {
		const String &name = names[j];
		const String section_name = p_section + "/" + name;

		EditorDock *const *dock_ptr = p_dock_map.getptr(name);
		if (!dock_ptr) {
			return;
		}
		EditorDock *dock = *dock_ptr;

		if (!dock->enabled) {
			// Don't open disabled docks.
			dock->load_layout_from_config(p_layout, section_name);
			continue;
		}

		if (p_floating_docks_dump.has(name)) {
			_restore_dock_to_saved_window(dock, p_floating_docks_dump[name]);
		} else if (idx >= 0 && !(dock->transient && !dock->is_open)) {
			// Safe to include transient open docks here because they won't be in the closed dock dump.
			if (p_closed_docks.has(name)) {
				dock->is_open = false;
				dock->hide();
				dock->emit_signal(SNAME("closed"));
				_move_dock(dock, closed_dock_parent);
			} else {
				dock->is_open = true;
				_move_dock(dock, p_slot, 0, false);
			}
		}
		dock->load_layout_from_config(p_layout, section_name);

		dock->dock_slot_index = idx;
		dock->previous_tab_index = idx >= 0 ? j : 0;
	}
}

bool EditorDockManager::_slot_has_docks(DockTabContainer *p_slot) const {
	if (p_slot->get_tab_count() > 0) {
		return true;
	}
	// Check if any closed dock belongs to this slot.
	for (const EditorDock *dock : all_docks) {
		if (!dock->is_open && dock->dock_slot_index == p_slot->dock_slot) {
			return true;
		}
	}
	return false;
}

void EditorDockManager::_move_dock_to_extended_slot(EditorDock *p_dock, DockTabContainer *p_base_slot, int p_idx) {
	int idx = EditorDock::DOCK_SLOT_BASE_EXTENDED;
	for (; idx < EditorDock::DOCK_SLOT_BASE_EXTENDED + 1000; idx++) {
		if (!extended_slots.has(idx)) {
			break;
		}
	}
	DockTabContainer *extended_slot = _create_extended_dock_slot(p_base_slot, p_idx, idx);
	ERR_FAIL_NULL(extended_slot);
	_move_dock(p_dock, extended_slot);
}

DockTabContainer *EditorDockManager::_create_extended_dock_slot(DockTabContainer *p_base_slot, int p_idx, int p_new_slot_id) {
	int base_slot = p_base_slot->get_base_slot();

	DockTabContainer *extended_slot = nullptr;
	switch (base_slot) {
		case EditorDock::DOCK_SLOT_LEFT_BL:
		case EditorDock::DOCK_SLOT_LEFT_BR:
		case EditorDock::DOCK_SLOT_LEFT_UL:
		case EditorDock::DOCK_SLOT_LEFT_UR: {
			extended_slot = memnew(SideDockTabContainer(p_new_slot_id, Rect2i()));
			extended_slot->add_margin_valid_drop(SIDE_BOTTOM, EditorDock::DOCK_SLOT_BASE_EXTENDED);
			if (base_slot == EditorDock::DOCK_SLOT_LEFT_BL || base_slot == EditorDock::DOCK_SLOT_LEFT_UL) {
				extended_slot->add_margin_valid_drop(SIDE_LEFT, EditorDock::DOCK_SLOT_BASE_EXTENDED);
			}

			if (p_idx == SIDE_LEFT) {
				DockSplitContainer *new_column = memnew(DockSplitContainer);
				new_column->set_vertical(true);
				EditorNode::get_singleton()->main_hsplit->add_child(new_column);
				EditorNode::get_singleton()->main_hsplit->move_child(new_column, MAX(p_base_slot->get_parent()->get_index() - 1, 0));
				_add_extended_dock_split(new_column);

				new_column->add_child(extended_slot);
			} else if (p_idx == SIDE_BOTTOM) {
				p_base_slot->add_sibling(extended_slot);
				p_base_slot->get_parent()->move_child(extended_slot, p_base_slot->get_index() + 1);
			}
		} break;

		case EditorDock::DOCK_SLOT_RIGHT_BL:
		case EditorDock::DOCK_SLOT_RIGHT_BR:
		case EditorDock::DOCK_SLOT_RIGHT_UL:
		case EditorDock::DOCK_SLOT_RIGHT_UR: {
			extended_slot = memnew(SideDockTabContainer(p_new_slot_id, Rect2i()));
			extended_slot->add_margin_valid_drop(SIDE_BOTTOM, EditorDock::DOCK_SLOT_BASE_EXTENDED);
			if (base_slot == EditorDock::DOCK_SLOT_RIGHT_BR || base_slot == EditorDock::DOCK_SLOT_RIGHT_UR) {
				extended_slot->add_margin_valid_drop(SIDE_RIGHT, EditorDock::DOCK_SLOT_BASE_EXTENDED);
			}

			if (p_idx == SIDE_RIGHT) {
				DockSplitContainer *new_column = memnew(DockSplitContainer);
				new_column->set_vertical(true);
				EditorNode::get_singleton()->main_hsplit->add_child(new_column);
				EditorNode::get_singleton()->main_hsplit->move_child(new_column, p_base_slot->get_parent()->get_index() + 1);
				_add_extended_dock_split(new_column);

				new_column->add_child(extended_slot);
			} else if (p_idx == SIDE_BOTTOM) {
				p_base_slot->add_sibling(extended_slot);
				p_base_slot->get_parent()->move_child(extended_slot, p_base_slot->get_index() + 1);
			}
		} break;

		case EditorDock::DOCK_SLOT_BOTTOM: {
			extended_slot = memnew(BottomSideDockTabContainer(p_new_slot_id, Rect2i()));
			extended_slot->add_margin_valid_drop(SIDE_LEFT, EditorDock::DOCK_SLOT_BOTTOM_L);
			extended_slot->add_margin_valid_drop(SIDE_RIGHT, EditorDock::DOCK_SLOT_BOTTOM_R);
			extended_slot->add_margin_valid_drop(SIDE_BOTTOM, EditorDock::DOCK_SLOT_BASE_EXTENDED);
			EditorNode::get_singleton()->center_vsplit->add_child(extended_slot);
			EditorNode::get_singleton()->center_vsplit->move_child(extended_slot, p_base_slot->get_index() + 1);
		} break;

		case EditorDock::DOCK_SLOT_BOTTOM_L:
		case EditorDock::DOCK_SLOT_BOTTOM_R: {
			extended_slot = memnew(BottomSideDockTabContainer(p_new_slot_id, Rect2i()));
			if (p_idx == SIDE_LEFT || p_idx == SIDE_RIGHT) {
				p_base_slot->add_sibling(extended_slot);
				if (p_idx == SIDE_LEFT) {
					p_base_slot->get_parent()->move_child(extended_slot, MAX(p_base_slot->get_index() - 1, 0));
				} else {
					p_base_slot->get_parent()->move_child(extended_slot, p_base_slot->get_index() + 1);
				}
				extended_slot->add_margin_valid_drop(p_idx, EditorDock::DOCK_SLOT_BASE_EXTENDED);
			} else {
				DockSplitContainer *new_row = memnew(DockSplitContainer);
				EditorNode::get_singleton()->main_vsplit->add_child(new_row);
				EditorNode::get_singleton()->main_vsplit->move_child(extended_slot, p_base_slot->get_index() + 1);
				_add_extended_dock_split(new_row);

				new_row->add_child(extended_slot);
				extended_slot->add_margin_valid_drop(SIDE_LEFT, EditorDock::DOCK_SLOT_BASE_EXTENDED);
				extended_slot->add_margin_valid_drop(SIDE_RIGHT, EditorDock::DOCK_SLOT_BASE_EXTENDED);
				extended_slot->add_margin_valid_drop(SIDE_BOTTOM, EditorDock::DOCK_SLOT_BASE_EXTENDED);
			}
		} break;
	}
	ERR_FAIL_NULL_V(extended_slot, nullptr);

	extended_slot->set_base_slot(base_slot);
	register_dock_slot(extended_slot);
	return extended_slot;
}

void EditorDockManager::_save_extended_spaces(const Ref<ConfigFile> &p_layout, const String &p_section, Node *p_parent, int p_base, bool p_reversed) const {
	int idx = 0;
	bool skip = p_base == EditorDock::DOCK_SLOT_LEFT_UL || p_base == EditorDock::DOCK_SLOT_RIGHT_UR;

	int child_count = p_parent->get_child_count();
	for (int i = 0; i < child_count; i++) {
		Node *space = p_parent->get_child(p_reversed ? child_count - i - 1 : i);
		if (skip) {
			if ((p_reversed && space == EditorNode::get_singleton()->left_l_vsplit) || (!p_reversed && space == EditorNode::get_singleton()->right_r_vsplit)) {
				skip = false;
			}
			continue;
		}
		if (default_dock_spaces.has(Object::cast_to<DockSplitContainer>(space)) || !Object::cast_to<Container>(space)) {
			continue;
		}
		PackedInt32Array slots;
		for (Node *slot : space->iterate_children()) {
			DockTabContainer *dock_container = Object::cast_to<DockTabContainer>(slot);
			if (!dock_container || !_slot_has_docks(dock_container)) {
				continue;
			}
			slots.append(dock_container->dock_slot);
		}
		if (slots.is_empty()) {
			continue;
		}
		p_layout->set_value(p_section, vformat("extended_slot_%d/%d", p_base, idx), slots);
		idx++;
	}
}

void EditorDockManager::_load_extended_spaces(const Ref<ConfigFile> &p_layout, const String &p_section, int p_base, int p_main_idx, int p_secondary_idx) {
	String base_key = vformat("extended_slot_%d/", p_base);
	for (int i = 0; i < 1000; i++) {
		const String key = base_key + itos(i);
		if (!p_layout->has_section_key(p_section, key)) {
			break;
		}
		const PackedInt32Array slots = p_layout->get_value(p_section, key);
		if (slots.is_empty()) {
			continue;
		}

		DockTabContainer *base_slot = _create_extended_dock_slot(dock_slots[p_base], p_main_idx, slots[0]);
		ERR_FAIL_NULL(base_slot);

		for (int j = 1; j < slots.size(); j++) {
			_create_extended_dock_slot(base_slot, p_secondary_idx, slots[j]);
		}
	}
}

void EditorDockManager::_save_extended_slots(const Ref<ConfigFile> &p_layout, const String &p_section, Node *p_parent, int p_base) const {
	bool skip_l = p_base == EditorDock::DOCK_SLOT_BOTTOM_L;
	bool skip_r = p_base == EditorDock::DOCK_SLOT_BOTTOM_R;

	PackedInt32Array slots;
	for (Node *slot : p_parent->iterate_children()) {
		DockTabContainer *dock_container = Object::cast_to<DockTabContainer>(slot);

		// Bottom left/right slots might have slots on either side, so they need to be saved properly.
		if (skip_l && dock_container == dock_slots[EditorDock::DOCK_SLOT_BOTTOM_L]) {
			break;
		} else if (skip_r) {
			if (dock_container == dock_slots[EditorDock::DOCK_SLOT_BOTTOM_R]) {
				skip_r = false;
			}
			continue;
		}

		if (!dock_container || dock_container->dock_slot < EditorDock::DOCK_SLOT_BASE_EXTENDED || !_slot_has_docks(dock_container)) {
			continue;
		}
		slots.append(dock_container->dock_slot);
	}
	if (!slots.is_empty()) {
		p_layout->set_value(p_section, vformat("extended_slot_%d", p_base), slots);
	}
}

void EditorDockManager::_load_extended_slots(const Ref<ConfigFile> &p_layout, const String &p_section, int p_base, int p_idx) {
	PackedInt32Array slots = p_layout->get_value(p_section, vformat("extended_slot_%d", p_base), PackedInt32Array());
	for (int i : slots) {
		_create_extended_dock_slot(dock_slots[p_base], p_idx, i);
	}
}

void EditorDockManager::_move_dock(EditorDock *p_dock, Control *p_target, int p_tab_index, bool p_set_current) {
	ERR_FAIL_NULL(p_dock);
	ERR_FAIL_COND_MSG(!all_docks.has(p_dock), vformat("Cannot move unknown dock '%s'.", p_dock->get_display_title()));

	Node *parent = p_dock->get_parent();
	if (parent == p_target) {
		if (parent && p_tab_index >= 0) {
			// Only change the tab index.
			p_dock->set_tab_index(p_tab_index, p_set_current);
		}
		return;
	}

	// Remove dock from its existing parent.
	if (parent) {
		if (p_dock->dock_window) {
			_close_window(p_dock->dock_window);
		} else {
			DockTabContainer *parent_tabs = Object::cast_to<DockTabContainer>(parent);
			EditorDock *previous_dock = nullptr;
			if (parent_tabs) {
				p_dock->previous_tab_index = parent_tabs->get_tab_idx_from_control(p_dock);

				if (parent_tabs->get_current_tab() == p_dock->previous_tab_index && parent_tabs->get_previous_tab() != -1) {
					previous_dock = parent_tabs->get_dock(parent_tabs->get_previous_tab());
				}
			}
			parent->set_block_signals(true);
			parent->remove_child(p_dock);
			parent->set_block_signals(false);
			if (parent_tabs) {
				if (previous_dock) {
					// Swap to previous tab when closing current tab.
					for (int i = 0; i < parent_tabs->get_tab_count(); i++) {
						if (parent_tabs->get_dock(i) == previous_dock) {
							parent_tabs->set_current_tab(i);
							break;
						}
					}
				}
				parent_tabs->update_visibility();
			}
		}
	}

	if (!p_target) {
		p_dock->is_open = false;
		return;
	}

	// Prevent extra visibility signals from firing.
	p_dock->hide();

	DockTabContainer *dock_tab_container = Object::cast_to<DockTabContainer>(p_target);
	if (dock_tab_container && p_target != closed_dock_parent && (dock_tab_container->layout != p_dock->current_layout || dock_tab_container->dock_slot != p_dock->dock_slot_index)) {
		p_dock->update_layout(dock_tab_container->layout, dock_tab_container->dock_slot);
		p_dock->current_layout = dock_tab_container->layout;
		p_dock->dock_slot_index = dock_tab_container->dock_slot;
	}

	// Add dock to its new parent, at the given tab index.
	p_target->set_block_signals(true);
	p_target->add_child(p_dock);
	p_target->set_block_signals(false);

	if (dock_tab_container) {
		if (dock_tab_container->is_inside_tree()) {
			p_dock->update_tab_style();
		}
		if (p_tab_index >= 0) {
			p_dock->set_tab_index(p_tab_index, p_set_current);
		}
		dock_tab_container->update_visibility();
	}
}

void EditorDockManager::_queue_update_tab_style(EditorDock *p_dock) {
	if (dirty_docks.is_empty()) {
		callable_mp(this, &EditorDockManager::_update_dirty_dock_tabs).call_deferred();
	}
	dirty_docks.insert(p_dock);
}

void EditorDockManager::_update_dirty_dock_tabs() {
	bool update_menu = false;
	for (EditorDock *dock : dirty_docks) {
		update_menu = update_menu || dock->global;
		dock->update_tab_style();
	}
	dirty_docks.clear();

	if (update_menu) {
		update_docks_menu();
	}
}

void EditorDockManager::_add_extended_dock_split(DockSplitContainer *p_split) {
	extended_dock_splits.push_back(p_split);
	p_split->connect("dragged", callable_mp(this, &EditorDockManager::_dock_split_dragged));
}

void EditorDockManager::add_default_dock_space(DockSplitContainer *p_slot) {
	default_dock_spaces.push_back(p_slot);
	add_default_dock_split(p_slot);
}

void EditorDockManager::add_default_dock_split(DockSplitContainer *p_split) {
	default_dock_splits.push_back(p_split);
	p_split->connect("dragged", callable_mp(this, &EditorDockManager::_dock_split_dragged));
}

void EditorDockManager::save_docks_to_config(Ref<ConfigFile> p_layout, const String &p_section) const {
	// Get rid of potentially invalid data.
	if (p_layout->has_section(p_section)) {
		p_layout->erase_section(p_section);
	}
	p_layout->set_value(p_section, "version", LAYOUT_VERSION);

	// Save docks by dock slot.
	for (int i = 0; i < EditorDock::DOCK_SLOT_MAX; i++) {
		dock_slots[i]->save_docks_to_config(p_layout, p_section);
	}
	for (const KeyValue<int, DockTabContainer *> &KV : extended_slots) {
		KV.value->save_docks_to_config(p_layout, p_section);
	}

	// Save extended dock slots.
	_save_extended_spaces(p_layout, p_section, EditorNode::get_singleton()->main_hsplit, EditorDock::DOCK_SLOT_LEFT_UL, true);
	_save_extended_spaces(p_layout, p_section, EditorNode::get_singleton()->main_hsplit, EditorDock::DOCK_SLOT_RIGHT_UR);
	_save_extended_slots(p_layout, p_section, EditorNode::get_singleton()->left_l_vsplit, EditorDock::DOCK_SLOT_LEFT_BL);
	_save_extended_slots(p_layout, p_section, EditorNode::get_singleton()->right_r_vsplit, EditorDock::DOCK_SLOT_RIGHT_BR);
	_save_extended_slots(p_layout, p_section, EditorNode::get_singleton()->center_vsplit, EditorDock::DOCK_SLOT_BOTTOM);
	_save_extended_spaces(p_layout, p_section, EditorNode::get_singleton()->main_vsplit, EditorDock::DOCK_SLOT_BOTTOM_L);
	_save_extended_slots(p_layout, p_section, EditorNode::get_singleton()->bottom_hsplit, EditorDock::DOCK_SLOT_BOTTOM_L);
	_save_extended_slots(p_layout, p_section, EditorNode::get_singleton()->bottom_hsplit, EditorDock::DOCK_SLOT_BOTTOM_R);

	// Save docks in windows.
	Dictionary floating_docks_dump;
	for (WindowWrapper *wrapper : dock_windows) {
		EditorDock *dock = Object::cast_to<EditorDock>(wrapper->get_wrapped_control());

		Dictionary window_dump;
		window_dump["window_rect"] = wrapper->get_window_rect();

		int screen = wrapper->get_window_screen();
		window_dump["window_screen"] = wrapper->get_window_screen();
		window_dump["window_screen_rect"] = DisplayServer::get_singleton()->screen_get_usable_rect(screen);

		String name = dock->get_effective_layout_key();
		if (!dock->transient) {
			floating_docks_dump[name] = window_dump;
		}

		// Append to regular dock section so we know where to restore it to.
		int dock_slot_id = dock->dock_slot_index;
		String config_key = DockTabContainer::get_config_key(dock_slot_id);

		String names = p_layout->get_value(p_section, config_key, "");
		if (names.is_empty()) {
			names = name;
		} else {
			names += "," + name;
		}
		p_layout->set_value(p_section, config_key, names);
	}
	p_layout->set_value(p_section, "dock_floating", floating_docks_dump);

	Array closed_docks_dump;
	for (const EditorDock *dock : all_docks) {
		const String section_name = p_section + "/" + dock->get_effective_layout_key();
		dock->save_layout_to_config(p_layout, section_name);

		if (dock->is_open) {
			continue;
		}

		// Save closed docks.
		const String name = dock->get_effective_layout_key();
		if (!dock->transient) {
			closed_docks_dump.push_back(name);
		}

		int dock_slot_id = dock->dock_slot_index;
		String config_key = DockTabContainer::get_config_key(dock_slot_id);

		String names = p_layout->get_value(p_section, config_key, "");
		if (names.is_empty()) {
			names = name;
		} else {
			names += "," + name;
		}
		p_layout->set_value(p_section, config_key, names);
	}
	p_layout->set_value(p_section, "dock_closed", closed_docks_dump);

	// Distraction-free mode hides both the sides and lower docks, so skip to avoid overriding those values.
	if (!EditorNode::get_singleton()->is_distraction_free_mode_enabled()) {
		// Save SplitContainer offsets.

		int idx = 1;
		for (const DockSplitContainer *dock_split : default_dock_splits) {
			p_layout->set_value(p_section, "dock_split_" + itos(idx), dock_split->get_split_offsets());
			idx++;
		}

		idx = EditorDock::DOCK_SLOT_BASE_EXTENDED;
		for (const DockSplitContainer *dock_split : extended_dock_splits) {
			bool is_empty = true;
			for (Node *child : dock_split->iterate_children()) {
				DockTabContainer *dock_container = Object::cast_to<DockTabContainer>(child);
				if (dock_container && _slot_has_docks(dock_container)) {
					is_empty = false;
					break;
				}
			}
			if (is_empty) {
				// Don't store dock splits without docks, as they are not going to be restored.
				continue;
			}

			p_layout->set_value(p_section, "dock_split_" + itos(idx), dock_split->get_split_offsets());
			idx++;
		}
	}
}

void EditorDockManager::load_docks_from_config(Ref<ConfigFile> p_layout, const String &p_section, bool p_first_load) {
	Array closed_docks = p_layout->get_value(p_section, "dock_closed", Array());

	Dictionary floating_docks_dump;
	if (EditorNode::get_singleton()->is_multi_window_enabled() && (!p_first_load || EDITOR_GET("interface/multi_window/restore_windows_on_load"))) {
		// Floating docks allowed.
		p_layout->get_value(p_section, "dock_floating", Dictionary());
	}

	// Restore extended slots.
	_load_extended_spaces(p_layout, p_section, EditorDock::DOCK_SLOT_LEFT_UL, SIDE_LEFT, SIDE_BOTTOM);
	_load_extended_spaces(p_layout, p_section, EditorDock::DOCK_SLOT_RIGHT_UR, SIDE_RIGHT, SIDE_BOTTOM);
	_load_extended_slots(p_layout, p_section, EditorDock::DOCK_SLOT_LEFT_BL, SIDE_BOTTOM);
	_load_extended_slots(p_layout, p_section, EditorDock::DOCK_SLOT_RIGHT_BR, SIDE_BOTTOM);
	_load_extended_slots(p_layout, p_section, EditorDock::DOCK_SLOT_LEFT_BR, SIDE_BOTTOM);
	_load_extended_slots(p_layout, p_section, EditorDock::DOCK_SLOT_RIGHT_BL, SIDE_BOTTOM);
	_load_extended_slots(p_layout, p_section, EditorDock::DOCK_SLOT_BOTTOM, SIDE_BOTTOM);
	_load_extended_spaces(p_layout, p_section, EditorDock::DOCK_SLOT_BOTTOM_L, SIDE_BOTTOM, SIDE_RIGHT);
	_load_extended_slots(p_layout, p_section, EditorDock::DOCK_SLOT_BOTTOM_L, SIDE_LEFT);
	_load_extended_slots(p_layout, p_section, EditorDock::DOCK_SLOT_BOTTOM_R, SIDE_RIGHT);

	// Store the docks by name for easy lookup.
	HashMap<String, EditorDock *> dock_map;
	for (EditorDock *dock : all_docks) {
		dock_map[dock->get_effective_layout_key()] = dock;
	}

	// Load docks by slot.
	_load_docks_in_slot(nullptr, p_layout, p_section, dock_map, closed_docks, floating_docks_dump);
	for (int i = 0; i < EditorDock::DOCK_SLOT_MAX; i++) {
		_load_docks_in_slot(dock_slots[i], p_layout, p_section, dock_map, closed_docks, floating_docks_dump);
	}
	for (const KeyValue<int, DockTabContainer *> &KV : extended_slots) {
		_load_docks_in_slot(KV.value, p_layout, p_section, dock_map, closed_docks, floating_docks_dump);
	}

	// Set the selected tabs.
	for (int i = 0; i < EditorDock::DOCK_SLOT_MAX; i++) {
		int selected_tab_idx = p_layout->get_value(p_section, DockTabContainer::get_config_key(i) + "_selected_tab_idx", -1);
		dock_slots[i]->load_selected_tab(selected_tab_idx);
	}

	saved_main_hsplit_offsets.clear();

	// Load SplitContainer offsets.
	if (p_layout->get_value(p_section, "version", -1).operator int() < LAYOUT_VERSION) {
		EditorToaster::get_singleton()->popup_str(TTR("The loaded editor comes from an older version. Split offsets won't be loaded."), EditorToaster::SEVERITY_WARNING);
	} else {
		int idx = 1;
		for (DockSplitContainer *dock_split : default_dock_splits) {
			dock_split->set_split_offsets(p_layout->get_value(p_section, "dock_split_" + itos(idx), PackedInt32Array()));
			idx++;
		}

		idx = EditorDock::DOCK_SLOT_BASE_EXTENDED;
		for (DockSplitContainer *dock_split : extended_dock_splits) {
			dock_split->set_split_offsets(p_layout->get_value(p_section, "dock_split_" + itos(idx), PackedInt32Array()));
			idx++;
		}
	}

	update_docks_menu();
}

void EditorDockManager::set_dock_slot_highlighted(int p_slot, bool p_highlighted) {
	ERR_FAIL_INDEX(p_slot, EditorDock::DOCK_SLOT_MAX);
	if (p_highlighted) {
		dock_slots[p_slot]->show_drag_hint();
	} else {
		dock_slots[p_slot]->get_drag_hint()->hide();
	}
	dock_slots[p_slot]->get_drag_hint()->set_highlighted(p_highlighted);
}

void EditorDockManager::set_dock_enabled(EditorDock *p_dock, bool p_enabled) {
	ERR_FAIL_NULL(p_dock);
	ERR_FAIL_COND_MSG(!all_docks.has(p_dock), vformat("Cannot set enabled unknown dock '%s'.", p_dock->get_display_title()));

	if (p_dock->enabled == p_enabled) {
		return;
	}

	p_dock->enabled = p_enabled;
	if (p_enabled) {
		open_dock(p_dock, false);
	} else {
		close_dock(p_dock);
	}
}

void EditorDockManager::close_dock(EditorDock *p_dock) {
	ERR_FAIL_NULL(p_dock);
	ERR_FAIL_COND_MSG(!all_docks.has(p_dock), vformat("Cannot close unknown dock '%s'.", p_dock->get_display_title()));

	if (!p_dock->is_open) {
		return;
	}

	p_dock->is_open = false;
	p_dock->emit_signal(SNAME("closed"));

	DockTabContainer *parent_container = p_dock->get_parent_container();
	if (parent_container) {
		parent_container->dock_closed(p_dock);
	}

	_move_dock(p_dock, closed_dock_parent);

	_update_layout();
}

void EditorDockManager::open_dock(EditorDock *p_dock, bool p_set_current) {
	ERR_FAIL_NULL(p_dock);
	ERR_FAIL_COND_MSG(!all_docks.has(p_dock), vformat("Cannot open unknown dock '%s'.", p_dock->get_display_title()));

	if (p_dock->is_open) {
		// Show the dock if it is already open.
		if (p_set_current) {
			_make_dock_visible(p_dock, false);
		}
		return;
	}

	p_dock->is_open = true;

	// Open dock to its previous location.
	if (p_dock->dock_slot_index != EditorDock::DOCK_SLOT_NONE) {
		DockTabContainer *slot = get_dock_container(p_dock->dock_slot_index);
		int tab_index = p_dock->previous_tab_index;
		if (tab_index < 0) {
			tab_index = slot->get_tab_count();
		}

		_move_dock(p_dock, slot, tab_index, p_set_current && slot->can_switch_dock());
	} else {
		_open_dock_in_window(p_dock, true, true);
		return;
	}

	_update_layout();
}

void EditorDockManager::make_dock_floating(EditorDock *p_dock) {
	ERR_FAIL_NULL(p_dock);
	ERR_FAIL_COND_MSG(!all_docks.has(p_dock), vformat("Cannot make unknown dock '%s' floating.", p_dock->get_display_title()));

	if (!p_dock->dock_window) {
		_open_dock_in_window(p_dock);
	}
}

void EditorDockManager::_make_dock_visible(EditorDock *p_dock, bool p_grab_focus) {
	if (p_dock->dock_window) {
		if (p_grab_focus) {
			p_dock->get_window()->grab_focus();
			p_dock->emit_signal("_focused");
		}
		return;
	}

	DockTabContainer *tab_container = p_dock->get_parent_container();
	if (!tab_container || (!forced_focus && !tab_container->can_switch_dock())) {
		return;
	}

	if (p_grab_focus) {
		tab_container->get_tab_bar()->grab_focus(true);
		p_dock->emit_signal("_focused");
	}

	if (!p_dock->is_visible_in_tree()) {
		int tab_index = tab_container->get_tab_idx_from_control(p_dock);
		tab_container->set_current_tab(tab_index);
	}
}

void EditorDockManager::focus_dock(EditorDock *p_dock) {
	ERR_FAIL_NULL(p_dock);
	ERR_FAIL_COND_MSG(!all_docks.has(p_dock), vformat("Cannot focus unknown dock '%s'.", p_dock->get_display_title()));

	if (!p_dock->enabled) {
		return;
	}

	if (!p_dock->is_open) {
		p_dock->emit_signal("opened");
		open_dock(p_dock, false);
	}

	_make_dock_visible(p_dock, true);
}

void EditorDockManager::force_focus_dock(EditorDock *p_dock) {
	forced_focus = true;
	focus_dock(p_dock);
	forced_focus = false;
}

void EditorDockManager::add_dock(EditorDock *p_dock) {
	ERR_FAIL_NULL(p_dock);
	ERR_FAIL_COND_MSG(all_docks.has(p_dock), vformat("Cannot add dock '%s', already added.", p_dock->get_display_title()));

	p_dock->dock_slot_index = p_dock->default_slot;
	all_docks.push_back(p_dock);
	p_dock->connect("_tab_style_changed", callable_mp(this, &EditorDockManager::_queue_update_tab_style).bind(p_dock));
	p_dock->connect("renamed", callable_mp(this, &EditorDockManager::_queue_update_tab_style).bind(p_dock));

	if (p_dock->default_slot != EditorDock::DOCK_SLOT_NONE) {
		open_dock(p_dock, false);
	} else {
		closed_dock_parent->add_child(p_dock);
		p_dock->hide();
		_update_layout();
	}
}

void EditorDockManager::remove_dock(EditorDock *p_dock) {
	ERR_FAIL_NULL(p_dock);
	ERR_FAIL_COND_MSG(!all_docks.has(p_dock), vformat("Cannot remove unknown dock '%s'.", p_dock->get_display_title()));

	_move_dock(p_dock, nullptr);

	all_docks.erase(p_dock);
	p_dock->disconnect("_tab_style_changed", callable_mp(this, &EditorDockManager::_queue_update_tab_style));
	p_dock->disconnect("renamed", callable_mp(this, &EditorDockManager::_queue_update_tab_style));
	_update_layout();
}

void EditorDockManager::set_docks_visible(bool p_show) {
	if (docks_visible == p_show) {
		return;
	}

	if (!p_show) {
		saved_main_hsplit_offsets = EditorNode::get_singleton()->main_hsplit->get_split_offsets();
	}

	docks_visible = p_show;
	for (int i = 0; i < EditorDock::DOCK_SLOT_MAX; i++) {
		// Show and hide in reverse order due to the SplitContainer prioritizing the last split offset.
		dock_slots[docks_visible ? i : EditorDock::DOCK_SLOT_MAX - i - 1]->update_visibility();
	}

	if (p_show) {
		if (saved_main_hsplit_offsets.size() == EditorNode::get_singleton()->main_hsplit->get_split_offsets().size()) {
			EditorNode::get_singleton()->main_hsplit->set_split_offsets(saved_main_hsplit_offsets);
		}
	}

	for (const KeyValue<int, DockTabContainer *> &KV : extended_slots) {
		KV.value->update_visibility();
	}
	_update_layout();
}

bool EditorDockManager::are_docks_visible() const {
	return docks_visible;
}

void EditorDockManager::update_tab_styles() {
	for (EditorDock *dock : all_docks) {
		dock->update_tab_style();
	}
}

void EditorDockManager::set_tab_icon_max_width(int p_max_width) {
	for (int i = 0; i < EditorDock::DOCK_SLOT_MAX; i++) {
		dock_slots[i]->add_theme_constant_override(SNAME("icon_max_width"), p_max_width);
	}
}

void EditorDockManager::register_dock_slot(DockTabContainer *p_tab_container) {
	ERR_FAIL_NULL(p_tab_container);
	if (p_tab_container->dock_slot < EditorDock::DOCK_SLOT_MAX) {
		dock_slots[p_tab_container->dock_slot] = p_tab_container;
	} else {
		extended_slots.insert(p_tab_container->dock_slot, p_tab_container);
	}

	p_tab_container->set_dock_context_popup(dock_context_popup);
	p_tab_container->connect("tab_changed", callable_mp(this, &EditorDockManager::_update_layout).unbind(1));
	p_tab_container->connect("active_tab_rearranged", callable_mp(this, &EditorDockManager::_update_layout).unbind(1));
}

PopupMenu *EditorDockManager::get_docks_menu() {
	return docks_menu;
}

EditorDockManager::EditorDockManager() {
	singleton = this;

	closed_dock_parent = memnew(Control);
	closed_dock_parent->hide();
	EditorNode::get_singleton()->get_gui_base()->add_child(closed_dock_parent);

	dock_context_popup = memnew(DockContextPopup);
	EditorNode::get_singleton()->get_gui_base()->add_child(dock_context_popup);
	EditorNode::get_singleton()->add_child(memnew(DockShortcutHandler));

	docks_menu = memnew(PopupMenu);
	docks_menu->set_hide_on_item_selection(false);
	docks_menu->connect(SceneStringName(id_pressed), callable_mp(this, &EditorDockManager::_docks_menu_option));
	EditorNode::get_singleton()->get_gui_base()->connect(SceneStringName(theme_changed), callable_mp(this, &EditorDockManager::update_docks_menu));
}

////////////////////////////////////////////////
////////////////////////////////////////////////

void DockContextPopup::_notification(int p_what) {
	switch (p_what) {
		case Control::NOTIFICATION_LAYOUT_DIRECTION_CHANGED:
		case NOTIFICATION_TRANSLATION_CHANGED:
		case NOTIFICATION_THEME_CHANGED: {
			if (make_float_button) {
				make_float_button->set_button_icon(get_editor_theme_icon(SNAME("MakeFloating")));
			}
			if (is_layout_rtl()) {
				tab_move_left_button->set_button_icon(get_editor_theme_icon(SNAME("Forward")));
				tab_move_right_button->set_button_icon(get_editor_theme_icon(SNAME("Back")));
				tab_move_left_button->set_tooltip_text(TTR("Move this dock right one tab."));
				tab_move_right_button->set_tooltip_text(TTR("Move this dock left one tab."));
			} else {
				tab_move_left_button->set_button_icon(get_editor_theme_icon(SNAME("Back")));
				tab_move_right_button->set_button_icon(get_editor_theme_icon(SNAME("Forward")));
				tab_move_left_button->set_tooltip_text(TTR("Move this dock left one tab."));
				tab_move_right_button->set_tooltip_text(TTR("Move this dock right one tab."));
			}
			close_button->set_button_icon(get_editor_theme_icon(SNAME("Close")));
		} break;
	}
}

void DockContextPopup::_slot_clicked(int p_slot) {
	DockTabContainer *target_tab_container = dock_manager->dock_slots[p_slot];
	if (context_dock->get_parent_container() != target_tab_container) {
		dock_manager->_move_dock(context_dock, target_tab_container, target_tab_container->get_tab_count());
		dock_manager->_update_layout();
		hide();
	}
}

void DockContextPopup::_tab_move_left() {
	TabContainer *tab_container = context_dock->get_parent_container();
	if (!tab_container) {
		return;
	}
	int new_index = tab_container->get_tab_idx_from_control(context_dock) - 1;
	context_dock->set_tab_index(new_index, true);
	dock_manager->_update_layout();
	dock_select->queue_redraw();
}

void DockContextPopup::_tab_move_right() {
	TabContainer *tab_container = context_dock->get_parent_container();
	if (!tab_container) {
		return;
	}
	int new_index = tab_container->get_tab_idx_from_control(context_dock) + 1;
	context_dock->set_tab_index(new_index, true);
	dock_manager->_update_layout();
	dock_select->queue_redraw();
}

void DockContextPopup::_close_dock() {
	hide();
	dock_manager->close_dock(context_dock);
}

void DockContextPopup::_float_dock() {
	hide();
	dock_manager->_open_dock_in_window(context_dock);
}

void DockContextPopup::_update_buttons() {
	if (context_dock->global || context_dock->closable) {
		close_button->set_tooltip_text(TTRC("Close this dock."));
		close_button->set_disabled(false);
	} else {
		close_button->set_tooltip_text(TTRC("This dock can't be closed."));
		close_button->set_disabled(true);
	}
	if (EditorNode::get_singleton()->is_multi_window_enabled()) {
		if (!(context_dock->available_layouts & EditorDock::DOCK_LAYOUT_FLOATING)) {
			make_float_button->set_tooltip_text(TTRC("This dock does not support floating."));
			make_float_button->set_disabled(true);
		} else {
			make_float_button->set_tooltip_text(TTRC("Make this dock floating."));
			make_float_button->set_disabled(false);
		}
	}

	// Update tab move buttons.
	tab_move_left_button->set_disabled(true);
	tab_move_right_button->set_disabled(true);
	DockTabContainer *context_tab_container = context_dock->get_parent_container();
	if (context_tab_container && context_tab_container->get_tab_count() > 0) {
		int context_tab_index = context_tab_container->get_tab_idx_from_control(context_dock);
		tab_move_left_button->set_disabled(context_tab_index == 0);
		tab_move_right_button->set_disabled(context_tab_index >= context_tab_container->get_tab_count() - 1);
	}
	reset_size();
}

void DockContextPopup::set_dock(EditorDock *p_dock) {
	context_dock = p_dock;
	dock_select->context_dock = p_dock;
	_update_buttons();
}

void DockContextPopup::docks_updated() {
	if (!is_visible()) {
		return;
	}
	_update_buttons();
}

DockContextPopup::DockContextPopup() {
	dock_manager = EditorDockManager::get_singleton();

	dock_select_popup_vb = memnew(VBoxContainer);
	add_child(dock_select_popup_vb);

	HBoxContainer *header_hb = memnew(HBoxContainer);
	tab_move_left_button = memnew(Button);
	tab_move_left_button->set_accessibility_name(TTRC("Move Tab Left"));
	tab_move_left_button->set_flat(true);
	tab_move_left_button->set_focus_mode(Control::FOCUS_ACCESSIBILITY);
	tab_move_left_button->connect(SceneStringName(pressed), callable_mp(this, &DockContextPopup::_tab_move_left));
	header_hb->add_child(tab_move_left_button);

	Label *position_label = memnew(Label);
	position_label->set_text(TTRC("Dock Position"));
	position_label->set_h_size_flags(Control::SIZE_EXPAND_FILL);
	position_label->set_horizontal_alignment(HORIZONTAL_ALIGNMENT_CENTER);
	header_hb->add_child(position_label);

	tab_move_right_button = memnew(Button);
	tab_move_right_button->set_accessibility_name(TTRC("Move Tab Right"));
	tab_move_right_button->set_flat(true);
	tab_move_right_button->set_focus_mode(Control::FOCUS_ACCESSIBILITY);
	tab_move_right_button->connect(SceneStringName(pressed), callable_mp(this, &DockContextPopup::_tab_move_right));

	header_hb->add_child(tab_move_right_button);
	dock_select_popup_vb->add_child(header_hb);

	dock_select = memnew(DockSlotGrid);
	dock_select_popup_vb->add_child(dock_select);
	dock_select->connect("slot_clicked", callable_mp(this, &DockContextPopup::_slot_clicked));

	Control *separator = memnew(Control);
	separator->set_custom_minimum_size(Vector2(0, 8 * EDSCALE));
	dock_select_popup_vb->add_child(separator);

	make_float_button = memnew(Button);
	make_float_button->set_text(TTRC("Make Floating"));
	if (!EditorNode::get_singleton()->is_multi_window_enabled()) {
		make_float_button->set_disabled(true);
		make_float_button->set_tooltip_text(EditorNode::get_singleton()->get_multiwindow_support_tooltip_text());
	}
	make_float_button->set_focus_mode(Control::FOCUS_ACCESSIBILITY);
	make_float_button->set_h_size_flags(Control::SIZE_EXPAND_FILL);
	make_float_button->connect(SceneStringName(pressed), callable_mp(this, &DockContextPopup::_float_dock));
	dock_select_popup_vb->add_child(make_float_button);

	close_button = memnew(Button);
	close_button->set_text(TTRC("Close"));
	close_button->set_focus_mode(Control::FOCUS_ACCESSIBILITY);
	close_button->set_h_size_flags(Control::SIZE_EXPAND_FILL);
	close_button->connect(SceneStringName(pressed), callable_mp(this, &DockContextPopup::_close_dock));
	dock_select_popup_vb->add_child(close_button);
}

void DockShortcutHandler::shortcut_input(const Ref<InputEvent> &p_event) {
	if (p_event.is_null() || !p_event->is_pressed() || p_event->is_echo()) {
		return;
	}

	for (EditorDock *dock : EditorDockManager::get_singleton()->all_docks) {
		const Ref<Shortcut> &dock_shortcut = dock->get_dock_shortcut();
		if (dock_shortcut.is_valid() && dock_shortcut->matches_event(p_event)) {
			bool was_visible = dock->is_visible();
			if (!dock->transient || dock->is_open) {
				EditorDockManager::get_singleton()->force_focus_dock(dock);
			}
			DockTabContainer *dock_container = dock->get_parent_container();
			if (dock_container) {
				dock_container->dock_focused(dock, was_visible);
			}
			get_viewport()->set_input_as_handled();
			break;
		}
	}
}

void DockSlotGrid::_update_rect_cache() {
	for (int i = 0; i < EditorDock::DOCK_SLOT_MAX; i++) {
		Rect2 rect = EditorDockManager::get_singleton()->dock_slots[i]->grid_rect;
		if (is_layout_rtl()) {
			rect.position.x = GRID_SIZE.x - rect.position.x - rect.size.x;
		}
		rect.position = rect.position * CELL_SIZE * EDSCALE + (rect.position + Vector2i(0, 1)) * MARGINS * EDSCALE;
		rect.size = rect.size * CELL_SIZE * EDSCALE + (rect.size - Vector2i(1, 1)) * MARGINS * EDSCALE;
		rect_cache[i] = rect;
	}
}

void DockSlotGrid::_bind_methods() {
	ADD_SIGNAL(MethodInfo("slot_clicked", PropertyInfo(Variant::INT, "slot")));
}

void DockSlotGrid::_notification(int p_what) {
	switch (p_what) {
		case NOTIFICATION_LAYOUT_DIRECTION_CHANGED:
		case NOTIFICATION_TRANSLATION_CHANGED: {
			rect_cache_dirty = true;
		} break;

		case NOTIFICATION_DRAW: {
			if (rect_cache_dirty) {
				_update_rect_cache();
				rect_cache_dirty = false;
			}
			Color used_dock_color = Color(0.6, 0.6, 0.6, 0.8);
			Color hovered_dock_color = Color(0.8, 0.8, 0.8, 0.8);
			Color tab_selected_color = get_theme_color(SNAME("mono_color"), EditorStringName(Editor));
			Color tab_unselected_color = used_dock_color;
			Color unused_dock_color = used_dock_color;
			unused_dock_color.a = 0.4;
			Color unusable_dock_color = unused_dock_color;
			unusable_dock_color.a = 0.1;
			Color tab_unusable_color = unusable_dock_color;

			TabContainer *context_tab_container = context_dock->get_parent_container();
			int context_tab_index = -1;
			if (context_tab_container && context_tab_container->get_tab_count() > 0) {
				context_tab_index = context_tab_container->get_tab_idx_from_control(context_dock);
			}

			for (int i = 0; i < EditorDock::DOCK_SLOT_MAX; i++) {
				const Rect2i slot_rect = rect_cache[i];
				int max_tabs = EditorDockManager::get_singleton()->dock_slots[i]->grid_rect.size.x * TABS_PER_CELL;

				DockTabContainer *dock_slot = EditorDockManager::get_singleton()->dock_slots[i];
				bool is_context_slot = context_tab_container == dock_slot;
				bool is_slot_available = context_dock->available_layouts & dock_slot->layout;
				int tabs_to_draw = MIN(max_tabs, dock_slot->get_tab_count());

				if (i == context_dock->dock_slot_index) {
					draw_rect(slot_rect, tab_selected_color);
				} else if (!is_slot_available) {
					draw_rect(slot_rect, unusable_dock_color);
				} else if (i == hovered_slot) {
					draw_rect(slot_rect, hovered_dock_color);
				} else if (tabs_to_draw == 0) {
					draw_rect(slot_rect, unused_dock_color);
				} else {
					draw_rect(slot_rect, used_dock_color);
				}

				real_t tab_width = ((slot_rect.size.x - (max_tabs - 1) * TAB_MARGIN * EDSCALE) / max_tabs);
				real_t initial_offset = (slot_rect.size.x - (max_tabs * tab_width + (max_tabs - 1) * TAB_MARGIN * EDSCALE)) * 0.5;

				for (int j = 0; j < tabs_to_draw; j++) {
					real_t pos_x = is_layout_rtl()
							? slot_rect.size.x - (initial_offset + (j + 1) * tab_width + j * TAB_MARGIN * EDSCALE)
							: initial_offset + j * (tab_width + TAB_MARGIN * EDSCALE);
					const Rect2 tab_rect = Rect2(slot_rect.position + Vector2(pos_x, -MARGINS.y * EDSCALE + MARGINS.y * EDSCALE / 4), Vector2(tab_width, MARGINS.y * EDSCALE / 2));
					if (is_context_slot && context_tab_index == j) {
						draw_rect(tab_rect, tab_selected_color);
					} else if (is_slot_available) {
						draw_rect(tab_rect, tab_unselected_color);
					} else {
						draw_rect(tab_rect, tab_unusable_color);
					}
				}
			}
		} break;

		case NOTIFICATION_MOUSE_EXIT: {
			if (hovered_slot > -1) {
				EditorDockManager::get_singleton()->set_dock_slot_highlighted(hovered_slot, false);
				hovered_slot = -1;
				queue_redraw();
			}
		} break;
	}
}

void DockSlotGrid::gui_input(const Ref<InputEvent> &p_event) {
	Ref<InputEventMouse> me = p_event;
	if (me.is_valid()) {
		Vector2 point = me->get_position();

		int over_dock_slot = -1;
		for (int i = 0; i < EditorDock::DOCK_SLOT_MAX; i++) {
			if (rect_cache[i].has_point(point)) {
				over_dock_slot = i;
				break;
			}
		}

		if (over_dock_slot != hovered_slot) {
			if (hovered_slot != -1) {
				EditorDockManager::get_singleton()->set_dock_slot_highlighted(hovered_slot, false);
			}
			hovered_slot = over_dock_slot;
			if (hovered_slot != -1 && hovered_slot != context_dock->dock_slot_index &&
					context_dock->available_layouts & EditorDockManager::get_singleton()->dock_slots[hovered_slot]->layout) {
				EditorDockManager::get_singleton()->set_dock_slot_highlighted(hovered_slot, true);
			}
			queue_redraw();
		}

		if (over_dock_slot == -1) {
			return;
		}

		Ref<InputEventMouseButton> mb = me;
		DockTabContainer *target_tab_container = EditorDockManager::get_singleton()->dock_slots[over_dock_slot];
		if (context_dock->get_parent_container() == target_tab_container) {
			return;
		}

		if (!(context_dock->available_layouts & target_tab_container->layout)) {
			return;
		}

		if (mb.is_valid() && mb->get_button_index() == MouseButton::LEFT && mb->is_pressed()) {
			emit_signal("slot_clicked", over_dock_slot);
		}
	}
}

Size2 DockSlotGrid::get_minimum_size() const {
	return GRID_SIZE * CELL_SIZE * EDSCALE + (GRID_SIZE - Vector2i(1, 0)) * MARGINS * EDSCALE;
}
