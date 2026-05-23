/**************************************************************************/
/*  dock_tab_container.h                                                  */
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

#include "editor/docks/editor_dock.h"
#include "scene/gui/tab_container.h"

class ConfigFile;
class DockContextPopup;
class DockTabContainer;
class EditorDockManager;
class StyleBoxFlat;

class EditorDockDragHint : public Control {
	GDCLASS(EditorDockDragHint, Control);

	static constexpr float SIDE_DROP_MARGIN = 0.2;

	DockTabContainer *dock_container = nullptr;
	Control *drop_tabbar_parent = nullptr;
	TabBar *drop_tabbar = nullptr;

	Ref<StyleBoxFlat> dock_drop_highlight;
	bool can_drop_dock = false;
	bool mouse_inside = false;
	bool mouse_inside_tabbar = false;
	int mouse_margin_index = -1;
	int mouse_margin_target_slot = -1;
	bool highlighted = false;

	void _drag_move_tab(int p_from_index, int p_to_index);
	void _drag_move_tab_from(TabBar *p_from_tabbar, int p_from_index, int p_to_index);

protected:
	virtual void gui_input(const Ref<InputEvent> &p_event) override;

	void _notification(int p_what);
	virtual bool can_drop_data(const Point2 &p_point, const Variant &p_data) const override;
	virtual void drop_data(const Point2 &p_point, const Variant &p_data) override;

public:
	void set_slot(DockTabContainer *p_slot);
	void set_highlighted(bool p_highlighted);

	EditorDockDragHint();
};

class DockTabContainer : public TabContainer {
	GDCLASS(DockTabContainer, TabContainer);

	EditorDockDragHint *drag_hint = nullptr;

	HashMap<int, int> valid_drop_margins;
	int base_slot = EditorDock::DOCK_SLOT_NONE;

	void _tab_rmb_clicked(int p_tab_idx);
	void _tab_clicked();

protected:
	DockContextPopup *dock_context_popup = nullptr;

	void _notification(int p_what);

public:
	enum class TabStyle {
		TEXT_ONLY,
		ICON_ONLY,
		TEXT_AND_ICON,
	};

	int dock_slot = EditorDock::DOCK_SLOT_NONE;
	EditorDock::DockLayout layout = EditorDock::DOCK_LAYOUT_VERTICAL;
	Rect2i grid_rect;

	static String get_config_key(int p_idx) { return "dock_" + itos(p_idx + 1); }

	virtual void dock_added(EditorDock *p_dock) {}
	virtual void dock_removed(EditorDock *p_dock) {}
	virtual void dock_closed(EditorDock *p_dock) {}
	virtual void dock_focused(EditorDock *p_dock, bool p_was_visible) {}
	virtual void update_visibility();
	virtual TabStyle get_tab_style() const;
	virtual bool can_switch_dock() const;
	virtual Rect2 get_floating_dock_rect(EditorDock *p_dock) { return DockTabContainer::get_default_floating_dock_rect(p_dock); }
	virtual Rect2 get_drag_hint_rect() const { return get_global_rect(); }
	virtual bool is_margin_drop_available() const { return true; }

	void add_margin_valid_drop(int p_margin, int p_target_dock_slot);
	int get_margin_drop_slot(int p_margin) const;

	// There is no equivalent load method, because loading needs to handle floating and closing.
	void save_docks_to_config(Ref<ConfigFile> p_layout, const String &p_section);
	virtual void load_selected_tab(int p_idx);

	// This method should only be called by EditorDock.
	void move_dock_index(EditorDock *p_dock, int p_to_index, bool p_set_current);

	void set_dock_context_popup(DockContextPopup *p_popup);
	EditorDock *get_dock(int p_idx) const;
	EditorDock *get_dock_by_name(const String &p_name) const;
	void show_drag_hint();
	EditorDockDragHint *get_drag_hint() const { return drag_hint; }

	void set_base_slot(int p_slot) { base_slot = p_slot; }
	int get_base_slot() const;

	static Rect2 get_default_floating_dock_rect(EditorDock *p_dock);

	DockTabContainer(int p_slot);
};

class SideDockTabContainer : public DockTabContainer {
	GDCLASS(SideDockTabContainer, DockTabContainer);

public:
	virtual Rect2 get_floating_dock_rect(EditorDock *p_dock) override;

	SideDockTabContainer(int p_slot, const Rect2i &p_slot_rect);
};

class BottomSideDockTabContainer : public DockTabContainer {
	GDCLASS(BottomSideDockTabContainer, DockTabContainer);

public:
	virtual Rect2 get_floating_dock_rect(EditorDock *p_dock) override;

	BottomSideDockTabContainer(int p_slot, const Rect2i &p_slot_rect);
};
