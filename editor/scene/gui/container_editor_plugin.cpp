/**************************************************************************/
/*  container_editor_plugin.cpp                                           */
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

#include "container_editor_plugin.h"

#include "core/math/math_funcs.h"
#include "core/object/callable_mp.h"
#include "editor/scene/canvas_item_editor_plugin.h"
#include "editor/themes/editor_scale.h"
#include "scene/gui/aspect_ratio_container.h"
#include "scene/gui/box_container.h"
#include "scene/gui/center_container.h"
#include "scene/gui/flow_container.h"
#include "scene/gui/foldable_container.h"
#include "scene/gui/grid_container.h"
#include "scene/gui/margin_container.h"
#include "scene/gui/panel_container.h"
#include "scene/gui/scroll_container.h"
#include "scene/gui/split_container.h"

ContainerEditorPlugin::ContainerType ContainerEditorPlugin::_get_container_type(Object *p_object) {
	if (Object::cast_to<MarginContainer>(p_object) || Object::cast_to<PanelContainer>(p_object) || Object::cast_to<ScrollContainer>(p_object) || Object::cast_to<FoldableContainer>(p_object)) {
		return CONTAINER_TYPE_CONTENT_RECT;
	}
	if (Object::cast_to<GridContainer>(p_object)) {
		return CONTAINER_TYPE_GRID;
	}
	if (Object::cast_to<AspectRatioContainer>(p_object)) {
		return CONTAINER_TYPE_ASPECT_RATIO;
	}
	if (Object::cast_to<CenterContainer>(p_object)) {
		return CONTAINER_TYPE_CENTER;
	}
	if (Object::cast_to<SplitContainer>(p_object)) {
		return CONTAINER_TYPE_SPLIT;
	}
	if (Object::cast_to<FlowContainer>(p_object)) {
		return CONTAINER_TYPE_FLOW;
	}
	if (Object::cast_to<BoxContainer>(p_object)) {
		return CONTAINER_TYPE_BOX;
	}
	return CONTAINER_TYPE_NONE;
}

Rect2 ContainerEditorPlugin::_get_container_content_rect(Container *p_container) {
	if (const MarginContainer *margin_container = Object::cast_to<MarginContainer>(p_container)) {
		return margin_container->_edit_get_rect().grow_individual(
				-margin_container->get_margin_size(SIDE_LEFT),
				-margin_container->get_margin_size(SIDE_TOP),
				-margin_container->get_margin_size(SIDE_RIGHT),
				-margin_container->get_margin_size(SIDE_BOTTOM));
	}

	if (const PanelContainer *panel_container = Object::cast_to<PanelContainer>(p_container)) {
		Rect2 rect = panel_container->_edit_get_rect();
		if (panel_container->theme_cache.panel_style.is_valid()) {
			rect.position += panel_container->theme_cache.panel_style->get_offset();
			rect.size -= panel_container->theme_cache.panel_style->get_minimum_size();
		}
		return rect;
	}

	if (const ScrollContainer *scroll_container = Object::cast_to<ScrollContainer>(p_container)) {
		return scroll_container->content_rect;
	}

	if (const FoldableContainer *foldable_container = Object::cast_to<FoldableContainer>(p_container)) {
		return foldable_container->content_rect;
	}

	ERR_FAIL_V_MSG(Rect2(Vector2(-1, -1), Vector2(-1, -1)), vformat("Invalid container type %s", p_container->get_class_name()));
}

void ContainerEditorPlugin::edit(Object *p_object) {
	if (container) {
		container->disconnect(SceneStringName(draw), callable_mp(CanvasItemEditor::get_singleton(), &CanvasItemEditor::update_viewport));
		container->disconnect(SceneStringName(sort_children), callable_mp(CanvasItemEditor::get_singleton(), &CanvasItemEditor::update_viewport));
		container->disconnect(SceneStringName(minimum_size_changed), callable_mp(CanvasItemEditor::get_singleton(), &CanvasItemEditor::update_viewport));
	}

	container = Object::cast_to<Container>(p_object);
	type = _get_container_type(p_object);

	if (container) {
		container->connect(SceneStringName(draw), callable_mp(CanvasItemEditor::get_singleton(), &CanvasItemEditor::update_viewport));
		container->connect(SceneStringName(sort_children), callable_mp(CanvasItemEditor::get_singleton(), &CanvasItemEditor::update_viewport));
		// `minimum_size_changed` is required for BoxContainer because it indirectly resorts its children instead of calling queue_resort when vertical is changed.
		container->connect(SceneStringName(minimum_size_changed), callable_mp(CanvasItemEditor::get_singleton(), &CanvasItemEditor::update_viewport));
	}
	CanvasItemEditor::get_singleton()->update_viewport();
}

bool ContainerEditorPlugin::handles(Object *p_object) const {
	return _get_container_type(p_object) != CONTAINER_TYPE_NONE;
}

void ContainerEditorPlugin::forward_canvas_draw_over_viewport(Control *p_viewport_control) {
	if (!container || !container->is_visible_in_tree()) {
		return;
	}

	Transform2D xform = CanvasItemEditor::get_singleton()->get_canvas_transform() * container->get_screen_transform();

	// NOTE: This color is copied from Camera2DEditor::forward_canvas_draw_over_viewport.
	// We may want to unify them somehow in the future.
	Color border_color = Color(1, 1, 0.25, 0.63);

	int border_width = Math::round(1 * EDSCALE);

	Rect2 rect = container->_edit_get_rect();

	switch (type) {
		case CONTAINER_TYPE_NONE:
			break;
		case CONTAINER_TYPE_CONTENT_RECT: {
			Rect2 content_rect = _get_container_content_rect(container);
			if (content_rect == Rect2(Vector2(-1, -1), Vector2(-1, -1))) {
				break;
			}

			Vector2 tl = content_rect.position;
			Vector2 br = content_rect.position + content_rect.size;

			Vector2 rect_tl = rect.position;
			Vector2 rect_br = rect.position + rect.size;

			Vector2 p1, p2;

			if (tl.x != rect_tl.x) {
				// Calculate left margin line.
				p1 = Vector2(tl.x, tl.y);
				p2 = Vector2(tl.x, br.y);
				p_viewport_control->draw_line(xform.xform(p1), xform.xform(p2), border_color, border_width);
			}

			if (tl.y != rect_tl.y) {
				// Calculate top margin line.
				p1 = Vector2(tl.x, tl.y);
				p2 = Vector2(br.x, tl.y);
				p_viewport_control->draw_line(xform.xform(p1), xform.xform(p2), border_color, border_width);
			}

			if (br.x != rect_br.x) {
				// Calculate right margin line.
				p1 = Vector2(br.x, tl.y);
				p2 = Vector2(br.x, br.y);
				p_viewport_control->draw_line(xform.xform(p1), xform.xform(p2), border_color, border_width);
			}

			if (br.y != rect_br.y) {
				// Calculate bottom margin line.
				p1 = Vector2(tl.x, br.y);
				p2 = Vector2(br.x, br.y);
				p_viewport_control->draw_line(xform.xform(p1), xform.xform(p2), border_color, border_width);
			}
		} break;
		case CONTAINER_TYPE_ASPECT_RATIO: {
			AspectRatioContainer *aspect_ratio_container = Object::cast_to<AspectRatioContainer>(container);
			Size2 child_size = Size2(aspect_ratio_container->get_ratio(), 1.0);
			float scale_factor = 1.0;

			switch (aspect_ratio_container->get_stretch_mode()) {
				case AspectRatioContainer::STRETCH_WIDTH_CONTROLS_HEIGHT: {
					scale_factor = rect.size.x / child_size.x;
				} break;
				case AspectRatioContainer::STRETCH_HEIGHT_CONTROLS_WIDTH: {
					scale_factor = rect.size.y / child_size.y;
				} break;
				case AspectRatioContainer::STRETCH_FIT: {
					scale_factor = MIN(rect.size.x / child_size.x, rect.size.y / child_size.y);
				} break;
				case AspectRatioContainer::STRETCH_COVER: {
					scale_factor = MAX(rect.size.x / child_size.x, rect.size.y / child_size.y);
				} break;
			}
			child_size *= scale_factor;

			float align_x = 0.5;
			switch (aspect_ratio_container->get_alignment_horizontal()) {
				case AspectRatioContainer::ALIGNMENT_BEGIN: {
					align_x = 0.0;
				} break;
				case AspectRatioContainer::ALIGNMENT_CENTER: {
					align_x = 0.5;
				} break;
				case AspectRatioContainer::ALIGNMENT_END: {
					align_x = 1.0;
				} break;
			}
			float align_y = 0.5;
			switch (aspect_ratio_container->get_alignment_vertical()) {
				case AspectRatioContainer::ALIGNMENT_BEGIN: {
					align_y = 0.0;
				} break;
				case AspectRatioContainer::ALIGNMENT_CENTER: {
					align_y = 0.5;
				} break;
				case AspectRatioContainer::ALIGNMENT_END: {
					align_y = 1.0;
				} break;
			}
			Vector2 offset = (rect.size - child_size) * Vector2(align_x, align_y);
			Rect2 inner_rect = aspect_ratio_container->is_layout_rtl() ? Rect2(Vector2(rect.size.x - offset.x - child_size.x, offset.y), child_size) : Rect2(offset, child_size);

			p_viewport_control->draw_rect(xform.xform(inner_rect), border_color, false, border_width);
		} break;
		case CONTAINER_TYPE_GRID: {
			GridContainer *grid_container = Object::cast_to<GridContainer>(container);
			double h_half_separation = grid_container->theme_cache.h_separation / 2.0;
			double v_half_separation = grid_container->theme_cache.v_separation / 2.0;
			for (uint32_t cell_index = 0; cell_index < grid_container->cell_sizes.size(); cell_index++) {
				int32_t cell_offset = grid_container->cell_sizes[cell_index];
				bool draw_row_lines = (int)cell_index >= grid_container->get_columns() - 1;
				Vector2 p1, p2;
				if (draw_row_lines) {
					p1 = rect.position + Vector2(0.0, cell_offset - v_half_separation);
					p2 = rect.position + Vector2(rect.size.x, cell_offset - v_half_separation);
				} else {
					p1 = rect.position + Vector2(cell_offset - h_half_separation, 0.0);
					p2 = rect.position + Vector2(cell_offset - h_half_separation, rect.size.y);
				}
				p_viewport_control->draw_line(xform.xform(p1), xform.xform(p2), border_color, border_width);
			}
		} break;
		case CONTAINER_TYPE_CENTER: {
			CenterContainer *center_container = Object::cast_to<CenterContainer>(container);
			Vector2 p1, p2;
			Vector2 pos = center_container->is_using_top_left() ? rect.abs().get_position() : rect.get_center();
			double cross_width = border_width * 5.0;
			p1 = pos + Vector2(-cross_width, 0.0);
			p2 = pos + Vector2(+cross_width, 0.0);
			p_viewport_control->draw_line(xform.xform(p1), xform.xform(p2), border_color, border_width);

			p1 = pos + Vector2(0.0, -cross_width);
			p2 = pos + Vector2(0.0, +cross_width);
			p_viewport_control->draw_line(xform.xform(p1), xform.xform(p2), border_color, border_width);
		} break;
		case CONTAINER_TYPE_SPLIT: {
			SplitContainer *split_container = Object::cast_to<SplitContainer>(container);
			Vector2 p1, p2;
			double half_dragger_width = split_container->_get_separation() / 2.0;
			for (int dragger_offset : split_container->dragger_positions) {
				double centered_dragger_offset = dragger_offset + half_dragger_width;
				if (split_container->is_vertical()) {
					p1 = rect.position + Vector2(0.0, centered_dragger_offset);
					p2 = rect.position + Vector2(rect.size.x, centered_dragger_offset);
				} else {
					p1 = rect.position + Vector2(centered_dragger_offset, 0.0);
					p2 = rect.position + Vector2(centered_dragger_offset, rect.size.y);
				}
				p_viewport_control->draw_line(xform.xform(p1), xform.xform(p2), border_color, border_width);
			}
		} break;
		case CONTAINER_TYPE_FLOW: {
			FlowContainer *flow_container = Object::cast_to<FlowContainer>(container);
			Vector2 p1, p2;
			// Separation along the axis elements overflow across.
			double cross_half_separation = (flow_container->is_vertical() ? flow_container->theme_cache.h_separation : flow_container->theme_cache.v_separation) / 2.0;
			// Separation across the axis elements flow across.
			double half_separation = (flow_container->is_vertical() ? flow_container->theme_cache.v_separation : flow_container->theme_cache.h_separation) / 2.0;
			double last_cross_pos = 0.0;
			const LocalVector<LocalVector<int32_t>> &cell_sizes = flow_container->cell_sizes;
			for (uint32_t cross_index = 0; cross_index < cell_sizes.size(); cross_index++) {
				bool is_last_cross_row = cross_index >= cell_sizes.size() - 1;
				const LocalVector<int32_t> &cross_cell_sizes = cell_sizes[cross_index];
				if (cross_cell_sizes.size() < 2) {
					continue;
				}
				// Subtract the separation because overflow cell size is aligned to the top of the i-th row.
				// `cross_y` is the last item because `cell_sizes` is laid out like [...flow main axis, overflow cross axis].
				// Separation must be doubled to align it to the end of the previous item on the last row.
				double cross_pos = cross_cell_sizes[cross_cell_sizes.size() - 1] - cross_half_separation * (is_last_cross_row ? 2.0 : 1.0);
				for (uint32_t main_index = 0; main_index < cross_cell_sizes.size() - 2; main_index++) {
					double cell_pos = cross_cell_sizes[main_index] - half_separation;
					if (flow_container->is_vertical()) {
						p1 = rect.position + Vector2(last_cross_pos, cell_pos);
						p2 = rect.position + Vector2(cross_pos, cell_pos);
					} else {
						p1 = rect.position + Vector2(cell_pos, last_cross_pos);
						p2 = rect.position + Vector2(cell_pos, cross_pos);
					}
					p_viewport_control->draw_line(xform.xform(p1), xform.xform(p2), border_color, border_width);
				}
				// Omit the last cross separator, all it does is add visual noise.
				if (!is_last_cross_row) {
					if (flow_container->is_vertical()) {
						p1 = rect.position + Vector2(cross_pos, 0.0);
						p2 = rect.position + Vector2(cross_pos, rect.size.y);
					} else {
						p1 = rect.position + Vector2(0.0, cross_pos);
						p2 = rect.position + Vector2(rect.size.x, cross_pos);
					}
					p_viewport_control->draw_line(xform.xform(p1), xform.xform(p2), border_color, border_width);
					last_cross_pos = cross_pos;
				}
			}
		} break;
		case CONTAINER_TYPE_BOX: {
			BoxContainer *box_container = Object::cast_to<BoxContainer>(container);
			double half_separation = box_container->theme_cache.separation / 2.0;
			// Skip the first position index because it'll just be 0.
			for (uint32_t position_index = 1; position_index < box_container->cell_positions.size(); position_index++) {
				Vector2 p1, p2;
				int size = box_container->cell_positions[position_index];
				double cell_pos = size - half_separation;
				if (box_container->is_vertical()) {
					p1 = rect.position + Vector2(0.0, cell_pos);
					p2 = rect.position + Vector2(rect.size.x, cell_pos);
				} else {
					p1 = rect.position + Vector2(cell_pos, 0.0);
					p2 = rect.position + Vector2(cell_pos, rect.size.y);
				}
				p_viewport_control->draw_line(xform.xform(p1), xform.xform(p2), border_color, border_width);
			}
		} break;
	}
}
