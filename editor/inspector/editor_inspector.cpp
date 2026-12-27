/**************************************************************************/
/*  editor_inspector.cpp                                                  */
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

#include "editor_inspector.h"
#include "editor_inspector.compat.inc"

#include "core/input/input.h"
#include "core/io/resource_loader.h"
#include "core/object/callable_mp.h"
#include "core/object/class_db.h"
#include "core/os/keyboard.h"
#include "editor/debugger/editor_debugger_inspector.h"
#include "editor/debugger/editor_debugger_node.h"
#include "editor/doc/doc_tools.h"
#include "editor/docks/inspector_dock.h"
#include "editor/editor_interface.h"
#include "editor/editor_node.h"
#include "editor/editor_string_names.h"
#include "editor/editor_undo_redo_manager.h"
#include "editor/gui/editor_toaster.h"
#include "editor/inspector/add_metadata_dialog.h"
#include "editor/inspector/editor_properties.h"
#include "editor/inspector/editor_property_name_processor.h"
#include "editor/inspector/editor_resource_picker.h"
#include "editor/inspector/multi_node_edit.h"
#include "editor/script/script_editor_plugin.h"
#include "editor/settings/editor_feature_profile.h"
#include "editor/settings/editor_settings.h"
#include "editor/themes/editor_scale.h"
#include "scene/gui/margin_container.h"
#include "scene/gui/separator.h"
#include "scene/gui/spin_box.h"
#include "scene/gui/texture_rect.h"
#include "scene/main/node.h"
#include "scene/main/scene_tree.h"
#include "scene/main/timer.h"
#include "scene/property_utils.h"
#include "scene/resources/packed_scene.h"
#include "scene/resources/style_box_flat.h"
#include "scene/scene_string_names.h"
#include "servers/display/accessibility_server.h"
#include "servers/display/display_server.h"
#include "servers/rendering/rendering_server.h"

void EditorInspectorActionButton::_notification(int p_what) {
	switch (p_what) {
		case NOTIFICATION_THEME_CHANGED: {
			set_button_icon(get_editor_theme_icon(icon_name));
		} break;
	}
}

EditorInspectorActionButton::EditorInspectorActionButton(const String &p_text, const StringName &p_icon_name) {
	icon_name = p_icon_name;
	set_text(p_text);
	set_theme_type_variation(SNAME("InspectorActionButton"));
	set_h_size_flags(SIZE_SHRINK_CENTER);
}

bool EditorInspector::_property_path_matches(const String &p_property_path, const String &p_filter, EditorPropertyNameProcessor::Style p_style) {
	if (p_property_path.containsn(p_filter)) {
		return true;
	}

	const Vector<String> prop_sections = p_property_path.split("/");
	for (int i = 0; i < prop_sections.size(); i++) {
		if (p_filter.is_subsequence_ofn(EditorPropertyNameProcessor::get_singleton()->process_name(prop_sections[i], p_style, p_property_path))) {
			return true;
		}
	}
	return false;
}

bool EditorInspector::_resource_properties_matches(const Ref<Resource> &p_resource, const String &p_filter) {
	String group;
	String group_base;
	String subgroup;
	String subgroup_base;

	Object *object = ObjectDB::get_instance(edited_object_id);

	List<PropertyInfo> plist;
	p_resource->get_property_list(&plist, true);

	// Employ a lighter version of the update_tree() property listing to find a match.
	for (PropertyInfo &p : plist) {
		if (p.usage & PROPERTY_USAGE_SUBGROUP) {
			subgroup = p.name;
			subgroup_base = p.hint_string.get_slicec(',', 0);

			continue;

		} else if (p.usage & PROPERTY_USAGE_GROUP) {
			group = p.name;
			group_base = p.hint_string.get_slicec(',', 0);
			subgroup = "";
			subgroup_base = "";

			continue;

		} else if (p.usage & PROPERTY_USAGE_CATEGORY) {
			group = "";
			group_base = "";
			subgroup = "";
			subgroup_base = "";

			continue;

		} else if (p.name.begins_with("metadata/_") || !(p.usage & PROPERTY_USAGE_EDITOR) || _is_property_disabled_by_feature_profile(p.name) ||
				(p_filter.is_empty() && restrict_to_basic && !(p.usage & PROPERTY_USAGE_EDITOR_BASIC_SETTING))) {
			// Ignore properties that are not supposed to be in the inspector.
			continue;
		}

		if (p.usage & PROPERTY_USAGE_HIGH_END_GFX && RS::get_singleton()->is_low_end()) {
			// Do not show this property in low end gfx.
			continue;
		}

		if (p.name == "script") {
			// The script is always hidden in sub inspectors.
			continue;
		}

		if (p.name.begins_with("metadata/") && bool(object->call(SNAME("_hide_metadata_from_inspector")))) {
			// Hide metadata from inspector if required.
			continue;
		}

		String path = p.name;

		// Check if we exit or not a subgroup. If there is a prefix, remove it from the property label string.
		if (!subgroup.is_empty() && !subgroup_base.is_empty()) {
			if (path.begins_with(subgroup_base)) {
				path = path.trim_prefix(subgroup_base);
			} else if (subgroup_base.begins_with(path)) {
				// Keep it, this is used pretty often.
			} else {
				subgroup = ""; // The prefix changed, we are no longer in the subgroup.
			}
		}

		// Check if we exit or not a group. If there is a prefix, remove it from the property label string.
		if (!group.is_empty() && !group_base.is_empty() && subgroup.is_empty()) {
			if (path.begins_with(group_base)) {
				path = path.trim_prefix(group_base);
			} else if (group_base.begins_with(path)) {
				// Keep it, this is used pretty often.
			} else {
				group = ""; // The prefix changed, we are no longer in the group.
				subgroup = "";
			}
		}

		// Add the group and subgroup to the path.
		if (!subgroup.is_empty()) {
			path = subgroup + "/" + path;
		}
		if (!group.is_empty()) {
			path = group + "/" + path;
		}

		// Get the property label's string.
		String name_override = (path.contains_char('/')) ? path.substr(path.rfind_char('/') + 1) : path;
		const int dot = name_override.find_char('.');
		if (dot != -1) {
			name_override = name_override.substr(0, dot);
		}

		// Remove the property from the path.
		int idx = path.rfind_char('/');
		if (idx > -1) {
			path = path.left(idx);
		} else {
			path = "";
		}

		// Check if the property matches the filter.
		const String property_path = (path.is_empty() ? "" : path + "/") + name_override;
		if (_property_path_matches(property_path, p_filter, property_name_style)) {
			return true;
		}

		// Check if the sub-resource has any properties that match the filter.
		if (p.hint && p.hint == PROPERTY_HINT_RESOURCE_TYPE) {
			Ref<Resource> res = p_resource->get(p.name);
			if (res.is_valid() && _resource_properties_matches(res, p_filter)) {
				return true;
			}
		}
	}

	return false;
}

String EditorProperty::get_tooltip_string(const String &p_string) const {
	// Trim to 100 characters to prevent the tooltip from being too long.
	constexpr int TOOLTIP_MAX_LENGTH = 100;
	return p_string.left(TOOLTIP_MAX_LENGTH).strip_edges() + String((p_string.length() > TOOLTIP_MAX_LENGTH) ? "..." : "");
}

Size2 EditorProperty::get_minimum_size() const {
	if (theme_cache.font.is_null()) {
		// Too early.
		return Vector2();
	}

	Size2 ms;
	for (int i = 0; i < get_child_count(); i++) {
		Control *c = as_sortable_control(get_child(i));
		if (!c) {
			continue;
		}
		if (c == bottom_editor) {
			continue;
		}
		if (c == left_container) {
			continue;
		}
		if (c == right_container) {
			continue;
		}

		Size2 minsize = c->get_combined_minimum_size();
		ms = ms.max(minsize);
	}

	bool label_empty = label.is_empty();
	if (!label_empty) {
		// Add an extra 1, since text clipping is off if the width is 0 or less.
		ms.width += theme_cache.font_offset + theme_cache.horizontal_separation + 1;
	}

	int padding_sep = theme_cache.padding + theme_cache.horizontal_separation;

	// Always take the revert button into account, since values are changed constantly
	// and we don't want to update the min width every time this happens.
	if (!is_read_only()) {
		ms.width += theme_cache.revert_icon->get_width() + padding_sep;
	}

	if (pinned) {
		ms.width += theme_cache.pin_icon->get_width() + padding_sep;
	}

	if (keying) {
		ms.width += theme_cache.key_icon->get_width() + padding_sep;
	}

	if (deletable) {
		ms.width += theme_cache.delete_icon->get_width() + padding_sep;
	}

	if (checkable) {
		ms.width += theme_cache.checked_icon->get_width() + padding_sep;
	}

	Size2 ls = left_container->get_combined_minimum_size();
	ms.width += ls.x;
	ms.height = MAX(ms.height, ls.y);

	Size2 rs = right_container->get_combined_minimum_size();
	ms.width += rs.x;
	ms.height = MAX(ms.height, rs.y);

	if (bottom_editor != nullptr && bottom_editor->is_visible()) {
		// If the label area is empty, leave the height alone before calculating the bottom editor.
		if (ms.height > 0 || !label_empty) {
			ms.height = MAX(ms.height, theme_cache.inspector_property_height);
		}

		ms.height += label_empty ? 0 : _get_v_separation();
		Size2 bems = bottom_editor->get_combined_minimum_size();
		ms.height += bems.height;
		ms.width = MAX(ms.width, bems.width);
	}

	ms.height = MAX(ms.height, theme_cache.inspector_property_height);

	return ms;
}

String EditorProperty::get_property_warning(Object *p_object, const StringName &p_property) {
	Callable::CallError err;

	const Variant v = p_property;
	const Variant *argptrs[1] = { &v };

	const String warning = p_object->callp(SNAME("_get_property_warning"), argptrs, 1, err);
	if (err.error == Callable::CallError::CALL_OK) {
		return warning;
	}
	return String();
}

void EditorProperty::emit_changed(const StringName &p_property, const Variant &p_value, const StringName &p_field, bool p_changing) {
	Variant args[4] = { p_property, p_value, p_field, p_changing };
	const Variant *argptrs[4] = { &args[0], &args[1], &args[2], &args[3] };

	cache[p_property] = p_value;
	emit_signalp(SNAME("property_changed"), (const Variant **)argptrs, 4);
}

void EditorProperty::_notification(int p_what) {
	switch (p_what) {
		case NOTIFICATION_THEME_CHANGED: {
			EditorInspector::initialize_property_theme(theme_cache, this);
		} break;

		case NOTIFICATION_ACCESSIBILITY_UPDATE: {
			RID ae = get_accessibility_element();
			ERR_FAIL_COND(ae.is_null());

			AccessibilityServer::get_singleton()->update_set_role(ae, AccessibilityServerEnums::AccessibilityRole::ROLE_BUTTON);

			bool use_help_bit = EDITOR_GET("interface/accessibility/property_descriptions");
			String tooltip = get_tooltip_text();
			if (use_help_bit && !tooltip.is_empty()) {
				if (has_doc_tooltip) {
					String symbol = tooltip;
					String prologue;
					const EditorInspector *inspector = get_parent_inspector();
					if (inspector) {
						const String custom_description = inspector->get_custom_property_description(tooltip);
						if (!custom_description.is_empty()) {
							if (!prologue.is_empty()) {
								prologue += '\n';
							}
							prologue += custom_description;
						}
					}
					AccessibilityServer::get_singleton()->update_set_description(ae, EditorHelpBit::get_as_plain_text(symbol, prologue));
				} else {
					AccessibilityServer::get_singleton()->update_set_description(ae, tooltip);
				}
			}

			AccessibilityServer::get_singleton()->update_set_name(ae, vformat(TTR("Property: %s"), label));

			AccessibilityServer::get_singleton()->update_set_popup_type(ae, AccessibilityServerEnums::AccessibilityPopupType::POPUP_MENU);
			AccessibilityServer::get_singleton()->update_add_action(ae, AccessibilityServerEnums::AccessibilityAction::ACTION_SHOW_CONTEXT_MENU, callable_mp(this, &EditorProperty::_accessibility_action_menu));
			AccessibilityServer::get_singleton()->update_add_action(ae, AccessibilityServerEnums::AccessibilityAction::ACTION_CLICK, callable_mp(this, &EditorProperty::_accessibility_action_click));

			AccessibilityServer::get_singleton()->update_set_flag(ae, AccessibilityServerEnums::AccessibilityFlags::FLAG_READONLY, read_only);
			if (checkable) {
				AccessibilityServer::get_singleton()->update_set_checked(ae, checked);
			}
		} break;

		case NOTIFICATION_SORT_CHILDREN: {
			Size2 size = get_size();
			Rect2 rect;
			Rect2 bottom_rect;

			right_child_rect = Rect2();
			bottom_child_rect = Rect2();

			Size2 left_container_ms = left_container->get_combined_minimum_size();
			Size2 right_container_ms = right_container->get_combined_minimum_size();

			{
				int child_room = size.width * (1.0 - split_ratio) - name_fixed_size;
				int separation = theme_cache.horizontal_separation;
				int height = theme_cache.inspector_property_height;
				int half_padding = theme_cache.padding / 2;
				real_t minw = 0;
				bool no_children = true;

				// Compute the room needed.
				for (int i = 0; i < get_child_count(); i++) {
					Control *c = as_sortable_control(get_child(i));
					if (!c) {
						continue;
					}
					if (c == bottom_editor) {
						continue;
					}

					Size2 minsize;
					if (c != left_container && c != right_container) {
						minsize = c->get_combined_minimum_size();
						minw = MAX(minw, minsize.width);
						child_room = MAX(child_room, minw);
						no_children = false;
					} else {
						minsize = c == left_container ? left_container_ms : right_container_ms;
					}

					height = MAX(height, minsize.height);
				}

				if (no_children) {
					text_size = size.width;
					rect = Rect2(size.width - 1, 0, 1, height);
				} else if (!draw_label) {
					text_size = 0;
					rect = Rect2(1, 0, size.width - 1, height);
				} else {
					text_size = MAX(0, size.width - (child_room + separation));
					if (is_layout_rtl()) {
						rect = Rect2(1, 0, child_room, height);
					} else {
						rect = Rect2(size.width - child_room, 0, child_room, height);
					}
				}

				rect.size.width -= right_container_ms.width;
				if (is_layout_rtl()) {
					rect.position.x += right_container_ms.width;
				}

				if (bottom_editor) {
					int v_offset = label.is_empty() ? 0 : _get_v_separation();
					bottom_rect.size = Size2(size.width, bottom_editor->get_combined_minimum_size().height);

					// If the label area is empty, don't take it into account for the bottom editor position.
					if (!no_children || !label.is_empty() || left_container->get_child_count() > 0 || right_container->get_child_count() > 0) {
						bottom_rect.position = Point2(0, rect.size.height + v_offset);
					}
				}

				if (keying) {
					Ref<Texture2D> key;

					if (use_keying_next()) {
						key = theme_cache.key_next_icon;
					} else {
						key = theme_cache.key_icon;
					}

					rect.size.x -= key->get_width() + half_padding + theme_cache.horizontal_separation;
					if (is_layout_rtl()) {
						rect.position.x += key->get_width() + half_padding + theme_cache.horizontal_separation;
					}

					if (no_children) {
						// Use full padding to avoid overlapping with the revert button.
						text_size -= key->get_width() + half_padding * (2 * EDSCALE) + separation;
					}
				}

				if (deletable) {
					rect.size.x -= theme_cache.delete_icon->get_width() + half_padding + theme_cache.horizontal_separation;

					if (is_layout_rtl()) {
						rect.position.x += theme_cache.delete_icon->get_width() + half_padding + theme_cache.horizontal_separation;
					}

					if (no_children) {
						text_size -= theme_cache.delete_icon->get_width() + half_padding + separation;
					}
				}

				// Account for the space needed on the outer side
				// when any of the icons are visible.
				if (keying || deletable) {
					rect.size.x -= separation;

					if (is_layout_rtl()) {
						rect.position.x += separation;
					}
				}

				// Guarantee that the minimum width
				// of the properties are respected.
				real_t diff = rect.size.x - minw;
				if (diff < 0) {
					text_size += diff;

					rect.size.x = minw;
					if (!is_layout_rtl()) {
						rect.position.x += diff;
					}
				}

				// Respect the left container's minimum width.
				if (is_layout_rtl()) {
					real_t current_left_container_size = size.x - (rect.position.x + rect.size.x);
					if (current_left_container_size < left_container_ms.width) {
						rect.size.x -= left_container_ms.width - current_left_container_size;
					}
				} else if (rect.position.x < left_container_ms.width) {
					diff = left_container_ms.width - rect.position.x;
					rect.position.x += diff;
					rect.size.width -= diff;
				}
			}

			// Set the children's positions.
			for (int i = 0; i < get_child_count(); i++) {
				Control *c = as_sortable_control(get_child(i));
				if (!c) {
					continue;
				}
				if (c == bottom_editor) {
					continue;
				}
				if (c == left_container) {
					continue;
				}
				if (c == right_container) {
					continue;
				}

				fit_child_in_rect(c, rect);
				right_child_rect = rect;
			}

			if (bottom_editor) {
				fit_child_in_rect(bottom_editor, bottom_rect);
				bottom_child_rect = bottom_rect;
			}

			Size2 rs = right_container_ms;
			rs.y = MAX(rs.y, rect.size.y);
			if (is_layout_rtl()) {
				fit_child_in_rect(right_container, Rect2(0, 0, rs.width, rs.y));
			} else {
				fit_child_in_rect(right_container, Rect2(size.width - rs.width, 0, rs.width, rs.y));
			}

			Size2 ls = left_container_ms;
			real_t right_size = rect.size.x + rs.x;
			ls.y = MAX(ls.y, rect.size.y);
			if (is_layout_rtl()) {
				fit_child_in_rect(left_container, Rect2(right_size, 0, size.x - right_size, ls.y));
			} else {
				fit_child_in_rect(left_container, Rect2(0, 0, size.x - right_size, ls.y));
			}

			queue_redraw(); // Need to redraw the text.
		} break;

		case NOTIFICATION_DRAW: {
			Ref<Font> font = theme_cache.font;
			int font_size = theme_cache.font_size;
			bool rtl = is_layout_rtl();

			Size2 size = get_size();
			if (bottom_editor) {
				size.height = bottom_editor->get_offset(SIDE_TOP) - _get_v_separation();
			} else if (label_reference) {
				size.height = label_reference->get_size().height;
			}
			size.height = MAX(size.height, left_container->get_size().height);

			// Only draw the label if it's not empty.
			if (label.is_empty()) {
				size.height = 0;
			} else if (sub_inspector_color_level >= 0 && theme_cache.sub_inspector_background[sub_inspector_color_level].is_valid()) {
				draw_style_box(theme_cache.sub_inspector_background[sub_inspector_color_level], Rect2(Vector2(), size));
			} else {
				draw_style_box(selected ? theme_cache.background_selected : theme_cache.background, Rect2(Vector2(), size));
			}

			// HACK: only subproperties have their split_ratio set to 0.0.
			bool sub_property = Math::is_zero_approx(get_name_split_ratio());
			Ref<StyleBox> style = theme_cache.child_background;
			// Only parent properties style.
			if (is_read_only() && !sub_property) {
				style = theme_cache.read_only_child_background;
			}

			if (draw_top_bg && right_child_rect != Rect2() && draw_background) {
				draw_style_box(style, right_child_rect);
			}
			if (bottom_child_rect != Rect2() && draw_background) {
				draw_style_box(style, bottom_child_rect);
			}

			Color color;
			if (draw_warning || draw_prop_warning) {
				color = is_read_only() ? theme_cache.readonly_warning_color : theme_cache.warning_color;
			} else if (is_deprecated || is_read_only()) {
				color = (sub_inspector_color_level >= 0) ? theme_cache.sub_inspector_property_color : theme_cache.readonly_property_color;
			} else {
				color = (sub_inspector_color_level >= 0) ? theme_cache.sub_inspector_property_color : theme_cache.property_color;
			}
			if (label.contains_char('.')) {
				// FIXME: Move this to the project settings editor, as this is only used
				// for project settings feature tag overrides.
				color.a = 0.5;
			}

			int ofs = theme_cache.font_offset;
			int text_limit = text_size - ofs;
			int padding = theme_cache.padding;
			int half_padding = theme_cache.padding / 2;

			int left_ofs = left_container->get_combined_minimum_size().x;
			ofs += left_ofs;
			text_limit -= left_ofs;

			if (checkable) {
				Ref<Texture2D> checkbox;
				if (checked) {
					checkbox = theme_cache.checked_icon;
				} else {
					checkbox = theme_cache.unchecked_icon;
				}

				check_rect = Rect2(ofs, 0, checkbox->get_width() + padding, size.height);

				Point2 rtl_pos;
				if (rtl) {
					rtl_pos = Point2(size.width - check_rect.position.x - (checkbox->get_width() + padding + EDSCALE), check_rect.position.y);
				}

				Color color2(1, 1, 1);
				if (check_hover) {
					color2.r *= 1.2;
					color2.g *= 1.2;
					color2.b *= 1.2;

					if (rtl) {
						draw_style_box(theme_cache.hover, Rect2(rtl_pos, check_rect.size));
					} else {
						draw_style_box(theme_cache.hover, check_rect);
					}
				}

				Point2 icon_ofs = (Point2(padding, size.height - checkbox->get_height()) / 2).round();
				if (rtl) {
					draw_texture(checkbox, rtl_pos + icon_ofs, color2);
				} else {
					draw_texture(checkbox, check_rect.position + icon_ofs, color2);
				}

				int check_ofs = checkbox->get_width() + padding + theme_cache.horizontal_separation;
				ofs += check_ofs;
				text_limit -= check_ofs;
			} else {
				check_rect = Rect2();
			}

			if (can_revert && !is_read_only()) {
				const Ref<Texture2D> &reload_icon = theme_cache.revert_icon;
				int rectw = reload_icon->get_width() + half_padding + theme_cache.horizontal_separation;
				text_limit -= rectw;
				revert_rect = Rect2(ofs + text_limit, 0, rectw, size.height);

				Point2 rtl_pos;
				if (rtl) {
					rtl_pos = Point2(size.width - revert_rect.position.x - rectw, revert_rect.position.y);
				}

				Color color2(1, 1, 1);
				if (revert_hover) {
					color2.r *= 1.2;
					color2.g *= 1.2;
					color2.b *= 1.2;

					if (rtl) {
						draw_style_box(theme_cache.hover, Rect2(rtl_pos, revert_rect.size));
					} else {
						draw_style_box(theme_cache.hover, revert_rect);
					}
				}

				Point2 icon_ofs = (Point2(padding, size.height - reload_icon->get_height()) / 2).round();
				if (rtl) {
					draw_texture(reload_icon, rtl_pos + icon_ofs, color2);
				} else {
					draw_texture(reload_icon, revert_rect.position + icon_ofs, color2);
				}

				text_limit -= half_padding;
			} else {
				revert_rect = Rect2();
			}

			if (!pin_hidden && pinned) {
				const Ref<Texture2D> &pinned_icon = theme_cache.pin_icon;
				int margin_w = theme_cache.horizontal_separation;
				int total_icon_w = margin_w + pinned_icon->get_width();
				int text_w = font->get_string_size(label, rtl ? HORIZONTAL_ALIGNMENT_RIGHT : HORIZONTAL_ALIGNMENT_LEFT, text_limit - total_icon_w, font_size).x;
				int y = (size.height - pinned_icon->get_height()) / 2;
				if (rtl) {
					draw_texture(pinned_icon, Vector2(size.width - ofs - text_w - total_icon_w, y), color);
				} else {
					draw_texture(pinned_icon, Vector2(ofs + text_w + margin_w, y), color);
				}
				text_limit -= total_icon_w;
			}

			int v_ofs = (size.height - font->get_height(font_size)) / 2;
			if (rtl) {
				draw_string(font, Point2(size.width - ofs - text_limit, v_ofs + font->get_ascent(font_size)), label, HORIZONTAL_ALIGNMENT_RIGHT, text_limit, font_size, color);
			} else {
				draw_string(font, Point2(ofs, v_ofs + font->get_ascent(font_size)), label, HORIZONTAL_ALIGNMENT_LEFT, text_limit, font_size, color);
			}

			ofs = size.width;
			ofs -= right_container->get_minimum_size().x;

			if (keying) {
				Ref<Texture2D> key;

				if (use_keying_next()) {
					key = theme_cache.key_next_icon;
				} else {
					key = theme_cache.key_icon;
				}

				ofs -= key->get_width() + half_padding + theme_cache.horizontal_separation;
				keying_rect = Rect2(ofs, 0, key->get_width() + padding, size.height);

				Point2 rtl_pos;
				if (rtl) {
					rtl_pos = Point2(size.width - keying_rect.position.x - (key->get_width() + padding), keying_rect.position.y);
				}

				Color color2(1, 1, 1);
				if (keying_hover) {
					color2.r *= 1.2;
					color2.g *= 1.2;
					color2.b *= 1.2;

					if (rtl) {
						draw_style_box(theme_cache.hover, Rect2(rtl_pos, keying_rect.size));
					} else {
						draw_style_box(theme_cache.hover, keying_rect);
					}
				}

				Point2 icon_ofs = (Point2(padding, size.height - key->get_height()) / 2).round();
				if (rtl) {
					draw_texture(key, rtl_pos + icon_ofs, color2);
				} else {
					draw_texture(key, keying_rect.position + icon_ofs, color2);
				}

			} else {
				keying_rect = Rect2();
			}

			if (deletable) {
				const Ref<Texture2D> &close = theme_cache.delete_icon;

				ofs -= close->get_width() + half_padding + theme_cache.horizontal_separation;
				delete_rect = Rect2(ofs, 0, close->get_width() + padding, size.height);

				Point2 rtl_pos;
				if (rtl) {
					rtl_pos = Point2(size.width - delete_rect.position.x - (close->get_width() + padding), delete_rect.position.y);
				}

				Color color2(1, 1, 1);
				if (delete_hover) {
					color2.r *= 1.2;
					color2.g *= 1.2;
					color2.b *= 1.2;

					if (rtl) {
						draw_style_box(theme_cache.hover, Rect2(rtl_pos, delete_rect.size));
					} else {
						draw_style_box(theme_cache.hover, delete_rect);
					}
				}

				Point2 icon_ofs = (Point2(padding, size.height - close->get_height()) / 2).round();
				if (rtl) {
					draw_texture(close, rtl_pos + icon_ofs, color2);
				} else {
					draw_texture(close, delete_rect.position + icon_ofs, color2);
				}
			} else {
				delete_rect = Rect2();
			}
		} break;

		case NOTIFICATION_ENTER_TREE: {
			EditorInspector *inspector = get_parent_inspector();
			if (inspector) {
				inspector = inspector->get_root_inspector();
			}
			set_shortcut_context(inspector);

			if (has_borders) {
				get_parent()->connect(SceneStringName(theme_changed), callable_mp(this, &EditorProperty::_update_property_bg));
				_update_property_bg();
			}

			Node *parent = get_parent();
			Node *prev_parent = nullptr;
			while (parent && parent != inspector) {
				if (prev_parent && parent->get_meta(SNAME("_has_categories"), false).operator bool()) {
					for (int i = prev_parent->get_index() - 1; i >= 0; i--) {
						EditorInspectorCategory *category = Object::cast_to<EditorInspectorCategory>(parent->get_child(i));
						if (category) {
							category->register_property(this);
							break;
						}
					}
					break;
				}

				EditorInspectorSection *section = Object::cast_to<EditorInspectorSection>(parent);
				if (section) {
					section->register_property(this);
				}
				prev_parent = parent;
				parent = parent->get_parent();
			}
		} break;

		case NOTIFICATION_EXIT_TREE: {
			if (has_borders) {
				get_parent()->disconnect(SceneStringName(theme_changed), callable_mp(this, &EditorProperty::_update_property_bg));
			}
		} break;

		case NOTIFICATION_MOUSE_EXIT_SELF:
		case NOTIFICATION_MOUSE_EXIT: {
			if (keying_hover || revert_hover || check_hover || delete_hover) {
				keying_hover = false;
				revert_hover = false;
				check_hover = false;
				delete_hover = false;
				queue_redraw();
			}
		} break;
	}
}

void EditorProperty::set_label(const String &p_label) {
	label = p_label;
	queue_redraw();
}

String EditorProperty::get_label() const {
	return label;
}

Object *EditorProperty::get_edited_object() {
	return object;
}

StringName EditorProperty::get_edited_property() const {
	return property;
}

Variant EditorProperty::get_edited_property_display_value() const {
	ERR_FAIL_NULL_V(object, Variant());

	Control *control = Object::cast_to<Control>(object);
	if (!control) {
		MultiNodeEdit *multi = Object::cast_to<MultiNodeEdit>(object);
		if (multi) {
			Node *root = EditorNode::get_singleton()->get_edited_scene();
			NodePath np = multi->get_node(0);
			control = Object::cast_to<Control>(root->get_node_or_null(np));
		}
	}

	// If checked but it's empty, it means that the set value has just been undone, and should show the default value as well.
	if (control && checkable && (!checked || get_edited_property_value() == Variant()) && String(property).begins_with("theme_override_")) {
		return control->get_used_theme_item(property);
	} else {
		return get_edited_property_value();
	}
}

EditorInspector *EditorProperty::get_parent_inspector() const {
	Node *parent = get_parent();
	while (parent) {
		EditorInspector *ei = Object::cast_to<EditorInspector>(parent);
		if (ei) {
			return ei;
		}
		parent = parent->get_parent();
	}
	return nullptr;
}

void EditorProperty::set_doc_path(const String &p_doc_path) {
	doc_path = p_doc_path;
}

void EditorProperty::set_internal(bool p_internal) {
	internal = p_internal;
}

void EditorProperty::make_passthrough(bool p_passthrough) {
	set_mouse_behavior_recursive(p_passthrough ? MOUSE_BEHAVIOR_DISABLED : MOUSE_BEHAVIOR_INHERITED);
}

void EditorProperty::update_property() {
	GDVIRTUAL_CALL(_update_property);
}

void EditorProperty::update_properties_recursive() {
}

void EditorProperty::_set_read_only(bool p_read_only) {
}

void EditorProperty::set_read_only(bool p_read_only) {
	read_only = p_read_only;
	if (GDVIRTUAL_CALL(_set_read_only, p_read_only)) {
		return;
	}
	_set_read_only(p_read_only);
}

bool EditorProperty::is_read_only() const {
	return read_only;
}

Variant EditorPropertyRevert::get_property_revert_value(Object *p_object, const StringName &p_property, bool *r_is_valid) {
	if (p_object->property_can_revert(p_property)) {
		if (r_is_valid) {
			*r_is_valid = true;
		}
		return p_object->property_get_revert(p_property);
	}

	return PropertyUtils::get_property_default_value(p_object, p_property, r_is_valid);
}

bool EditorPropertyRevert::can_property_revert(Object *p_object, const StringName &p_property, const Variant *p_custom_current_value) {
	bool is_valid_revert = false;
	Variant revert_value = EditorPropertyRevert::get_property_revert_value(p_object, p_property, &is_valid_revert);
	if (!is_valid_revert) {
		return false;
	}
	Variant current_value = p_custom_current_value ? *p_custom_current_value : p_object->get(p_property);
	return PropertyUtils::is_property_value_different(p_object, current_value, revert_value);
}

StringName EditorProperty::_get_revert_property() const {
	return property;
}

void EditorProperty::_update_property_bg() {
	// This function is to be called on EditorPropertyResource, EditorPropertyArray, and EditorPropertyDictionary.
	// Behavior is undetermined on any other EditorProperty.
	if (!is_inside_tree()) {
		return;
	}

	if (bottom_editor) {
		ColorationMode nested_color_mode = (ColorationMode)(int)EDITOR_GET("interface/inspector/nested_color_mode");
		bool delimitate_all_container_and_resources = EDITOR_GET("interface/inspector/delimitate_all_container_and_resources");

		sub_inspector_color_level = 0;
		if (is_colored(nested_color_mode)) {
			Node *n = this;
			while (n) {
				EditorProperty *ep = Object::cast_to<EditorProperty>(n);
				if (ep && ep->is_colored(nested_color_mode)) {
					sub_inspector_color_level++;
					if (sub_inspector_color_level == 16) {
						break;
					}
				}
				n = n->get_parent();
			}
		}
		add_theme_style_override(SNAME("DictionaryAddItem"), get_theme_stylebox("DictionaryAddItem" + itos(sub_inspector_color_level), EditorStringName(EditorStyles)));
		if (delimitate_all_container_and_resources || is_colored(nested_color_mode)) {
			bottom_editor->add_theme_style_override(SceneStringName(panel), get_theme_stylebox("sub_inspector_bg" + itos(sub_inspector_color_level), EditorStringName(EditorStyles)));
		} else {
			bottom_editor->add_theme_style_override(SceneStringName(panel), get_theme_stylebox("sub_inspector_bg_no_border", EditorStringName(EditorStyles)));
			sub_inspector_color_level = -1;
		}
	} else {
		sub_inspector_color_level = -1;
	}
	queue_redraw();
}

void EditorProperty::update_editor_property_status() {
	if (property == StringName()) {
		return; //no property, so nothing to do
	}

	bool new_pinned = false;
	if (can_pin) {
		Node *node = Object::cast_to<Node>(object);
		CRASH_COND(!node);
		new_pinned = node->is_property_pinned(property);
	}

	bool new_warning = object->call(SNAME("_get_property_warning")).operator bool();

	// Check if the property is deprecated.
	if (!new_warning && !doc_path.is_empty()) {
		EditorInspector *inspector = get_parent_inspector();
		if (inspector) {
			const String classname = doc_path.get_slicec(':', 1);
			const String propname = doc_path.get_slicec(':', 2);
			DocData::ClassDoc *cd = EditorHelp::get_doc(classname);
			if (cd) {
				for (const DocData::PropertyDoc &prop : cd->properties) {
					if (prop.name == propname) {
						is_deprecated = prop.is_deprecated;
						break;
					}
				}
			}
		}
	}

	Variant current = object->get(_get_revert_property());
	bool new_can_revert = EditorPropertyRevert::can_property_revert(object, property, &current) && !is_read_only();

	bool new_checked = checked;
	if (checkable) { // for properties like theme overrides.
		bool valid = false;
		Variant value = object->get(property, &valid);
		if (valid) {
			new_checked = value.get_type() != Variant::NIL;
		}
	}

	if (new_can_revert != can_revert || new_pinned != pinned || new_checked != checked || new_warning != draw_prop_warning) {
		if (new_can_revert != can_revert) {
			emit_signal(SNAME("property_can_revert_changed"), property, new_can_revert);
		}
		draw_prop_warning = new_warning;
		can_revert = new_can_revert;
		pinned = new_pinned;
		checked = new_checked;
		queue_redraw();
	}
}

bool EditorProperty::use_keying_next() const {
	List<PropertyInfo> plist;
	object->get_property_list(&plist, true);

	for (const PropertyInfo &p : plist) {
		if (p.name == property) {
			return (p.usage & PROPERTY_USAGE_KEYING_INCREMENTS);
		}
	}

	return false;
}

void EditorProperty::set_draw_label(bool p_draw_label) {
	draw_label = p_draw_label;
	queue_redraw();
	queue_sort();
}

bool EditorProperty::is_draw_label() const {
	return draw_label;
}

void EditorProperty::set_draw_background(bool p_draw_background) {
	draw_background = p_draw_background;
	queue_redraw();
}

bool EditorProperty::is_draw_background() const {
	return draw_background;
}

void EditorProperty::set_checkable(bool p_checkable) {
	checkable = p_checkable;
	queue_redraw();
	queue_sort();
}

bool EditorProperty::is_checkable() const {
	return checkable;
}

void EditorProperty::set_checked(bool p_checked) {
	checked = p_checked;
	queue_redraw();
}

bool EditorProperty::is_checked() const {
	return checked;
}

void EditorProperty::set_draw_warning(bool p_draw_warning) {
	draw_warning = p_draw_warning;
	queue_redraw();
}

void EditorProperty::set_keying(bool p_keying) {
	keying = p_keying;
	queue_redraw();
	queue_sort();
}

void EditorProperty::set_deletable(bool p_deletable) {
	deletable = p_deletable;
	queue_redraw();
	queue_sort();
}

bool EditorProperty::is_deletable() const {
	return deletable;
}

bool EditorProperty::is_keying() const {
	return keying;
}

bool EditorProperty::is_draw_warning() const {
	return draw_warning;
}

void EditorProperty::_focusable_focused(int p_index) {
	if (!selectable) {
		return;
	}
	bool already_selected = selected;
	selected = true;
	selected_focusable = p_index;
	queue_redraw();
	if (!already_selected && selected) {
		emit_signal(SNAME("selected"), property, selected_focusable);
	}
}

Dictionary EditorProperty::_get_context_data() {
	EditorContextMenuPlugin::OptionsData context_data;
	context_data["property"] = this;
	context_data["object"] = get_edited_object();
	context_data["property_name"] = get_edited_property();
	return context_data;
}

void EditorProperty::add_focusable(Control *p_control) {
	p_control->connect(SceneStringName(focus_entered), callable_mp(this, &EditorProperty::_focusable_focused).bind(focusables.size()));
	focusables.push_back(p_control);
}

void EditorProperty::grab_focus(int p_focusable) {
	if (focusables.is_empty()) {
		return;
	}

	if (p_focusable >= 0) {
		ERR_FAIL_INDEX(p_focusable, focusables.size());
		focusables[p_focusable]->grab_focus(true);
	} else {
		focusables[0]->grab_focus(true);
	}
}

void EditorProperty::select(int p_focusable) {
	bool already_selected = selected;
	if (!selectable) {
		return;
	}

	if (p_focusable >= 0) {
		ERR_FAIL_INDEX(p_focusable, focusables.size());
		focusables[p_focusable]->grab_focus(true);
	} else {
		selected = true;
		queue_redraw();
	}

	if (!already_selected && selected) {
		emit_signal(SNAME("selected"), property, selected_focusable);
	}
}

void EditorProperty::deselect() {
	selected = false;
	selected_focusable = -1;
	queue_redraw();
}

bool EditorProperty::is_selected() const {
	return selected;
}

void EditorProperty::add_inline_control(Control *p_control, InlineControlSide p_side) {
	Node *parent = p_control->get_parent();
	if (parent != nullptr) {
		parent->remove_child(p_control);
	}
	if (p_side == INLINE_CONTROL_LEFT) {
		left_container->add_child(p_control);
	} else {
		right_container->add_child(p_control);
	}
}

void EditorProperty::set_label_overlayed(bool p_overlay) {
	label_overlayed = p_overlay;
}

void EditorProperty::gui_input(const Ref<InputEvent> &p_event) {
	ERR_FAIL_COND(p_event.is_null());

	if (property == StringName()) {
		return;
	}

	Ref<InputEventMouse> me = p_event;

	if (me.is_valid()) {
		Vector2 mpos = me->get_position();
		if (bottom_child_rect.has_point(mpos)) {
			return; // Makes child EditorProperties behave like sibling nodes when handling mouse events.
		}
		if (is_layout_rtl()) {
			mpos.x = get_size().x - mpos.x;
		}
		bool button_left = me->get_button_mask().has_flag(MouseButtonMask::LEFT);

		bool new_keying_hover = keying_rect.has_point(mpos) && !button_left;
		if (new_keying_hover != keying_hover) {
			keying_hover = new_keying_hover;
			queue_redraw();
		}

		bool new_delete_hover = delete_rect.has_point(mpos) && !button_left;
		if (new_delete_hover != delete_hover) {
			delete_hover = new_delete_hover;
			queue_redraw();
		}

		bool new_revert_hover = revert_rect.has_point(mpos) && !button_left;
		if (new_revert_hover != revert_hover) {
			revert_hover = new_revert_hover;
			queue_redraw();
		}

		bool new_check_hover = check_rect.has_point(mpos) && !button_left;
		if (new_check_hover != check_hover) {
			check_hover = new_check_hover;
			queue_redraw();
		}
	}

	Ref<InputEventMouseButton> mb = p_event;

	if (mb.is_valid() && mb->is_pressed() && mb->get_button_index() == MouseButton::LEFT) {
		Vector2 mpos = mb->get_position();
		if (is_layout_rtl()) {
			mpos.x = get_size().x - mpos.x;
		}

		select();

		if (keying_rect.has_point(mpos)) {
			accept_event();
			emit_signal(SNAME("property_keyed"), property, use_keying_next());

			if (use_keying_next()) {
				if (property == "frame_coords" && (object->is_class("Sprite2D") || object->is_class("Sprite3D"))) {
					Vector2i new_coords = object->get(property);
					new_coords.x++;
					if (new_coords.x >= int64_t(object->get("hframes"))) {
						new_coords.x = 0;
						new_coords.y++;
					}
					if (new_coords.x < int64_t(object->get("hframes")) && new_coords.y < int64_t(object->get("vframes"))) {
						callable_mp(this, &EditorProperty::emit_changed).call_deferred(property, new_coords, "", false);
					}
				} else {
					if (int64_t(object->get(property)) + 1 < (int64_t(object->get("hframes")) * int64_t(object->get("vframes")))) {
						callable_mp(this, &EditorProperty::emit_changed).call_deferred(property, object->get(property).operator int64_t() + 1, "", false);
					}
				}
				callable_mp(this, &EditorProperty::update_property).call_deferred();
			}
		}
		if (delete_rect.has_point(mpos)) {
			accept_event();
			emit_signal(SNAME("property_deleted"), property);
		}

		if (revert_rect.has_point(mpos)) {
			accept_event();
			get_viewport()->gui_release_focus();
			bool is_valid_revert = false;
			Variant revert_value = EditorPropertyRevert::get_property_revert_value(object, property, &is_valid_revert);
			ERR_FAIL_COND(!is_valid_revert);
			emit_changed(_get_revert_property(), revert_value);
			update_property();
		}

		if (check_rect.has_point(mpos)) {
			accept_event();
			if (!checked && Object::cast_to<Control>(object) && property_path.begins_with("theme_override_")) {
				List<PropertyInfo> pinfo;
				object->get_property_list(&pinfo);
				for (const PropertyInfo &E : pinfo) {
					if (E.type == Variant::OBJECT && E.name == property_path) {
						EditorToaster::get_singleton()->popup_str(TTR("Toggling the checkbox is disabled for Resource properties. Modify the property using the resource picker instead."), EditorToaster::SEVERITY_WARNING);
						return; // Disallow clicking to toggle the checkbox of type Resource to checked.
					}
				}
			}
			checked = !checked;
			queue_redraw();
			emit_signal(SNAME("property_checked"), property, checked);
		}
	} else if (mb.is_valid() && mb->is_pressed() && mb->get_button_index() == MouseButton::RIGHT) {
		accept_event();
		_update_popup();
		menu->set_position(get_screen_position() + get_local_mouse_position());
		menu->reset_size();
		menu->popup();
		select();
		return;
	}
}

void EditorProperty::_accessibility_action_click(const Variant &p_data) {
	select();
	if (checkable) {
		if (!checked && Object::cast_to<Control>(object) && property_path.begins_with("theme_override_")) {
			List<PropertyInfo> pinfo;
			object->get_property_list(&pinfo);
			for (const PropertyInfo &E : pinfo) {
				if (E.type == Variant::OBJECT && E.name == property_path) {
					EditorToaster::get_singleton()->popup_str(TTR("Toggling the checkbox is disabled for Resource properties. Modify the property using the resource picker instead."), EditorToaster::SEVERITY_WARNING);
					return;
				}
			}
		}

		checked = !checked;
		queue_redraw();
		emit_signal(SNAME("property_checked"), property, checked);
	}
}

void EditorProperty::_accessibility_action_menu(const Variant &p_data) {
	_update_popup();
	menu->set_position(get_screen_position());
	menu->reset_size();
	menu->popup();
}

void EditorProperty::shortcut_input(const Ref<InputEvent> &p_event) {
	if (!selected || !p_event->is_pressed() || p_event->is_echo()) {
		return;
	}

	if (ED_IS_SHORTCUT("property_editor/copy_value", p_event)) {
		menu_option(MENU_COPY_VALUE);
		accept_event();
	} else if (!is_read_only() && ED_IS_SHORTCUT("property_editor/paste_value", p_event)) {
		menu_option(MENU_PASTE_VALUE);
		accept_event();
	} else if (!internal && ED_IS_SHORTCUT("property_editor/copy_property_path", p_event)) {
		menu_option(MENU_COPY_PROPERTY_PATH);
		accept_event();
	} else if (EditorContextMenuPluginManager::get_singleton()) {
		const Callable custom_callback = EditorContextMenuPluginManager::get_singleton()->match_custom_shortcut(EditorContextMenuPlugin::CONTEXT_SLOT_INSPECTOR_PROPERTY, p_event);
		if (custom_callback.is_valid()) {
#ifndef DISABLE_DEPRECATED
			if (p_event->get_meta("_legacy_shortcut", false)) {
				EditorContextMenuPluginManager::get_singleton()->invoke_callback(custom_callback, this);
				accept_event();
				return;
			}
#endif
			EditorContextMenuPluginManager::get_singleton()->invoke_callback(custom_callback, _get_context_data());
			accept_event();
		}
	}
}

const Color *EditorProperty::_get_property_colors() {
	static Color c[4];
	c[0] = theme_cache.property_color_x;
	c[1] = theme_cache.property_color_y;
	c[2] = theme_cache.property_color_z;
	c[3] = theme_cache.property_color_w;
	return c;
}

void EditorProperty::set_label_reference(Control *p_control) {
	label_reference = p_control;
}

HBoxContainer *EditorProperty::get_inline_container(InlineControlSide p_side) {
	if (p_side == INLINE_CONTROL_LEFT) {
		return left_container;
	} else {
		return right_container;
	}
}

void EditorProperty::set_bottom_editor(Control *p_control) {
	if (bottom_editor == p_control) {
		return;
	}

	bottom_editor = p_control;
	if (has_borders) {
		_update_property_bg();
	}
}

Variant EditorProperty::_get_cache_value(const StringName &p_prop, bool &r_valid) const {
	return object->get(p_prop, &r_valid);
}

bool EditorProperty::is_cache_valid() const {
	if (object) {
		for (const KeyValue<StringName, Variant> &E : cache) {
			bool valid;
			Variant value = _get_cache_value(E.key, valid);
			if (!valid || value != E.value) {
				return false;
			}
		}
	}
	return true;
}

void EditorProperty::update_cache() {
	cache.clear();
	if (object && property != StringName()) {
		bool valid;
		Variant value = _get_cache_value(property, valid);
		if (valid) {
			cache[property] = value;
		}
	}
}

void EditorProperty::set_deferred_drag_mode_enabled(bool p_enabled) {
	deferred_drag_mode = p_enabled;
}

bool EditorProperty::is_deferred_drag_mode_enabled() const {
	return deferred_drag_mode;
}

Variant EditorProperty::get_drag_data(const Point2 &p_point) {
	if (property == StringName()) {
		return Variant();
	}

	Dictionary dp;
	dp["type"] = "obj_property";
	dp["object"] = object;
	dp["property"] = property;
	dp["value"] = object->get(property);

	Label *drag_label = memnew(Label);
	drag_label->set_focus_mode(FOCUS_ACCESSIBILITY);
	drag_label->set_text(property);
	drag_label->set_auto_translate_mode(AUTO_TRANSLATE_MODE_DISABLED); // Don't translate raw property name.
	set_drag_preview(drag_label);
	return dp;
}

void EditorProperty::set_use_folding(bool p_use_folding) {
	use_folding = p_use_folding;
}

bool EditorProperty::is_using_folding() const {
	return use_folding;
}

void EditorProperty::expand_all_folding() {
}

void EditorProperty::collapse_all_folding() {
}

void EditorProperty::expand_revertable() {
}

void EditorProperty::set_selectable(bool p_selectable) {
	selectable = p_selectable;
}

bool EditorProperty::is_selectable() const {
	return selectable;
}

void EditorProperty::set_name_split_ratio(float p_ratio) {
	split_ratio = p_ratio;
}

float EditorProperty::get_name_split_ratio() const {
	return split_ratio;
}

void EditorProperty::set_name_fixed_size(float p_size) {
	if (name_fixed_size == p_size) {
		return;
	}
	name_fixed_size = p_size;
	queue_sort();
}

void EditorProperty::set_favoritable(bool p_favoritable) {
	can_favorite = p_favoritable;
}

bool EditorProperty::is_favoritable() const {
	return can_favorite;
}

void EditorProperty::set_object_and_property(Object *p_object, const StringName &p_property) {
	object = p_object;
	property = p_property;

	_update_flags();
}

static bool _is_value_potential_override(Node *p_node, const String &p_property) {
	// Consider a value is potentially overriding another if either of the following is true:
	// a) The node is foreign (inheriting or an instance), so the original value may come from another scene.
	// b) The node belongs to the scene, but the original value comes from somewhere but the builtin class (i.e., a script).
	Node *edited_scene = EditorNode::get_singleton()->get_edited_scene();
	Vector<SceneState::PackState> states_stack = PropertyUtils::get_node_states_stack(p_node, edited_scene);
	if (states_stack.size()) {
		return true;
	} else {
		bool is_valid_default = false;
		bool is_class_default = false;
		PropertyUtils::get_property_default_value(p_node, p_property, &is_valid_default, &states_stack, false, nullptr, &is_class_default);
		return !is_class_default;
	}
}

void EditorProperty::_update_flags() {
	can_pin = false;
	pin_hidden = true;

	if (read_only) {
		return;
	}

	if (Node *node = Object::cast_to<Node>(object)) {
		// Avoid errors down the road by ignoring nodes which are not part of a scene
		if (!node->get_owner()) {
			bool is_scene_root = false;
			for (int i = 0; i < EditorNode::get_editor_data().get_edited_scene_count(); ++i) {
				if (EditorNode::get_editor_data().get_edited_scene_root(i) == node) {
					is_scene_root = true;
					break;
				}
			}
			if (!is_scene_root) {
				return;
			}
		}
		if (!_is_value_potential_override(node, property)) {
			return;
		}
		pin_hidden = false;
		{
			HashSet<StringName> storable_properties;
			node->get_storable_properties(storable_properties);
			if (storable_properties.has(node->get_property_store_alias(property))) {
				can_pin = true;
			}
		}
	}
}

Control *EditorProperty::make_custom_tooltip(const String &p_text) const {
	String symbol;
	String prologue;

	const String custom_warning = EditorProperty::get_property_warning(object, property);
	if (!custom_warning.is_empty()) {
		prologue = "[b][color=" + theme_cache.warning_color.to_html(false) + "]" + custom_warning + "[/color][/b]";
	}

	if (has_doc_tooltip) {
		symbol = p_text;

		const EditorInspector *inspector = get_parent_inspector();
		if (inspector) {
			const String custom_description = inspector->get_custom_property_description(p_text);
			if (!custom_description.is_empty()) {
				if (!prologue.is_empty()) {
					prologue += '\n';
				}
				prologue += custom_description;
			}
		}
	}

	if (!symbol.is_empty() || !prologue.is_empty()) {
		return EditorHelpBitTooltip::make_tooltip(const_cast<EditorProperty *>(this), symbol, prologue);
	}

	return nullptr;
}

void EditorProperty::menu_option(int p_option) {
	switch (p_option) {
		case MENU_COPY_VALUE: {
			EditorInspector::set_property_clipboard(EditorInspector::PropertyClipboard::Type::PROPERTY, object->get(property));
		} break;
		case MENU_PASTE_VALUE: {
			if (EditorInspector::get_property_clipboard_type() != EditorInspector::PropertyClipboard::Type::PROPERTY) {
				return;
			}

			EditorPropertyResource *epr = Object::cast_to<EditorPropertyResource>(this);
			if (epr) {
				const Ref<Resource> res = EditorInspector::get_property_clipboard_value();
				if (res.is_valid() && !epr->get_resource_picker()->is_resource_allowed(res)) {
					return;
				}
			}
			emit_changed(property, EditorInspector::get_property_clipboard_value());
		} break;
		case MENU_COPY_PROPERTY_PATH: {
			DisplayServer::get_singleton()->clipboard_set(property_path);
		} break;
		case MENU_OVERRIDE_FOR_PROJECT: {
			emit_signal(SNAME("property_overridden"));
		} break;
		case MENU_FAVORITE_PROPERTY: {
			emit_signal(SNAME("property_favorited"), property, !favorited);
			queue_redraw();
		} break;
		case MENU_PIN_VALUE: {
			emit_signal(SNAME("property_pinned"), property, !pinned);
			queue_redraw();
		} break;
		case MENU_DELETE: {
			accept_event();
			emit_signal(SNAME("property_deleted"), property);
		} break;
		case MENU_REVERT_VALUE: {
			accept_event();
			get_viewport()->gui_release_focus();
			bool is_valid_revert = false;
			Variant revert_value = EditorPropertyRevert::get_property_revert_value(object, property, &is_valid_revert);
			ERR_FAIL_COND(!is_valid_revert);
			emit_changed(_get_revert_property(), revert_value);
			update_property();
		} break;
		case MENU_OPEN_DOCUMENTATION: {
			ScriptEditor::get_singleton()->goto_help(doc_path);
			ScriptEditor::get_singleton()->focus_editor();
		} break;
		default: {
			if (p_option >= EditorContextMenuPlugin::BASE_ID) {
				EditorContextMenuPluginManager::get_singleton()->activate_custom_option(EditorContextMenuPlugin::CONTEXT_SLOT_INSPECTOR_PROPERTY, p_option);
			}
		}
	}
}

void EditorProperty::_bind_methods() {
	ClassDB::bind_method(D_METHOD("set_label", "text"), &EditorProperty::set_label);
	ClassDB::bind_method(D_METHOD("get_label"), &EditorProperty::get_label);

	ClassDB::bind_method(D_METHOD("set_read_only", "read_only"), &EditorProperty::set_read_only);
	ClassDB::bind_method(D_METHOD("is_read_only"), &EditorProperty::is_read_only);

	ClassDB::bind_method(D_METHOD("set_draw_label", "draw_label"), &EditorProperty::set_draw_label);
	ClassDB::bind_method(D_METHOD("is_draw_label"), &EditorProperty::is_draw_label);

	ClassDB::bind_method(D_METHOD("set_draw_background", "draw_background"), &EditorProperty::set_draw_background);
	ClassDB::bind_method(D_METHOD("is_draw_background"), &EditorProperty::is_draw_background);

	ClassDB::bind_method(D_METHOD("set_checkable", "checkable"), &EditorProperty::set_checkable);
	ClassDB::bind_method(D_METHOD("is_checkable"), &EditorProperty::is_checkable);

	ClassDB::bind_method(D_METHOD("set_checked", "checked"), &EditorProperty::set_checked);
	ClassDB::bind_method(D_METHOD("is_checked"), &EditorProperty::is_checked);

	ClassDB::bind_method(D_METHOD("set_draw_warning", "draw_warning"), &EditorProperty::set_draw_warning);
	ClassDB::bind_method(D_METHOD("is_draw_warning"), &EditorProperty::is_draw_warning);

	ClassDB::bind_method(D_METHOD("set_keying", "keying"), &EditorProperty::set_keying);
	ClassDB::bind_method(D_METHOD("is_keying"), &EditorProperty::is_keying);

	ClassDB::bind_method(D_METHOD("set_deletable", "deletable"), &EditorProperty::set_deletable);
	ClassDB::bind_method(D_METHOD("is_deletable"), &EditorProperty::is_deletable);

	ClassDB::bind_method(D_METHOD("get_edited_property"), &EditorProperty::get_edited_property);
	ClassDB::bind_method(D_METHOD("get_edited_object"), &EditorProperty::get_edited_object);

	ClassDB::bind_method(D_METHOD("update_property"), &EditorProperty::update_property);

	ClassDB::bind_method(D_METHOD("add_focusable", "control"), &EditorProperty::add_focusable);
	ClassDB::bind_method(D_METHOD("set_bottom_editor", "editor"), &EditorProperty::set_bottom_editor);

	ClassDB::bind_method(D_METHOD("set_selectable", "selectable"), &EditorProperty::set_selectable);
	ClassDB::bind_method(D_METHOD("is_selectable"), &EditorProperty::is_selectable);

	ClassDB::bind_method(D_METHOD("set_use_folding", "use_folding"), &EditorProperty::set_use_folding);
	ClassDB::bind_method(D_METHOD("is_using_folding"), &EditorProperty::is_using_folding);

	ClassDB::bind_method(D_METHOD("set_name_split_ratio", "ratio"), &EditorProperty::set_name_split_ratio);
	ClassDB::bind_method(D_METHOD("get_name_split_ratio"), &EditorProperty::get_name_split_ratio);

	ClassDB::bind_method(D_METHOD("deselect"), &EditorProperty::deselect);
	ClassDB::bind_method(D_METHOD("is_selected"), &EditorProperty::is_selected);
	ClassDB::bind_method(D_METHOD("select", "focusable"), &EditorProperty::select, DEFVAL(-1));
	ClassDB::bind_method(D_METHOD("set_object_and_property", "object", "property"), &EditorProperty::set_object_and_property);
	ClassDB::bind_method(D_METHOD("set_label_reference", "control"), &EditorProperty::set_label_reference);

	ClassDB::bind_method(D_METHOD("emit_changed", "property", "value", "field", "changing"), &EditorProperty::emit_changed, DEFVAL(StringName()), DEFVAL(false));

	ADD_PROPERTY(PropertyInfo(Variant::STRING, "label"), "set_label", "get_label");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "read_only"), "set_read_only", "is_read_only");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "draw_label"), "set_draw_label", "is_draw_label");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "draw_background"), "set_draw_background", "is_draw_background");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "checkable"), "set_checkable", "is_checkable");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "checked"), "set_checked", "is_checked");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "draw_warning"), "set_draw_warning", "is_draw_warning");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "keying"), "set_keying", "is_keying");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "deletable"), "set_deletable", "is_deletable");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "selectable"), "set_selectable", "is_selectable");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "use_folding"), "set_use_folding", "is_using_folding");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "name_split_ratio"), "set_name_split_ratio", "get_name_split_ratio");

	ADD_SIGNAL(MethodInfo("property_changed", PropertyInfo(Variant::STRING_NAME, "property"), PropertyInfo(Variant::NIL, "value", PROPERTY_HINT_NONE, "", PROPERTY_USAGE_NIL_IS_VARIANT), PropertyInfo(Variant::STRING_NAME, "field"), PropertyInfo(Variant::BOOL, "changing")));
	ADD_SIGNAL(MethodInfo("multiple_properties_changed", PropertyInfo(Variant::PACKED_STRING_ARRAY, "properties"), PropertyInfo(Variant::ARRAY, "value")));
	ADD_SIGNAL(MethodInfo("property_keyed", PropertyInfo(Variant::STRING_NAME, "property")));
	ADD_SIGNAL(MethodInfo("property_deleted", PropertyInfo(Variant::STRING_NAME, "property")));
	ADD_SIGNAL(MethodInfo("property_keyed_with_value", PropertyInfo(Variant::STRING_NAME, "property"), PropertyInfo(Variant::NIL, "value", PROPERTY_HINT_NONE, "", PROPERTY_USAGE_NIL_IS_VARIANT)));
	ADD_SIGNAL(MethodInfo("property_checked", PropertyInfo(Variant::STRING_NAME, "property"), PropertyInfo(Variant::BOOL, "checked")));
	ADD_SIGNAL(MethodInfo("property_overridden"));
	ADD_SIGNAL(MethodInfo("property_favorited", PropertyInfo(Variant::STRING_NAME, "property"), PropertyInfo(Variant::BOOL, "favorited")));
	ADD_SIGNAL(MethodInfo("property_pinned", PropertyInfo(Variant::STRING_NAME, "property"), PropertyInfo(Variant::BOOL, "pinned")));
	ADD_SIGNAL(MethodInfo("property_can_revert_changed", PropertyInfo(Variant::STRING_NAME, "property"), PropertyInfo(Variant::BOOL, "can_revert")));
	ADD_SIGNAL(MethodInfo("resource_selected", PropertyInfo(Variant::STRING, "path"), PropertyInfo(Variant::OBJECT, "resource", PROPERTY_HINT_RESOURCE_TYPE, Resource::get_class_static())));
	ADD_SIGNAL(MethodInfo("object_id_selected", PropertyInfo(Variant::STRING_NAME, "property"), PropertyInfo(Variant::INT, "id")));
	ADD_SIGNAL(MethodInfo("selected", PropertyInfo(Variant::STRING, "path"), PropertyInfo(Variant::INT, "focusable_idx")));

	GDVIRTUAL_BIND(_update_property)
	GDVIRTUAL_BIND(_set_read_only, "read_only")

	ClassDB::bind_method(D_METHOD("_update_editor_property_status"), &EditorProperty::update_editor_property_status);
}

EditorProperty::EditorProperty() {
	set_focus_mode(FOCUS_ACCESSIBILITY);

	object = nullptr;
	text_size = 0;
	property_usage = 0;
	selected_focusable = -1;
	label_reference = nullptr;
	bottom_editor = nullptr;
	menu = nullptr;

	left_container = memnew(HBoxContainer);
	left_container->add_theme_constant_override(SNAME("separation"), 0);
	add_child(left_container);

	right_container = memnew(HBoxContainer);
	right_container->add_theme_constant_override(SNAME("separation"), 0);
	add_child(right_container);

	set_process_shortcut_input(true);
	set_translation_domain(EditorStringName(godot_editor));
}

void EditorProperty::_update_popup() {
	if (menu) {
		menu->clear();
	} else {
		menu = memnew(PopupMenu);
		add_child(menu);
		menu->connect(SceneStringName(id_pressed), callable_mp(this, &EditorProperty::menu_option));
	}
	menu->add_icon_shortcut(theme_cache.copy_icon, ED_GET_SHORTCUT("property_editor/copy_value"), MENU_COPY_VALUE);
	menu->add_icon_shortcut(theme_cache.paste_icon, ED_GET_SHORTCUT("property_editor/paste_value"), MENU_PASTE_VALUE);
	menu->set_item_disabled(-1, read_only || EditorInspector::get_property_clipboard_type() != EditorInspector::PropertyClipboard::Type::PROPERTY);
	menu->add_icon_shortcut(theme_cache.copy_node_path_icon, ED_GET_SHORTCUT("property_editor/copy_property_path"), MENU_COPY_PROPERTY_PATH);
	menu->set_item_disabled(-1, internal || property_path.is_empty());

	if (can_favorite || !pin_hidden) {
		menu->add_separator();
	}

	if (can_favorite) {
		if (favorited) {
			menu->add_icon_item(theme_cache.unfavorite_icon, TTR("Unfavorite Property"), MENU_FAVORITE_PROPERTY);
			menu->set_item_tooltip(menu->get_item_index(MENU_FAVORITE_PROPERTY), TTR("Make this property be put back at its original place."));
		} else {
			// TRANSLATORS: This is a menu item to add a property to the favorites.
			menu->add_icon_item(theme_cache.favorite_icon, TTR("Favorite Property"), MENU_FAVORITE_PROPERTY);
			menu->set_item_tooltip(menu->get_item_index(MENU_FAVORITE_PROPERTY), TTR("Make this property be placed at the top for all objects of this class."));
		}
	}

	if (!pin_hidden) {
		if (can_pin) {
			menu->add_icon_check_item(theme_cache.pin_icon, TTR("Pin Value"), MENU_PIN_VALUE);
			menu->set_item_checked(menu->get_item_index(MENU_PIN_VALUE), pinned);
		} else {
			menu->add_icon_check_item(theme_cache.pin_icon, vformat(TTR("Pin Value [Disabled because '%s' is editor-only]"), property), MENU_PIN_VALUE);
			menu->set_item_disabled(menu->get_item_index(MENU_PIN_VALUE), true);
		}
		menu->set_item_tooltip(menu->get_item_index(MENU_PIN_VALUE), TTR("Pinning a value forces it to be saved even if it's equal to the default."));
	}
	if (deletable || can_revert || can_override) {
		menu->add_separator();
		if (can_override) {
			menu->add_icon_item(theme_cache.override_icon, TTRC("Override for Project"), MENU_OVERRIDE_FOR_PROJECT);
		}
		if (deletable) {
			menu->add_icon_item(theme_cache.remove_icon, TTR("Delete Property"), MENU_DELETE);
		}
		if (can_revert) {
			menu->add_icon_item(theme_cache.revert_icon, TTR("Revert Value"), MENU_REVERT_VALUE);
		}
	}
	if (!doc_path.is_empty() && ScriptEditor::get_singleton() && EditorNode::get_singleton()) {
		menu->add_separator();
		menu->add_icon_item(theme_cache.help_icon, TTR("Open Documentation"), MENU_OPEN_DOCUMENTATION);
	}

	if (EditorContextMenuPluginManager::get_singleton() && EditorContextMenuPluginManager::get_singleton()->has_plugins_for_slot(EditorContextMenuPlugin::CONTEXT_SLOT_INSPECTOR_PROPERTY)) {
		EditorContextMenuPluginManager::get_singleton()->add_options_from_plugins(menu, EditorContextMenuPlugin::CONTEXT_SLOT_INSPECTOR_PROPERTY, _get_context_data());

#ifndef DISABLE_DEPRECATED
		Vector<String> property_paths = { String::num_int64(get_edited_object()->get_instance_id()), property_path };
		EditorContextMenuPluginManager::get_singleton()->add_options_from_plugins(menu, EditorContextMenuPlugin::CONTEXT_SLOT_INSPECTOR_PROPERTY, property_paths, this, 500);
#endif
	}
}

////////////////////////////////////////////////
////////////////////////////////////////////////

void EditorInspectorPlugin::add_custom_control(Control *control) {
	AddedEditor ae;
	ae.property_editor = control;
	added_editors.push_back(ae);
}

void EditorInspectorPlugin::add_property_editor(const String &p_for_property, Control *p_prop, bool p_add_to_end, const String &p_label) {
	AddedEditor ae;
	ae.properties.push_back(p_for_property);
	ae.property_editor = p_prop;
	ae.add_to_end = p_add_to_end;
	ae.label = p_label;
	added_editors.push_back(ae);
}

void EditorInspectorPlugin::add_property_editor_for_multiple_properties(const String &p_label, const Vector<String> &p_properties, Control *p_prop) {
	AddedEditor ae;
	ae.properties = p_properties;
	ae.property_editor = p_prop;
	ae.label = p_label;
	added_editors.push_back(ae);
}

bool EditorInspectorPlugin::can_handle(Object *p_object) {
	bool success = false;
	GDVIRTUAL_CALL(_can_handle, p_object, success);
	return success;
}

void EditorInspectorPlugin::parse_begin(Object *p_object) {
	GDVIRTUAL_CALL(_parse_begin, p_object);
}

void EditorInspectorPlugin::parse_category(Object *p_object, const String &p_category) {
	GDVIRTUAL_CALL(_parse_category, p_object, p_category);
}

void EditorInspectorPlugin::parse_group(Object *p_object, const String &p_group) {
	GDVIRTUAL_CALL(_parse_group, p_object, p_group);
}

bool EditorInspectorPlugin::parse_property(Object *p_object, const Variant::Type p_type, const String &p_path, const PropertyHint p_hint, const String &p_hint_text, const BitField<PropertyUsageFlags> p_usage, const bool p_wide) {
	bool ret = false;
	GDVIRTUAL_CALL(_parse_property, p_object, p_type, p_path, p_hint, p_hint_text, p_usage, p_wide, ret);
	return ret;
}

void EditorInspectorPlugin::parse_end(Object *p_object) {
	GDVIRTUAL_CALL(_parse_end, p_object);
}

void EditorInspectorPlugin::_bind_methods() {
	ClassDB::bind_method(D_METHOD("add_custom_control", "control"), &EditorInspectorPlugin::add_custom_control);
	ClassDB::bind_method(D_METHOD("add_property_editor", "property", "editor", "add_to_end", "label"), &EditorInspectorPlugin::add_property_editor, DEFVAL(false), DEFVAL(String()));
	ClassDB::bind_method(D_METHOD("add_property_editor_for_multiple_properties", "label", "properties", "editor"), &EditorInspectorPlugin::add_property_editor_for_multiple_properties);

	GDVIRTUAL_BIND(_can_handle, "object")
	GDVIRTUAL_BIND(_parse_begin, "object")
	GDVIRTUAL_BIND(_parse_category, "object", "category")
	GDVIRTUAL_BIND(_parse_group, "object", "group")
	GDVIRTUAL_BIND(_parse_property, "object", "type", "name", "hint_type", "hint_string", "usage_flags", "wide");
	GDVIRTUAL_BIND(_parse_end, "object")
}

////////////////////////////////////////////////
////////////////////////////////////////////////

static Ref<Script> _get_category_script(const PropertyInfo &p_info) {
	if (!p_info.hint_string.is_empty() && !EditorNode::get_editor_data().is_type_recognized(p_info.name) && ResourceLoader::exists(p_info.hint_string, "Script")) {
		return ResourceLoader::load(p_info.hint_string, "Script");
	}
	return Ref<Script>();
}

void EditorInspectorCategory::_bind_methods() {
	ADD_SIGNAL(MethodInfo("unfavorite_all"));
}

void EditorInspectorCategory::_notification(int p_what) {
	switch (p_what) {
		case NOTIFICATION_POSTINITIALIZE: {
			connect(SceneStringName(theme_changed), callable_mp(this, &EditorInspectorCategory::_theme_changed));
		} break;

		case NOTIFICATION_ENTER_TREE: {
			VBoxContainer *parent_vbox = Object::cast_to<VBoxContainer>(get_parent());
			if (parent_vbox) {
				parent_vbox->set_meta(SNAME("_has_categories"), true);
			}
		} break;

		case NOTIFICATION_ACCESSIBILITY_UPDATE: {
			RID ae = get_accessibility_element();
			ERR_FAIL_COND(ae.is_null());

			AccessibilityServer::get_singleton()->update_set_role(ae, AccessibilityServerEnums::AccessibilityRole::ROLE_BUTTON);

			bool use_help_bit = EDITOR_GET("interface/accessibility/property_descriptions");
			String tooltip = get_tooltip_text();
			if (use_help_bit && !tooltip.is_empty()) {
				if (!doc_class_name.is_empty()) {
					String symbol = tooltip;
					String prologue;
					AccessibilityServer::get_singleton()->update_set_description(ae, EditorHelpBit::get_as_plain_text(symbol, prologue));
				} else {
					AccessibilityServer::get_singleton()->update_set_description(ae, tooltip);
				}
			}

			AccessibilityServer::get_singleton()->update_set_name(ae, vformat(TTR("Category: %s"), label));

			AccessibilityServer::get_singleton()->update_set_popup_type(ae, AccessibilityServerEnums::AccessibilityPopupType::POPUP_MENU);
			AccessibilityServer::get_singleton()->update_add_action(ae, AccessibilityServerEnums::AccessibilityAction::ACTION_SHOW_CONTEXT_MENU, callable_mp(this, &EditorInspectorCategory::_accessibility_action_menu));
		} break;

		case NOTIFICATION_TRANSLATION_CHANGED: {
			if (is_favorite) {
				label = TTR("Favorites");
			}
			queue_accessibility_update();
		} break;

		case NOTIFICATION_DRAW: {
			Ref<StyleBox> sb;
			if (color_level == -1) {
				sb = theme_cache.background;
			} else if (color_level == 0) {
				sb = theme_cache.sub_inspector_background;
			} else {
				sb = theme_cache.sub_inspector_color_background[color_level];
			}

			draw_style_box(sb, Rect2(Vector2(), get_size()));

			const Ref<Font> &font = theme_cache.bold_font;
			int font_size = theme_cache.bold_font_size;

			int hs = theme_cache.horizontal_separation;
			int icon_size = theme_cache.class_icon_size;

			int w = font->get_string_size(label, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size).width;
			if (icon.is_valid()) {
				w += hs + icon_size;
			}
			w = MIN(w, get_size().width - sb->get_minimum_size().width);

			int ofs = (get_size().width - w) / 2;

			float v_margin_offset = sb->get_content_margin(SIDE_TOP) - sb->get_content_margin(SIDE_BOTTOM);

			if (icon.is_valid()) {
				Size2 rect_size = Size2(icon_size, icon_size);
				Point2 rect_pos = Point2(ofs, (get_size().height - icon_size) / 2 + v_margin_offset).round();
				if (is_layout_rtl()) {
					rect_pos.x = get_size().width - rect_pos.x - icon_size;
				}
				draw_texture_rect(icon, Rect2(rect_pos, rect_size));

				ofs += hs + icon_size;
				w -= hs + icon_size;
			}

			if (is_layout_rtl()) {
				ofs = get_size().width - ofs - w;
			}

			// Use TextLine so we have access to accurate font metrics. This way,
			// we can ensure the line is vertically centered regardless of the font used
			// or its size.
			Ref<TextLine> tl;
			tl.instantiate();
			tl->add_string(label, font, font_size);
			tl->set_width(w);
			tl->set_horizontal_alignment(HORIZONTAL_ALIGNMENT_LEFT);
			float text_pos_y = (get_size().height - tl->get_size().height) / 2 + v_margin_offset;
			Point2 text_pos = Point2(ofs, text_pos_y).round();
			tl->draw(get_canvas_item(), text_pos, theme_cache.font_color);
		} break;
	}
}

void EditorInspectorCategory::_accessibility_action_menu(const Variant &p_data) {
	_popup_context_menu(get_screen_position());
}

Control *EditorInspectorCategory::make_custom_tooltip(const String &p_text) const {
	// If it's not a doc tooltip, fallback to the default one.
	if (doc_class_name.is_empty()) {
		return nullptr;
	}

	return EditorHelpBitTooltip::make_tooltip(const_cast<EditorInspectorCategory *>(this), p_text);
}

void EditorInspectorCategory::set_as_favorite() {
	is_favorite = true;
	_update_icon();
}

void EditorInspectorCategory::set_property_info(const PropertyInfo &p_info) {
	info = p_info;

	Ref<Script> scr = _get_category_script(info);
	if (scr.is_valid()) {
		StringName script_name = EditorNode::get_editor_data().script_class_get_name(scr->get_path());
		if (script_name != StringName()) {
			label = script_name;
		}
	}
	if (label.is_empty()) {
		label = info.name;
	}
	_update_icon();
}

void EditorInspectorCategory::set_doc_class_name(const String &p_name) {
	doc_class_name = p_name;
}

void EditorInspectorCategory::set_color_level(int p_color_level) {
	ERR_FAIL_COND(p_color_level < -1 || p_color_level > 16);
	color_level = p_color_level;
	update_minimum_size();
	queue_redraw();
}

Size2 EditorInspectorCategory::get_minimum_size() const {
	Size2 ms;
	if (theme_cache.bold_font.is_valid()) {
		ms.height = theme_cache.bold_font->get_height(theme_cache.bold_font_size);
	}
	if (icon.is_valid()) {
		ms.height = MAX(theme_cache.class_icon_size, ms.height);
	}
	ms.height += theme_cache.vertical_separation;

	Ref<StyleBox> bg;
	if (color_level == -1) {
		bg = theme_cache.background;
	} else if (color_level == 0) {
		bg = theme_cache.sub_inspector_background;
	} else {
		bg = theme_cache.sub_inspector_color_background[color_level];
	}

	if (bg.is_valid()) {
		ms.height += bg->get_content_margin(SIDE_TOP) + bg->get_content_margin(SIDE_BOTTOM);
	}

	return ms;
}

void EditorInspectorCategory::_handle_menu_option(int p_option) {
	switch (p_option) {
		case MENU_COPY_VALUE: {
			Dictionary clipboard;
			for (const EditorProperty *property : category_properties) {
				clipboard[property->get_edited_property()] = property->get_edited_property_value();
			}
			EditorInspector::set_property_clipboard(EditorInspector::PropertyClipboard::Type::CATEGORY, clipboard);
		} break;

		case MENU_PASTE_VALUE: {
			if (EditorInspector::get_property_clipboard_type() != EditorInspector::PropertyClipboard::Type::CATEGORY) {
				break;
			}
			const Dictionary clipboard = EditorInspector::get_property_clipboard_value();

			EditorUndoRedoManager *ur = EditorUndoRedoManager::get_singleton();
			ur->create_action(TTR("Paste category properties"));
			for (EditorProperty *property : category_properties) {
				if (property->is_read_only()) {
					continue;
				}
				const StringName &property_name = property->get_edited_property();
				if (clipboard.has(property_name)) {
					ur->add_do_property(property->get_edited_object(), property_name, clipboard[property_name]);
					ur->add_undo_property(property->get_edited_object(), property_name, property->get_edited_property_value());
				}
			}
			ur->commit_action();
		} break;

		case MENU_OPEN_DOCS: {
			ScriptEditor::get_singleton()->goto_help("class:" + doc_class_name);
			ScriptEditor::get_singleton()->focus_editor();
		} break;

		case MENU_UNFAVORITE_ALL: {
			emit_signal(SNAME("unfavorite_all"));
		} break;
	}
}

void EditorInspectorCategory::_popup_context_menu(const Point2i &p_position) {
	if (menu == nullptr) {
		menu = memnew(PopupMenu);

		if (is_favorite) {
			menu->add_item(TTRC("Unfavorite All"), MENU_UNFAVORITE_ALL);
		} else {
			menu->add_icon_item(theme_cache.icon_copy, TTRC("Copy Category Values"), MENU_COPY_VALUE);
			menu->add_icon_item(theme_cache.icon_paste, TTRC("Paste Category Values"), MENU_PASTE_VALUE);

			if (!doc_class_name.is_empty()) {
				menu->add_item(TTRC("Open Documentation"), MENU_OPEN_DOCS);
				menu->set_item_disabled(-1, !EditorHelp::get_doc_data()->class_list.has(doc_class_name));
			}
		}

		menu->connect(SceneStringName(id_pressed), callable_mp(this, &EditorInspectorCategory::_handle_menu_option));
		add_child(menu);
	}

	if (!is_favorite) {
		menu->set_item_disabled(MENU_PASTE_VALUE, EditorInspector::get_property_clipboard_type() != EditorInspector::PropertyClipboard::Type::CATEGORY);
	}

	if (menu_icon_dirty) {
		if (is_favorite) {
			menu->set_item_icon(menu->get_item_index(MENU_UNFAVORITE_ALL), theme_cache.icon_unfavorite);
		} else if (!doc_class_name.is_empty()) {
			menu->set_item_icon(menu->get_item_index(MENU_OPEN_DOCS), theme_cache.icon_help);
		}
		menu_icon_dirty = false;
	}

	menu->set_position(p_position);
	menu->reset_size();
	menu->popup();
}

void EditorInspectorCategory::_update_icon() {
	if (is_favorite) {
		icon = theme_cache.icon_favorites;
		return;
	}

	icon = Ref<Texture2D>();

	Ref<Script> scr = _get_category_script(info);
	if (scr.is_valid()) {
		StringName script_name = EditorNode::get_editor_data().script_class_get_name(scr->get_path());
		if (script_name == StringName()) {
			icon = EditorNode::get_singleton()->get_object_icon(scr.ptr());
		} else {
			icon = EditorNode::get_singleton()->get_class_icon(script_name);
		}
	}
	if (icon.is_null() && !info.name.is_empty()) {
		icon = EditorNode::get_singleton()->get_class_icon(info.name);
	}
}

void EditorInspectorCategory::_theme_changed() {
	// This needs to be done via the signal, as it's fired before the minimum since is updated.
	EditorInspector::initialize_category_theme(theme_cache, this);
	menu_icon_dirty = true;
	_update_icon();
}

void EditorInspectorCategory::gui_input(const Ref<InputEvent> &p_event) {
	const Ref<InputEventMouseButton> &mb = p_event;
	if (mb.is_valid() && mb->is_pressed() && mb->get_button_index() == MouseButton::RIGHT) {
		_popup_context_menu(get_screen_position() + mb->get_position());
	}
}

EditorInspectorCategory::EditorInspectorCategory() {
	set_focus_mode(FOCUS_ACCESSIBILITY);
}

////////////////////////////////////////////////
////////////////////////////////////////////////

void EditorInspectorSection::_test_unfold() {
	if (!vbox_added) {
		add_child(vbox);
		move_child(vbox, 0);
		vbox_added = true;
	}
}

Ref<Texture2D> EditorInspectorSection::_get_arrow() {
	Ref<Texture2D> arrow;
	if (foldable) {
		if (object->editor_is_section_unfolded(section)) {
			arrow = theme_cache.arrow;
		} else {
			if (is_layout_rtl()) {
				arrow = theme_cache.arrow_collapsed_mirrored;
			} else {
				arrow = theme_cache.arrow_collapsed;
			}
		}
	}
	return arrow;
}

Ref<Texture2D> EditorInspectorSection::_get_checkbox() {
	Ref<Texture2D> checkbox;

	if (checkable) {
		if (checked) {
			checkbox = theme_cache.icon_gui_checked;
		} else {
			checkbox = theme_cache.icon_gui_unchecked;
		}
	}

	return checkbox;
}

bool EditorInspectorSection::_should_auto_unfold(const String &p_class_name) const {
	if (!EditorSettings::get_singleton()) {
		return false;
	}

	PackedStringArray any_class_sections = EDITOR_DEF("_interface/inspector/auto_unfold_any_class", PackedStringArray());
	if (any_class_sections.has(section)) {
		return true;
	}

	Dictionary same_class_dict = EDITOR_DEF("_interface/inspector/auto_unfold_same_class", Dictionary());
	if (same_class_dict.has(p_class_name)) {
		PackedStringArray class_sections = same_class_dict[p_class_name];
		if (class_sections.has(section)) {
			return true;
		}
	}

	return false;
}

void EditorInspectorSection::_toggle_auto_unfold(int p_id) const {
	String class_name = object->get_class();

	if (p_id == MENU_AUTO_UNFOLD_ANY_CLASS) {
		PackedStringArray any_class_sections = EDITOR_GET("_interface/inspector/auto_unfold_any_class");
		if (any_class_sections.has(section)) {
			any_class_sections.remove_at(any_class_sections.find(section));
		} else {
			any_class_sections.push_back(section);
			const_cast<EditorInspectorSection *>(this)->unfold();
		}
		EditorSettings::get_singleton()->set("_interface/inspector/auto_unfold_any_class", any_class_sections);
	} else if (p_id == MENU_AUTO_UNFOLD_SAME_CLASS) {
		Dictionary same_class_dict = Dictionary(EDITOR_GET("_interface/inspector/auto_unfold_same_class")).duplicate();
		PackedStringArray class_sections;

		if (same_class_dict.has(class_name)) {
			class_sections = same_class_dict[class_name];
		}

		if (class_sections.has(section)) {
			class_sections.remove_at(class_sections.find(section));
		} else {
			class_sections.push_back(section);
			const_cast<EditorInspectorSection *>(this)->unfold();
		}

		if (class_sections.is_empty()) {
			same_class_dict.erase(class_name);
		} else {
			same_class_dict[class_name] = class_sections;
		}

		EditorSettings::get_singleton()->set("_interface/inspector/auto_unfold_same_class", same_class_dict);
	}
}

bool EditorInspectorSection::_is_unfolded_by_any_class() const {
	if (!EditorSettings::get_singleton()) {
		return false;
	}
	PackedStringArray any_class_sections = EDITOR_GET("_interface/inspector/auto_unfold_any_class");
	return any_class_sections.has(section);
}

bool EditorInspectorSection::_is_unfolded_by_same_class() const {
	if (!EditorSettings::get_singleton()) {
		return false;
	}
	Dictionary same_class_dict = EDITOR_GET("_interface/inspector/auto_unfold_same_class");
	String class_name = object->get_class();
	if (same_class_dict.has(class_name)) {
		PackedStringArray class_sections = same_class_dict[class_name];
		return class_sections.has(section);
	}
	return false;
}

void EditorInspectorSection::_collapse_section_recursive(Node *p_node) const {
	if (!p_node) {
		return;
	}

	p_node->editor_set_section_unfold(section, false);

	for (int i = 0; i < p_node->get_child_count(); ++i) {
		_collapse_section_recursive(p_node->get_child(i));
	}
}

int EditorInspectorSection::_get_header_height() {
	int header_height = theme_cache.bold_font->get_height(theme_cache.bold_font_size);
	Ref<Texture2D> arrow = _get_arrow();
	if (arrow.is_valid()) {
		header_height = MAX(header_height, arrow->get_height());
	}
	header_height += theme_cache.vertical_separation;

	return header_height;
}

void EditorInspectorSection::_notification(int p_what) {
	switch (p_what) {
		case NOTIFICATION_ACCESSIBILITY_UPDATE: {
			RID ae = get_accessibility_element();
			ERR_FAIL_COND(ae.is_null());

			AccessibilityServer::get_singleton()->update_set_role(ae, AccessibilityServerEnums::AccessibilityRole::ROLE_BUTTON);

			bool use_help_bit = EDITOR_GET("interface/accessibility/property_descriptions");
			String tooltip = get_tooltip_text();
			if (use_help_bit && !tooltip.is_empty()) {
				if (checkable) {
					String symbol = tooltip;
					String prologue;
					const EditorInspector *inspector = _get_parent_inspector();
					if (inspector) {
						const String custom_description = inspector->get_custom_property_description(tooltip);
						if (!custom_description.is_empty()) {
							if (!prologue.is_empty()) {
								prologue += '\n';
							}
							prologue += custom_description;
						}
					}
					AccessibilityServer::get_singleton()->update_set_description(ae, EditorHelpBit::get_as_plain_text(symbol, prologue));
				} else {
					AccessibilityServer::get_singleton()->update_set_description(ae, tooltip);
				}
			}

			AccessibilityServer::get_singleton()->update_set_name(ae, vformat(TTR("Section: %s"), label));
			AccessibilityServer::get_singleton()->update_add_action(ae, AccessibilityServerEnums::AccessibilityAction::ACTION_COLLAPSE, callable_mp(this, &EditorInspectorSection::_accessibility_action_collapse));
			AccessibilityServer::get_singleton()->update_add_action(ae, AccessibilityServerEnums::AccessibilityAction::ACTION_EXPAND, callable_mp(this, &EditorInspectorSection::_accessibility_action_expand));
		} break;

		case NOTIFICATION_THEME_CHANGED: {
			EditorInspector::initialize_section_theme(theme_cache, this);

			bg_color = theme_cache.prop_subsection;
			bg_color.a /= level;
		} break;

		case NOTIFICATION_SORT_CHILDREN: {
			if (!vbox_added) {
				return;
			}

			int inspector_margin = theme_cache.inspector_margin;
			if (indent_depth > 0 && theme_cache.indent_size > 0) {
				inspector_margin += indent_depth * theme_cache.indent_size;
			}
			if (indent_depth > 0 && theme_cache.indent_box.is_valid()) {
				inspector_margin += theme_cache.indent_box->get_margin(SIDE_LEFT) + theme_cache.indent_box->get_margin(SIDE_RIGHT);
			}

			Size2 size = get_size() - Vector2(inspector_margin, 0);
			int header_height = _get_header_height();
			Vector2 offset = Vector2(is_layout_rtl() ? 0 : inspector_margin, header_height);
			for (int i = 0; i < get_child_count(); i++) {
				Control *c = as_sortable_control(get_child(i));
				if (!c) {
					continue;
				}
				fit_child_in_rect(c, Rect2(offset, size));
			}
		} break;

		case NOTIFICATION_DRAW: {
			int section_indent = 0;
			int section_indent_size = theme_cache.indent_size;
			if (indent_depth > 0 && section_indent_size > 0) {
				section_indent = indent_depth * section_indent_size;
			}
			Ref<StyleBoxFlat> section_indent_style = theme_cache.indent_box;
			if (indent_depth > 0 && section_indent_style.is_valid()) {
				section_indent += section_indent_style->get_margin(SIDE_LEFT) + section_indent_style->get_margin(SIDE_RIGHT);
			}

			int header_width = get_size().width - section_indent;
			int header_offset_x = 0.0;
			bool rtl = is_layout_rtl();
			if (!rtl) {
				header_offset_x += section_indent;
			}

			bool can_click_unfold = vbox->get_child_count(false) != 0 && !(checkable && !checked && !checkbox_only);

			// Draw header area.
			int header_height = _get_header_height();
			Rect2 header_rect = Rect2(Vector2(header_offset_x, 0.0), Vector2(header_width, header_height));
			Color c = bg_color;
			c.a *= 0.4;
			if (header_hover) {
				c = c.lightened(Input::get_singleton()->is_mouse_button_pressed(MouseButton::LEFT) ? -0.05 : 0.2);
			}
			draw_rect(header_rect, c);

			// Draw header title, folding arrow and count of revertable properties.
			{
				int outer_margin = Math::round(2 * EDSCALE);

				int margin_start = section_indent + outer_margin;
				int margin_end = outer_margin;

				// - Arrow.
				Ref<Texture2D> arrow = _get_arrow();
				if (Object::cast_to<Node>(object) && object->editor_is_section_unfolded(section)) {
					if (_is_unfolded_by_any_class()) {
						arrow = get_editor_theme_icon(SNAME("GuiTreeThreeArrowsDown"));
					} else if (_is_unfolded_by_same_class()) {
						arrow = get_editor_theme_icon(SNAME("GuiTreeTwoArrowsDown"));
					}
				}
				if (arrow.is_valid()) {
					Point2 arrow_position;
					if (rtl) {
						arrow_position.x = get_size().width - (margin_start + arrow->get_width());
					} else {
						arrow_position.x = margin_start;
					}
					arrow_position.y = (header_height - arrow->get_height()) / 2;
					if (can_click_unfold) {
						draw_texture(arrow, arrow_position, Color(1, 1, 1, header_hover ? 1.0 : 0.85));
					}
					margin_start += arrow->get_width() + theme_cache.horizontal_separation;
				}

				Ref<Font> font = theme_cache.bold_font;
				int font_size = theme_cache.bold_font_size;
				Color font_color = theme_cache.font_color;

				Ref<Font> light_font = theme_cache.light_font;
				int light_font_size = theme_cache.light_font_size;

				// - Keying
				Ref<Texture2D> key = theme_cache.icon_gui_animation_key;
				if (keying && key.is_valid()) {
					Point2 key_position;
					key_position.x = rtl ? margin_end + theme_cache.padding_size / 2 : (get_size().width - key->get_width() - margin_end - theme_cache.padding_size / 2);
					keying_rect = Rect2(key_position.x - theme_cache.padding_size / 2, 0, key->get_width() + theme_cache.padding_size, header_height);

					Color key_color(1, 1, 1);
					if (keying_hover) {
						key_color.r *= 1.2;
						key_color.g *= 1.2;
						key_color.b *= 1.2;

						draw_style_box(theme_cache.icon_hover, keying_rect);
					}
					key_position.y = (header_height - key->get_height()) / 2;

					draw_texture(key, key_position, key_color);
					margin_end += keying_rect.size.width + theme_cache.horizontal_separation;
				} else {
					keying_rect = Rect2();
				}

				// - Checkbox.
				Ref<Texture2D> checkbox = _get_checkbox();
				if (checkbox.is_valid()) {
					const String checkbox_text = TTR("On");
					Size2 label_size = light_font->get_string_size(checkbox_text, HORIZONTAL_ALIGNMENT_LEFT, -1.0f, light_font_size);
					Point2 checkbox_position;
					Point2 label_position;
					if (rtl) {
						label_position.x = margin_end;
						checkbox_position.x = margin_end + label_size.width + 2 * EDSCALE;
					} else {
						label_position.x = get_size().width - (margin_end + label_size.width);
						checkbox_position.x = label_position.x - checkbox->get_width() - 2 * EDSCALE;
					}
					checkbox_position.y = (header_height - checkbox->get_height()) / 2;
					label_position.y = light_font->get_ascent(light_font_size) + (header_height - light_font->get_height(light_font_size)) / 2;

					check_rect = Rect2(checkbox_position.x, 0, checkbox->get_width() + label_size.width + 2 * EDSCALE, header_height);

					Color check_font_color = font_color;
					Color checkbox_color(1, 1, 1);
					if (check_hover) {
						checkbox_color.r *= 1.2;
						checkbox_color.g *= 1.2;
						checkbox_color.b *= 1.2;
						check_font_color = checked ? theme_cache.font_hover_pressed_color : theme_cache.font_hover_color;
					} else if (checked) {
						check_font_color = theme_cache.font_pressed_color;
					}

					draw_texture(checkbox, checkbox_position, checkbox_color);
					draw_string(light_font, label_position, checkbox_text, HORIZONTAL_ALIGNMENT_LEFT, -1.0f, light_font_size, check_font_color, TextServer::JUSTIFICATION_NONE);
					margin_end += label_size.width + checkbox->get_width() + 6 * EDSCALE;
				} else {
					check_rect = Rect2();
				}

				// - Revert.
				const Ref<Texture2D> &revert = theme_cache.icon_gui_revert;
				if (can_revert && revert.is_valid()) {
					Point2 revert_position;
					revert_position.x = rtl ? margin_end + theme_cache.padding_size / 2 : (get_size().width - revert->get_width() - margin_end - theme_cache.padding_size / 2);
					revert_rect = Rect2(revert_position.x - theme_cache.padding_size / 2, 0, revert->get_width() + theme_cache.padding_size, header_height);

					Color revert_color(1, 1, 1);
					if (revert_hover) {
						revert_color.r *= 1.2;
						revert_color.g *= 1.2;
						revert_color.b *= 1.2;

						draw_style_box(theme_cache.icon_hover, revert_rect);
					}

					revert_position.y = (header_height - revert->get_height()) / 2;

					draw_texture(revert, revert_position, revert_color);
					margin_end += revert_rect.size.width + theme_cache.horizontal_separation;
				} else {
					revert_rect = Rect2();
				}

				int available = get_size().width - (margin_start + margin_end);

				// - Count of revertable properties.
				String num_revertable_str;
				int num_revertable_width = 0;

				bool folded = (foldable || !checkbox_only) && !vbox->is_visible();
				if (folded && revertable_properties.size()) {
					int label_width = theme_cache.bold_font->get_string_size(label, HORIZONTAL_ALIGNMENT_LEFT, available, theme_cache.bold_font_size, TextServer::JUSTIFICATION_KASHIDA | TextServer::JUSTIFICATION_CONSTRAIN_ELLIPSIS).x;

					// Can we fit the long version of the revertable count text?
					num_revertable_str = vformat(TTRN("(%d change)", "(%d changes)", revertable_properties.size()), revertable_properties.size());
					num_revertable_width = light_font->get_string_size(num_revertable_str, HORIZONTAL_ALIGNMENT_LEFT, -1.0f, light_font_size, TextServer::JUSTIFICATION_NONE).x;
					if (label_width + outer_margin + num_revertable_width > available) {
						// We'll have to use the short version.
						num_revertable_str = vformat("(%d)", revertable_properties.size());
						num_revertable_width = light_font->get_string_size(num_revertable_str, HORIZONTAL_ALIGNMENT_LEFT, -1.0f, light_font_size, TextServer::JUSTIFICATION_NONE).x;
					}

					float text_offset_y = light_font->get_ascent(light_font_size) + (header_height - light_font->get_height(light_font_size)) / 2;
					Point2 text_offset = Point2(margin_end, text_offset_y).round();
					if (!rtl) {
						text_offset.x = get_size().width - (text_offset.x + num_revertable_width);
					}
					draw_string(light_font, text_offset, num_revertable_str, HORIZONTAL_ALIGNMENT_LEFT, -1.0f, light_font_size, theme_cache.font_disabled_color, TextServer::JUSTIFICATION_NONE);
					margin_end += num_revertable_width + outer_margin;
					available -= num_revertable_width + outer_margin;
				}

				// - Label.
				float text_offset_y = font->get_ascent(font_size) + (header_height - font->get_height(font_size)) / 2;
				Point2 text_offset = Point2(margin_start, text_offset_y).round();
				if (rtl) {
					text_offset.x = margin_end;
				}
				if (!EditorProperty::get_property_warning(object, related_enable_property).is_empty()) {
					font_color = theme_cache.warning_color;
				}
				const Color string_color = header_hover ? theme_cache.font_hover_mono_color : font_color;
				HorizontalAlignment text_align = rtl ? HORIZONTAL_ALIGNMENT_RIGHT : HORIZONTAL_ALIGNMENT_LEFT;
				draw_string(font, text_offset, label, text_align, available, font_size, string_color, TextServer::JUSTIFICATION_KASHIDA | TextServer::JUSTIFICATION_CONSTRAIN_ELLIPSIS);
			}

			// Draw section indentation.
			if (section_indent_style.is_valid() && section_indent > 0) {
				Rect2 indent_rect = Rect2(Vector2(), Vector2(indent_depth * section_indent_size, get_size().height));
				if (rtl) {
					indent_rect.position.x = get_size().width - section_indent + section_indent_style->get_margin(SIDE_RIGHT);
				} else {
					indent_rect.position.x = section_indent_style->get_margin(SIDE_LEFT);
				}
				draw_style_box(section_indent_style, indent_rect);
			}
		} break;

		case NOTIFICATION_DRAG_BEGIN: {
			dropping_for_unfold = true;
		} break;

		case NOTIFICATION_DRAG_END: {
			dropping_for_unfold = false;
		} break;

		case NOTIFICATION_MOUSE_ENTER: {
			if (dropping_for_unfold) {
				dropping_unfold_timer->start();
			}
			queue_redraw();
		} break;

		case NOTIFICATION_MOUSE_EXIT_SELF:
		case NOTIFICATION_MOUSE_EXIT: {
			if (dropping_for_unfold) {
				dropping_unfold_timer->stop();
			}

			if (header_hover || revert_hover || check_hover || keying_hover) {
				header_hover = false;
				revert_hover = false;
				check_hover = false;
				keying_hover = false;
				queue_redraw();
			}
		} break;

		case EditorSettings::NOTIFICATION_EDITOR_SETTINGS_CHANGED: {
			if (EditorSettings::get_singleton()->check_changed_settings_in_group("interface/editor/timers")) {
				dropping_unfold_timer->set_wait_time(EDITOR_GET("interface/editor/timers/dragging_hover_wait_seconds"));
			}
		} break;
	}
}

Size2 EditorInspectorSection::get_minimum_size() const {
	Size2 ms;
	for (int i = 0; i < get_child_count(); i++) {
		Control *c = as_sortable_control(get_child(i));
		if (!c) {
			continue;
		}
		Size2 minsize = c->get_combined_minimum_size();
		ms = ms.max(minsize);
	}

	if (theme_cache.font.is_valid()) {
		ms.height += theme_cache.font->get_height(theme_cache.font_size) + theme_cache.vertical_separation;
		ms.width += theme_cache.inspector_margin;
	}

	if (indent_depth > 0 && theme_cache.indent_size > 0) {
		ms.width += indent_depth * theme_cache.indent_size;
	}
	if (indent_depth > 0 && theme_cache.indent_box.is_valid()) {
		ms.width += theme_cache.indent_box->get_margin(SIDE_LEFT) + theme_cache.indent_box->get_margin(SIDE_RIGHT);
	}

	return ms;
}

EditorInspector *EditorInspectorSection::_get_parent_inspector() const {
	Node *parent = get_parent();
	while (parent) {
		EditorInspector *ei = Object::cast_to<EditorInspector>(parent);
		if (ei) {
			return ei;
		}
		parent = parent->get_parent();
	}
	return nullptr;
}

Control *EditorInspectorSection::make_custom_tooltip(const String &p_text) const {
	if (!checkable) {
		return Container::make_custom_tooltip(p_text);
	}

	String symbol;
	String prologue;

	const String custom_warning = EditorProperty::get_property_warning(object, related_enable_property);
	if (!custom_warning.is_empty()) {
		prologue = "[b][color=" + theme_cache.warning_color.to_html(false) + "]" + custom_warning + "[/color][/b]";
	}

	symbol = p_text;

	const EditorInspector *inspector = _get_parent_inspector();
	if (inspector) {
		const String custom_description = inspector->get_custom_property_description(p_text);
		if (!custom_description.is_empty()) {
			if (!prologue.is_empty()) {
				prologue += '\n';
			}
			prologue += custom_description;
		}
	}

	if (!symbol.is_empty() || !prologue.is_empty()) {
		return EditorHelpBitTooltip::make_tooltip(const_cast<EditorInspectorSection *>(this), symbol, prologue);
	}

	return nullptr;
}

void EditorInspectorSection::setup(const String &p_section, const String &p_label, Object *p_object, const Color &p_bg_color, bool p_foldable, int p_indent_depth, int p_level) {
	section = p_section;
	label = p_label;
	object = p_object;
	bg_color = p_bg_color;
	foldable = p_foldable;
	indent_depth = p_indent_depth;
	level = p_level;

	_test_unfold();

	if (foldable) {
		if (_should_auto_unfold(object->get_class())) {
			object->editor_set_section_unfold(section, true);
		}

		if (object->editor_is_section_unfolded(section)) {
			vbox->show();
		} else {
			vbox->hide();
		}
	}
}

void EditorInspectorSection::gui_input(const Ref<InputEvent> &p_event) {
	ERR_FAIL_COND(p_event.is_null());
	bool can_click_unfold = vbox->get_child_count(false) != 0 && !(!checkbox_only && checkable && !checked);

	Ref<InputEventMouseMotion> mm = p_event;
	if (mm.is_valid()) {
		Vector2 mpos = mm->get_position();

		bool new_revert_hover = revert_rect.has_point(mpos);
		if (new_revert_hover != revert_hover) {
			revert_hover = new_revert_hover;
			queue_redraw();
		}

		bool new_check_hover = check_rect.has_point(mpos);
		if (new_check_hover != check_hover) {
			check_hover = new_check_hover;
			queue_redraw();
		}

		bool new_keying_hover = keying_rect.has_point(mpos);
		if (new_keying_hover != keying_hover) {
			keying_hover = new_keying_hover;
			queue_redraw();
		}

		bool new_header_hover = foldable && can_click_unfold && (get_local_mouse_position().y < _get_header_height());
		if (new_header_hover != header_hover) {
			header_hover = new_header_hover;
			queue_redraw();
		}
	}

	Ref<InputEventKey> k = p_event;
	if (k.is_valid() && k->is_pressed()) {
		if (foldable && can_click_unfold && k->is_action("ui_accept", true)) {
			accept_event();

			bool should_unfold = !object->editor_is_section_unfolded(section);
			if (should_unfold) {
				unfold();
			} else {
				fold();
			}
		}
	}

	Ref<InputEventMouseButton> mb = p_event;
	if (mb.is_valid() && mb->is_pressed() && mb->get_button_index() == MouseButton::LEFT) {
		Vector2 pos = mb->get_position();

		if (object->editor_is_section_unfolded(section)) {
			int header_height = _get_header_height();

			if (pos.y >= header_height) {
				return;
			}
		}

		accept_event();

		bool is_valid_revert = false;
		if (can_revert && revert_rect.has_point(pos)) {
			EditorPropertyRevert::get_property_revert_value(object, related_enable_property, &is_valid_revert);
			ERR_FAIL_COND(!is_valid_revert);
		}
		if (is_valid_revert || (checkable && check_rect.has_point(pos))) {
			checked = !checked;
			emit_signal(SNAME("section_toggled_by_user"), related_enable_property, checked);
			if (checked) {
				unfold();
			} else if (!checkbox_only) {
				vbox->hide();
			}
		} else if (keying && keying_rect.has_point(pos)) {
			emit_signal(SNAME("property_keyed"), related_enable_property, false);
		} else if (foldable) {
			bool should_unfold = can_click_unfold && !object->editor_is_section_unfolded(section);
			if (should_unfold) {
				unfold();
			} else {
				fold();
			}
		}
	} else if (mb.is_valid() && mb->is_pressed() && mb->get_button_index() == MouseButton::RIGHT) {
		accept_event();
		_update_popup();
		menu->set_position(get_screen_position() + get_local_mouse_position());
		menu->reset_size();
		menu->popup();
	} else if (mb.is_valid() && !mb->is_pressed()) {
		queue_redraw();
	}
}

String EditorInspectorSection::get_section() const {
	return section;
}

VBoxContainer *EditorInspectorSection::get_vbox() {
	return vbox;
}

void EditorInspectorSection::_accessibility_action_collapse(const Variant &p_data) {
	fold();
}

void EditorInspectorSection::_accessibility_action_expand(const Variant &p_data) {
	unfold();
}

void EditorInspectorSection::unfold() {
	if ((!foldable && !checkable) || (!checkbox_only && checkable && !checked)) {
		return;
	}

	_test_unfold();

	if (foldable) {
		object->editor_set_section_unfold(section, true);
	}

	vbox->show();
	queue_redraw();
}

void EditorInspectorSection::fold() {
	if (!foldable || !vbox_added) {
		return;
	}

	object->editor_set_section_unfold(section, false);
	vbox->hide();
	queue_redraw();
}

void EditorInspectorSection::set_bg_color(const Color &p_bg_color) {
	bg_color = p_bg_color;
	queue_redraw();
}

void EditorInspectorSection::set_keying(bool p_keying) {
	if (keying == (checkable && p_keying)) {
		return;
	}

	keying = checkable && p_keying;
	if (checkable) {
		queue_redraw();
	}
}

void EditorInspectorSection::reset_timer() {
	if (dropping_for_unfold && !dropping_unfold_timer->is_stopped()) {
		dropping_unfold_timer->start();
	}
}

void EditorInspectorSection::set_checkable(const String &p_related_check_property, bool p_checkbox_only, bool p_checked) {
	if (checkable == !p_related_check_property.is_empty()) {
		return;
	}

	checkbox_only = p_checkbox_only;
	checkable = !p_related_check_property.is_empty();
	checked = p_checked;
	related_enable_property = p_related_check_property;

	if (InspectorDock::get_singleton()) {
		if (checkable) {
			InspectorDock::get_inspector_singleton()->connect("property_edited", callable_mp(this, &EditorInspectorSection::_property_edited));
		} else {
			InspectorDock::get_inspector_singleton()->disconnect("property_edited", callable_mp(this, &EditorInspectorSection::_property_edited));
		}
	}

	if (!checkbox_only && checkable && !checked) {
		vbox->hide();
	}

	queue_redraw();
}

void EditorInspectorSection::set_checked(bool p_checked) {
	if (checked == p_checked) {
		return;
	}

	checked = p_checked;
	if (!checkbox_only && checkable && !checked) {
		vbox->hide();
	} else if (!checkbox_only) {
		unfold();
	}

	queue_redraw();
}

void EditorInspectorSection::set_doc_path(const String &p_doc_path) {
	doc_path = p_doc_path;
}

bool EditorInspectorSection::has_revertable_properties() const {
	return !revertable_properties.is_empty();
}

void EditorInspectorSection::property_can_revert_changed(const String &p_path, bool p_can_revert) {
	bool had_revertable_properties = has_revertable_properties();
	if (p_can_revert) {
		revertable_properties.insert(p_path);
	} else {
		revertable_properties.erase(p_path);
	}
	if (has_revertable_properties() != had_revertable_properties) {
		queue_redraw();
	}
}

void EditorInspectorSection::_property_edited(const String &p_property) {
	if (!related_enable_property.is_empty() && p_property == related_enable_property) {
		update_property();
	}
}

void EditorInspectorSection::update_property() {
	if (!checkable) {
		return;
	}

	bool valid = false;
	Variant value_checked = object->get(related_enable_property, &valid);

	if (valid) {
		set_checked(value_checked.operator bool());

		bool new_can_revert = EditorPropertyRevert::can_property_revert(object, related_enable_property, &value_checked);
		if (new_can_revert != can_revert) {
			can_revert = new_can_revert;
			queue_redraw();
		}
	}
}

void EditorInspectorSection::_update_popup() {
	if (menu) {
		menu->clear();
	} else {
		menu = memnew(PopupMenu);
		add_child(menu);
		menu->connect(SceneStringName(id_pressed), callable_mp(this, &EditorInspectorSection::menu_option));
	}

	if (checkable) {
		menu->add_icon_item(theme_cache.icon_copy, TTRC("Copy Value"), MENU_COPY_VALUE);
		menu->add_icon_item(theme_cache.icon_paste, TTRC("Paste Value"), MENU_PASTE_VALUE);
		menu->set_item_disabled(-1, EditorInspector::get_property_clipboard_type() != EditorInspector::PropertyClipboard::Type::PROPERTY);
		menu->add_icon_item(theme_cache.icon_copy_path, TTRC("Copy Property Path"), MENU_COPY_PROPERTY_PATH);
		menu->set_item_disabled(-1, related_enable_property.is_empty());
		menu->add_separator();
	}

	menu->add_icon_item(theme_cache.icon_copy, TTRC("Copy Section Values"), MENU_COPY_SECTION);
	menu->add_icon_item(theme_cache.icon_paste, TTRC("Paste Section Values"), MENU_PASTE_SECTION);
	menu->set_item_disabled(-1, EditorInspector::get_property_clipboard_type() != EditorInspector::PropertyClipboard::Type::SECTION);

	menu->add_separator();
	menu->add_check_item(TTRC("Auto Unfold for Nodes of the Same Class"), MENU_AUTO_UNFOLD_SAME_CLASS);
	menu->add_check_item(TTRC("Auto Unfold for Nodes of Any Class"), MENU_AUTO_UNFOLD_ANY_CLASS);
	menu->add_separator();
	menu->add_item(TTRC("Collapse Section on All Nodes"), MENU_COLLAPSE_SECTION_ON_ALL_NODES);

	if (can_revert) {
		menu->add_separator();
		menu->add_icon_item(theme_cache.icon_gui_revert, TTRC("Revert Value"), MENU_REVERT_VALUE);
	}
	if (!doc_path.is_empty() && ScriptEditor::get_singleton() && EditorNode::get_singleton()) {
		menu->add_separator();
		menu->add_icon_item(theme_cache.help_icon, TTRC("Open Documentation"), MENU_OPEN_DOCUMENTATION);

		menu->add_icon_item(theme_cache.icon_copy, TTRC("Copy Section Values"), MENU_COPY_VALUE);
		menu->add_icon_item(theme_cache.icon_paste, TTRC("Paste Section Values"), MENU_PASTE_VALUE);
	}

	menu->set_item_disabled(MENU_PASTE_VALUE, EditorInspector::get_property_clipboard_type() != EditorInspector::PropertyClipboard::Type::SECTION);
	int any_class_idx = menu->get_item_index(MENU_AUTO_UNFOLD_ANY_CLASS);
	if (any_class_idx != -1 && EditorSettings::get_singleton()) {
		PackedStringArray any_class_sections = EDITOR_GET("_interface/inspector/auto_unfold_any_class");
		bool any_class_active = any_class_sections.has(section);
		menu->set_item_checked(any_class_idx, any_class_active);

		Dictionary same_class_dict = EDITOR_GET("_interface/inspector/auto_unfold_same_class");
		bool same_class_active = false;
		String class_name = object->get_class();
		if (same_class_dict.has(class_name)) {
			PackedStringArray class_sections = same_class_dict[class_name];
			same_class_active = class_sections.has(section);
		}
		int same_class_idx = menu->get_item_index(MENU_AUTO_UNFOLD_SAME_CLASS);
		menu->set_item_checked(same_class_idx, same_class_active);

		if (any_class_active) {
			menu->set_item_disabled(same_class_idx, true);
			menu->set_item_tooltip(same_class_idx, TTR("This option is currently overridden by 'Auto Unfold Nodes of Any Class'."));
		} else {
			menu->set_item_disabled(same_class_idx, false);
			menu->set_item_tooltip(same_class_idx, String());
		}

		int collapse_idx = menu->get_item_index(MENU_COLLAPSE_SECTION_ON_ALL_NODES);
		if (collapse_idx != -1) {
			bool is_auto_active = (any_class_active || same_class_active);

			if (is_auto_active) {
				menu->set_item_disabled(collapse_idx, true);
				menu->set_item_tooltip(collapse_idx, TTR("Cannot Collapse while an Auto Unfold option is active."));
			} else {
				menu->set_item_disabled(collapse_idx, false);
				menu->set_item_tooltip(collapse_idx, String());
			}
		}
	}
}

void EditorInspectorSection::menu_option(int p_option) {
	switch (p_option) {
		case MENU_COPY_VALUE: {
			EditorInspector::set_property_clipboard(EditorInspector::PropertyClipboard::Type::PROPERTY, object->get(related_enable_property));
		} break;

		case MENU_PASTE_VALUE: {
			if (EditorInspector::get_property_clipboard_type() != EditorInspector::PropertyClipboard::Type::PROPERTY) {
				return;
			}

			checked = EditorInspector::get_property_clipboard_value();
			emit_signal(SNAME("section_toggled_by_user"), related_enable_property, checked);
			if (checked) {
				unfold();
			} else if (!checkbox_only) {
				vbox->hide();
			}
		} break;

		case MENU_COPY_PROPERTY_PATH: {
			DisplayServer::get_singleton()->clipboard_set(related_enable_property);
		} break;

		case MENU_COPY_SECTION: {
			Dictionary clipboard;
			for (const EditorProperty *property : section_properties) {
				clipboard[property->get_edited_property()] = property->get_edited_property_value();
			}
			EditorInspector::set_property_clipboard(EditorInspector::PropertyClipboard::Type::SECTION, clipboard);
		} break;

		case MENU_PASTE_SECTION: {
			if (EditorInspector::get_property_clipboard_type() != EditorInspector::PropertyClipboard::Type::SECTION) {
				break;
			}
			const Dictionary clipboard = EditorInspector::get_property_clipboard_value();

			EditorUndoRedoManager *ur = EditorUndoRedoManager::get_singleton();
			ur->create_action(TTR("Paste section properties"));
			for (EditorProperty *property : section_properties) {
				if (property->is_read_only()) {
					continue;
				}
				const StringName &property_name = property->get_edited_property();
				if (clipboard.has(property_name)) {
					ur->add_do_property(property->get_edited_object(), property_name, clipboard[property_name]);
					ur->add_undo_property(property->get_edited_object(), property_name, property->get_edited_property_value());
				}
			}
			ur->commit_action();
		} break;

		case MENU_REVERT_VALUE: {
			bool is_valid_revert = false;
			Variant revert_value = EditorPropertyRevert::get_property_revert_value(object, related_enable_property, &is_valid_revert);
			ERR_FAIL_COND(!is_valid_revert);
			checked = revert_value;
			emit_signal(SNAME("section_toggled_by_user"), related_enable_property, revert_value);
			if (checked) {
				unfold();
			} else if (!checkbox_only) {
				vbox->hide();
			}
		} break;

		case MENU_OPEN_DOCUMENTATION: {
			ScriptEditor::get_singleton()->goto_help(doc_path);
			ScriptEditor::get_singleton()->focus_editor();
		} break;
		case MENU_AUTO_UNFOLD_ANY_CLASS:
		case MENU_AUTO_UNFOLD_SAME_CLASS:
			_toggle_auto_unfold(p_option);
			break;
		case MENU_COLLAPSE_SECTION_ON_ALL_NODES: {
			if (!Object::cast_to<Node>(object)) {
				break;
			}

			TypedArray<Node> open_roots = EditorInterface::get_singleton()->get_open_scene_roots();
			for (int i = 0; i < open_roots.size(); ++i) {
				Node *scene_root = Object::cast_to<Node>(open_roots[i]);
				if (scene_root) {
					_collapse_section_recursive(scene_root);
					callable_mp(EditorInterface::get_singleton()->get_inspector(), &EditorInspector::update_tree).call_deferred();
				}
			}
		} break;
	}
}

void EditorInspectorSection::_bind_methods() {
	ClassDB::bind_method(D_METHOD("setup", "section", "label", "object", "bg_color", "foldable", "indent_depth", "level"), &EditorInspectorSection::setup, DEFVAL(0), DEFVAL(1));
	ClassDB::bind_method(D_METHOD("get_vbox"), &EditorInspectorSection::get_vbox);
	ClassDB::bind_method(D_METHOD("unfold"), &EditorInspectorSection::unfold);
	ClassDB::bind_method(D_METHOD("fold"), &EditorInspectorSection::fold);

	ADD_SIGNAL(MethodInfo("section_toggled_by_user", PropertyInfo(Variant::STRING_NAME, "property"), PropertyInfo(Variant::BOOL, "value")));
	ADD_SIGNAL(MethodInfo("property_keyed", PropertyInfo(Variant::STRING_NAME, "property")));
}

EditorInspectorSection::EditorInspectorSection() {
	set_focus_mode(FOCUS_ACCESSIBILITY);

	vbox = memnew(VBoxContainer);
	vbox->set_theme_type_variation(SNAME("EditorPropertyContainer"));

	dropping_unfold_timer = memnew(Timer);
	dropping_unfold_timer->set_wait_time(EDITOR_GET("interface/editor/timers/dragging_hover_wait_seconds"));
	dropping_unfold_timer->set_one_shot(true);
	add_child(dropping_unfold_timer);
	dropping_unfold_timer->connect("timeout", callable_mp(this, &EditorInspectorSection::unfold));
}

EditorInspectorSection::~EditorInspectorSection() {
	if (!vbox_added) {
		memdelete(vbox);
	}

	if (checkable && InspectorDock::get_singleton()) {
		InspectorDock::get_inspector_singleton()->disconnect("property_edited", callable_mp(this, &EditorInspectorSection::_property_edited));
	}
}

////////////////////////////////////////////////
////////////////////////////////////////////////

int EditorInspectorArray::_get_array_count() {
	if (mode == MODE_USE_MOVE_ARRAY_ELEMENT_FUNCTION) {
		List<PropertyInfo> object_property_list;
		object->get_property_list(&object_property_list);
		return _extract_properties_as_array(object_property_list).size();
	} else if (mode == MODE_USE_COUNT_PROPERTY) {
		bool valid;
		int count_val = object->get(count_property, &valid);
		ERR_FAIL_COND_V_MSG(!valid, 0, vformat("%s is not a valid property to be used as array count.", count_property));
		return count_val;
	}
	return 0;
}

void EditorInspectorArray::_add_button_pressed() {
	_move_element(-1, -1);
}

void EditorInspectorArray::_paginator_page_changed(int p_page) {
	emit_signal("page_change_request", p_page);
}

void EditorInspectorArray::_rmb_popup_id_pressed(int p_id) {
	switch (p_id) {
		case OPTION_MOVE_UP:
			if (popup_array_index_pressed > 0) {
				_move_element(popup_array_index_pressed, popup_array_index_pressed - 1);
			}
			break;
		case OPTION_MOVE_DOWN:
			if (popup_array_index_pressed < count - 1) {
				_move_element(popup_array_index_pressed, popup_array_index_pressed + 2);
			}
			break;
		case OPTION_NEW_BEFORE:
			_move_element(-1, popup_array_index_pressed);
			break;
		case OPTION_NEW_AFTER:
			_move_element(-1, popup_array_index_pressed + 1);
			break;
		case OPTION_REMOVE:
			_move_element(popup_array_index_pressed, -1);
			break;
		case OPTION_CLEAR_ARRAY:
			_clear_array();
			break;
		case OPTION_RESIZE_ARRAY:
			new_size_spin_box->set_value(count);
			resize_dialog->get_ok_button()->set_disabled(true);
			resize_dialog->popup_centered(Size2(250, 0) * EDSCALE);
			new_size_spin_box->get_line_edit()->grab_focus();
			new_size_spin_box->get_line_edit()->select_all();
			break;
		default:
			break;
	}
}

void EditorInspectorArray::_control_dropping_draw() {
	int drop_position = _drop_position();

	if (dropping && drop_position >= 0) {
		Vector2 from;
		Vector2 to;
		if (drop_position < elements_vbox->get_child_count()) {
			Transform2D xform = Object::cast_to<Control>(elements_vbox->get_child(drop_position))->get_transform();
			from = xform.xform(Vector2());
			to = xform.xform(Vector2(elements_vbox->get_size().x, 0));
		} else {
			Control *child = Object::cast_to<Control>(elements_vbox->get_child(drop_position - 1));
			Transform2D xform = child->get_transform();
			from = xform.xform(Vector2(0, child->get_size().y));
			to = xform.xform(Vector2(elements_vbox->get_size().x, child->get_size().y));
		}
		Color color = get_theme_color(SNAME("accent_color"), EditorStringName(Editor));
		control_dropping->draw_line(from, to, color, 2);
	}
}

void EditorInspectorArray::_vbox_visibility_changed() {
	control_dropping->set_visible(vbox->is_visible_in_tree());
}

void EditorInspectorArray::_panel_draw(int p_index) {
	ERR_FAIL_INDEX(p_index, (int)array_elements.size());

	Ref<StyleBox> style = get_theme_stylebox(SNAME("Focus"), EditorStringName(EditorStyles));
	if (style.is_null()) {
		return;
	}
	if (array_elements[p_index].panel->has_focus(true)) {
		array_elements[p_index].panel->draw_style_box(style, Rect2(Vector2(), array_elements[p_index].panel->get_size()));
	}
}

void EditorInspectorArray::_panel_gui_focus(int p_index) {
	array_elements[p_index].panel->queue_redraw();
	selected = p_index;
}

void EditorInspectorArray::_panel_gui_unfocus(int p_index) {
	array_elements[p_index].panel->queue_redraw();
	if (selected == p_index) {
		selected = -1;
	}
}

void EditorInspectorArray::_panel_gui_input(Ref<InputEvent> p_event, int p_index) {
	ERR_FAIL_INDEX(p_index, (int)array_elements.size());

	if (read_only) {
		return;
	}

	Ref<InputEventKey> key_ref = p_event;
	if (key_ref.is_valid()) {
		const InputEventKey &key = **key_ref;

		if (array_elements[p_index].panel->has_focus() && key.is_pressed() && key.get_keycode() == Key::KEY_DELETE) {
			_move_element(begin_array_index + p_index, -1);
			array_elements[p_index].panel->accept_event();
		}
	}

	Ref<InputEventMouseButton> mb = p_event;
	if (mb.is_valid()) {
		if (movable && mb->get_button_index() == MouseButton::RIGHT) {
			array_elements[p_index].panel->accept_event();
			popup_array_index_pressed = begin_array_index + p_index;
			rmb_popup->set_item_disabled(OPTION_MOVE_UP, popup_array_index_pressed == 0);
			rmb_popup->set_item_disabled(OPTION_MOVE_DOWN, popup_array_index_pressed == count - 1);
			rmb_popup->set_position(array_elements[p_index].panel->get_screen_position() + mb->get_position());
			rmb_popup->reset_size();
			rmb_popup->popup();
		}
	}
}

void EditorInspectorArray::show_menu(int p_index, const Vector2 &p_offset) {
	popup_array_index_pressed = begin_array_index + p_index;
	rmb_popup->set_item_disabled(OPTION_MOVE_UP, popup_array_index_pressed == 0);
	rmb_popup->set_item_disabled(OPTION_MOVE_DOWN, popup_array_index_pressed == count - 1);
	rmb_popup->set_position(get_screen_position() + p_offset);
	rmb_popup->reset_size();
	rmb_popup->popup();
}

void EditorInspectorArray::_move_element(int p_element_index, int p_to_pos) {
	String action_name;
	if (p_element_index < 0) {
		action_name = vformat(TTR("Add element to property array with prefix %s."), array_element_prefix);
	} else if (p_to_pos < 0) {
		action_name = vformat(TTR("Remove element %d from property array with prefix %s."), p_element_index, array_element_prefix);
	} else {
		action_name = vformat(TTR("Move element %d to position %d in property array with prefix %s."), p_element_index, p_to_pos, array_element_prefix);
	}
	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	undo_redo->create_action(action_name);
	if (mode == MODE_USE_MOVE_ARRAY_ELEMENT_FUNCTION) {
		// Call the function.
		Callable move_function = EditorNode::get_editor_data().get_move_array_element_function(object->get_class_name());
		if (move_function.is_valid()) {
			move_function.call(undo_redo, object, array_element_prefix, p_element_index, p_to_pos);
		} else {
			WARN_PRINT(vformat("Could not find a function to move arrays elements for class %s. Register a move element function using EditorData::add_move_array_element_function", object->get_class_name()));
		}
	} else if (mode == MODE_USE_COUNT_PROPERTY) {
		ERR_FAIL_COND(p_to_pos < -1 || p_to_pos > count);

		if (!swap_method.is_empty()) {
			ERR_FAIL_COND(!object->has_method(swap_method));

			// Swap method was provided, use it.
			if (p_element_index < 0) {
				// Add an element at position
				undo_redo->add_do_property(object, count_property, count + 1);
				if (p_to_pos >= 0) {
					for (int i = count; i > p_to_pos; i--) {
						undo_redo->add_do_method(object, swap_method, i, i - 1);
					}
					for (int i = p_to_pos; i < count; i++) {
						undo_redo->add_undo_method(object, swap_method, i, i + 1);
					}
				}
				undo_redo->add_undo_property(object, count_property, count);

			} else if (p_to_pos < 0) {
				if (count > 0) {
					// Remove element at position
					undo_redo->add_undo_property(object, count_property, count);

					List<PropertyInfo> object_property_list;
					object->get_property_list(&object_property_list);

					for (int i = p_element_index; i < count - 1; i++) {
						undo_redo->add_do_method(object, swap_method, i, i + 1);
					}

					for (int i = count; i > p_element_index; i--) {
						undo_redo->add_undo_method(object, swap_method, i, i - 1);
					}

					String erase_prefix = String(array_element_prefix) + itos(p_element_index);

					for (const PropertyInfo &E : object_property_list) {
						if (E.name.begins_with(erase_prefix)) {
							undo_redo->add_undo_property(object, E.name, object->get(E.name));
						}
					}

					undo_redo->add_do_property(object, count_property, count - 1);
				}
			} else {
				if (p_to_pos > p_element_index) {
					p_to_pos--;
				}

				if (p_to_pos < p_element_index) {
					for (int i = p_element_index; i > p_to_pos; i--) {
						undo_redo->add_do_method(object, swap_method, i, i - 1);
					}
					for (int i = p_to_pos; i < p_element_index; i++) {
						undo_redo->add_undo_method(object, swap_method, i, i + 1);
					}
				} else if (p_to_pos > p_element_index) {
					for (int i = p_element_index; i < p_to_pos; i++) {
						undo_redo->add_do_method(object, swap_method, i, i + 1);
					}

					for (int i = p_to_pos; i > p_element_index; i--) {
						undo_redo->add_undo_method(object, swap_method, i, i - 1);
					}
				}
			}
		} else {
			// Use standard properties.
			List<PropertyInfo> object_property_list;
			object->get_property_list(&object_property_list);

			Array properties_as_array = _extract_properties_as_array(object_property_list);
			properties_as_array.resize(count);

			// For undoing things
			undo_redo->add_undo_property(object, count_property, properties_as_array.size());
			for (int i = 0; i < (int)properties_as_array.size(); i++) {
				Dictionary d = Dictionary(properties_as_array[i]);
				for (const KeyValue<Variant, Variant> &kv : d) {
					undo_redo->add_undo_property(object, vformat(kv.key, i), kv.value);
				}
			}

			if (p_element_index < 0) {
				// Add an element.
				properties_as_array.insert(p_to_pos < 0 ? properties_as_array.size() : p_to_pos, Dictionary());
			} else if (p_to_pos < 0) {
				// Delete the element.
				properties_as_array.remove_at(p_element_index);
			} else {
				// Move the element.
				properties_as_array.insert(p_to_pos, properties_as_array[p_element_index].duplicate());
				properties_as_array.remove_at(p_to_pos < p_element_index ? p_element_index + 1 : p_element_index);
			}

			// Change the array size then set the properties.
			undo_redo->add_do_property(object, count_property, properties_as_array.size());
			for (int i = 0; i < (int)properties_as_array.size(); i++) {
				Dictionary d = properties_as_array[i];
				for (const KeyValue<Variant, Variant> &kv : d) {
					undo_redo->add_do_property(object, vformat(kv.key, i), kv.value);
				}
			}
		}
	}
	undo_redo->commit_action();

	// Handle page change and update counts.
	if (p_element_index < 0) {
		int added_index = p_to_pos < 0 ? count : p_to_pos;
		emit_signal(SNAME("page_change_request"), added_index / page_length);
		count += 1;
	} else if (p_to_pos < 0) {
		count -= 1;
		if (page == max_page && (MAX(0, count - 1) / page_length != max_page)) {
			emit_signal(SNAME("page_change_request"), max_page - 1);
		}
	} else if (p_to_pos == begin_array_index - 1) {
		emit_signal(SNAME("page_change_request"), page - 1);
	} else if (p_to_pos > end_array_index) {
		emit_signal(SNAME("page_change_request"), page + 1);
	}
	begin_array_index = page * page_length;
	end_array_index = MIN(count, (page + 1) * page_length);
	max_page = MAX(0, count - 1) / page_length;
}

void EditorInspectorArray::_clear_array() {
	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	undo_redo->create_action(vformat(TTR("Clear Property Array with Prefix %s"), array_element_prefix));
	if (mode == MODE_USE_MOVE_ARRAY_ELEMENT_FUNCTION) {
		for (int i = count - 1; i >= 0; i--) {
			// Call the function.
			Callable move_function = EditorNode::get_editor_data().get_move_array_element_function(object->get_class_name());
			if (move_function.is_valid()) {
				move_function.call(undo_redo, object, array_element_prefix, i, -1);
			} else {
				WARN_PRINT(vformat("Could not find a function to move arrays elements for class %s. Register a move element function using EditorData::add_move_array_element_function", object->get_class_name()));
			}
		}
	} else if (mode == MODE_USE_COUNT_PROPERTY) {
		List<PropertyInfo> object_property_list;
		object->get_property_list(&object_property_list);

		Array properties_as_array = _extract_properties_as_array(object_property_list);
		properties_as_array.resize(count);

		// For undoing things
		undo_redo->add_undo_property(object, count_property, count);
		for (int i = 0; i < (int)properties_as_array.size(); i++) {
			Dictionary d = Dictionary(properties_as_array[i]);
			for (const KeyValue<Variant, Variant> &kv : d) {
				undo_redo->add_undo_property(object, vformat(kv.key, i), kv.value);
			}
		}

		// Change the array size then set the properties.
		undo_redo->add_do_property(object, count_property, 0);
	}
	undo_redo->commit_action();

	// Handle page change and update counts.
	emit_signal(SNAME("page_change_request"), 0);
	count = 0;
	begin_array_index = 0;
	end_array_index = 0;
	max_page = 0;
}

void EditorInspectorArray::_resize_array(int p_size) {
	ERR_FAIL_COND(p_size < 0);
	if (p_size == count) {
		return;
	}

	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	undo_redo->create_action(vformat(TTR("Resize Property Array with Prefix %s"), array_element_prefix));
	if (p_size > count) {
		if (mode == MODE_USE_MOVE_ARRAY_ELEMENT_FUNCTION) {
			for (int i = count; i < p_size; i++) {
				// Call the function.
				Callable move_function = EditorNode::get_editor_data().get_move_array_element_function(object->get_class_name());
				if (move_function.is_valid()) {
					move_function.call(undo_redo, object, array_element_prefix, -1, -1);
				} else {
					WARN_PRINT(vformat("Could not find a function to move arrays elements for class %s. Register a move element function using EditorData::add_move_array_element_function", object->get_class_name()));
				}
			}
		} else if (mode == MODE_USE_COUNT_PROPERTY) {
			undo_redo->add_undo_property(object, count_property, count);
			undo_redo->add_do_property(object, count_property, p_size);
		}
	} else {
		if (mode == MODE_USE_MOVE_ARRAY_ELEMENT_FUNCTION) {
			for (int i = count - 1; i > p_size - 1; i--) {
				// Call the function.
				Callable move_function = EditorNode::get_editor_data().get_move_array_element_function(object->get_class_name());
				if (move_function.is_valid()) {
					move_function.call(undo_redo, object, array_element_prefix, i, -1);
				} else {
					WARN_PRINT(vformat("Could not find a function to move arrays elements for class %s. Register a move element function using EditorData::add_move_array_element_function", object->get_class_name()));
				}
			}
		} else if (mode == MODE_USE_COUNT_PROPERTY) {
			List<PropertyInfo> object_property_list;
			object->get_property_list(&object_property_list);

			Array properties_as_array = _extract_properties_as_array(object_property_list);
			properties_as_array.resize(count);

			// For undoing things
			undo_redo->add_undo_property(object, count_property, count);
			for (int i = count - 1; i > p_size - 1; i--) {
				Dictionary d = Dictionary(properties_as_array[i]);
				for (const KeyValue<Variant, Variant> &kv : d) {
					undo_redo->add_undo_property(object, vformat(kv.key, i), kv.value);
				}
			}

			// Change the array size then set the properties.
			undo_redo->add_do_property(object, count_property, p_size);
		}
	}
	undo_redo->commit_action();

	// Handle page change and update counts.
	emit_signal(SNAME("page_change_request"), 0);
	/*
	count = 0;
	begin_array_index = 0;
	end_array_index = 0;
	max_page = 0;
	*/
}

Array EditorInspectorArray::_extract_properties_as_array(const List<PropertyInfo> &p_list) {
	Array output;

	for (const PropertyInfo &pi : p_list) {
		if (!(pi.usage & PROPERTY_USAGE_EDITOR)) {
			continue;
		}

		if (pi.name.begins_with(array_element_prefix)) {
			String str = pi.name.trim_prefix(array_element_prefix);

			int to_char_index = 0;
			while (to_char_index < str.length()) {
				if (!is_digit(str[to_char_index])) {
					break;
				}
				to_char_index++;
			}
			if (to_char_index > 0) {
				int array_index = str.left(to_char_index).to_int();
				Error error = OK;
				if (array_index >= output.size()) {
					error = output.resize(array_index + 1);
				}
				if (error == OK) {
					String format_string = String(array_element_prefix) + "%d" + str.substr(to_char_index);
					Dictionary dict = output[array_index];
					dict[format_string] = object->get(pi.name);
					output[array_index] = dict;
				} else {
					WARN_PRINT(vformat("Array element %s has an index too high. Array allocation failed.", pi.name));
				}
			}
		}
	}
	return output;
}

int EditorInspectorArray::_drop_position() const {
	for (int i = 0; i < (int)array_elements.size(); i++) {
		const ArrayElement &ae = array_elements[i];

		Size2 size = ae.panel->get_size();
		Vector2 mp = ae.panel->get_local_mouse_position();

		if (Rect2(Vector2(), size).has_point(mp)) {
			if (mp.y < size.y / 2) {
				return i;
			} else {
				return i + 1;
			}
		}
	}
	return -1;
}

void EditorInspectorArray::_resize_dialog_confirmed() {
	if (int(new_size_spin_box->get_value()) == count) {
		return;
	}

	resize_dialog->hide();
	_resize_array(int(new_size_spin_box->get_value()));
}

void EditorInspectorArray::_new_size_spin_box_value_changed(float p_value) {
	resize_dialog->get_ok_button()->set_disabled(int(p_value) == count);
}

void EditorInspectorArray::_new_size_spin_box_text_submitted(const String &p_text) {
	_resize_dialog_confirmed();
}

void EditorInspectorArray::_setup() {
	// Setup counts.
	count = _get_array_count();
	begin_array_index = page * page_length;
	end_array_index = MIN(count, (page + 1) * page_length);
	max_page = MAX(0, count - 1) / page_length;
	array_elements.resize(MAX(0, end_array_index - begin_array_index));
	if (page < 0 || page > max_page) {
		page = CLAMP(page, 0, max_page);
		emit_signal("page_change_request", page);
	}

	Ref<Font> numbers_font;
	int numbers_min_w = 0;
	bool unresizable = is_const || read_only;

	if (numbered) {
		numbers_font = get_theme_font(SNAME("bold"), EditorStringName(EditorFonts));
		int digits_found = count;
		String test;
		while (digits_found) {
			test += "8";
			digits_found /= 10;
		}
		numbers_min_w = numbers_font->get_string_size(test).width;
	}

	for (int i = 0; i < (int)array_elements.size(); i++) {
		ArrayElement &ae = array_elements[i];

		// Panel and its hbox.
		ae.panel = memnew(ArrayPanelContainer);
		ae.panel->set_focus_mode(FOCUS_ALL);
		ae.panel->set_mouse_filter(MOUSE_FILTER_PASS);
		SET_DRAG_FORWARDING_GCD(ae.panel, EditorInspectorArray);

		int element_position = begin_array_index + i;
		String ae_name = vformat(TTR("Element %d: %s%d*"), element_position, array_element_prefix, element_position);

		ae.panel->set_meta("index", element_position);
		ae.panel->set_meta("name", ae_name);
		ae.panel->set_meta("element", this);
		ae.panel->set_tooltip_text(ae_name);
		ae.panel->connect(SceneStringName(focus_entered), callable_mp(this, &EditorInspectorArray::_panel_gui_focus).bind(i));
		ae.panel->connect(SceneStringName(focus_exited), callable_mp(this, &EditorInspectorArray::_panel_gui_unfocus).bind(i));
		ae.panel->connect(SceneStringName(draw), callable_mp(this, &EditorInspectorArray::_panel_draw).bind(i));
		ae.panel->connect(SceneStringName(gui_input), callable_mp(this, &EditorInspectorArray::_panel_gui_input).bind(i));
		ae.panel->add_theme_style_override(SceneStringName(panel), i % 2 ? odd_style : even_style);
		elements_vbox->add_child(ae.panel);

		ae.margin = memnew(MarginContainer);
		ae.margin->set_mouse_filter(MOUSE_FILTER_PASS);
		if (is_inside_tree()) {
			Size2 min_size = get_theme_stylebox(SNAME("Focus"), EditorStringName(EditorStyles))->get_minimum_size();
			ae.margin->begin_bulk_theme_override();
			ae.margin->add_theme_constant_override("margin_left", min_size.x / 2);
			ae.margin->add_theme_constant_override("margin_top", min_size.y / 2);
			ae.margin->add_theme_constant_override("margin_right", min_size.x / 2);
			ae.margin->add_theme_constant_override("margin_bottom", min_size.y / 2);
			ae.margin->end_bulk_theme_override();
		}
		ae.panel->add_child(ae.margin);

		ae.hbox = memnew(HBoxContainer);
		ae.hbox->set_h_size_flags(SIZE_EXPAND_FILL);
		ae.hbox->set_v_size_flags(SIZE_EXPAND_FILL);
		ae.margin->add_child(ae.hbox);

		// Move button.
		if (movable) {
			VBoxContainer *move_vbox = memnew(VBoxContainer);
			move_vbox->set_v_size_flags(SIZE_EXPAND_FILL);
			move_vbox->set_alignment(BoxContainer::ALIGNMENT_CENTER);
			ae.hbox->add_child(move_vbox);

			if (element_position > 0) {
				ae.move_up = memnew(Button);
				ae.move_up->set_accessibility_name(TTRC("Move Up"));
				ae.move_up->set_button_icon(get_editor_theme_icon(SNAME("MoveUp")));
				ae.move_up->connect(SceneStringName(pressed), callable_mp(this, &EditorInspectorArray::_move_element).bind(element_position, element_position - 1));
				move_vbox->add_child(ae.move_up);
			}

			ae.move_texture_rect = memnew(TextureRect);
			ae.move_texture_rect->set_stretch_mode(TextureRect::STRETCH_KEEP_CENTERED);
			ae.move_texture_rect->set_default_cursor_shape(Control::CURSOR_MOVE);

			if (is_inside_tree()) {
				ae.move_texture_rect->set_texture(get_editor_theme_icon(SNAME("DragHandle")));
			}
			move_vbox->add_child(ae.move_texture_rect);

			if (element_position < count - 1) {
				ae.move_down = memnew(Button);
				ae.move_down->set_accessibility_name(TTRC("Move Down"));
				ae.move_down->set_button_icon(get_editor_theme_icon(SNAME("MoveDown")));
				ae.move_down->connect(SceneStringName(pressed), callable_mp(this, &EditorInspectorArray::_move_element).bind(element_position, element_position + 2));
				move_vbox->add_child(ae.move_down);
			}
		}

		if (numbered) {
			ae.number = memnew(Label);
			ae.number->add_theme_font_override(SceneStringName(font), numbers_font);
			ae.number->set_custom_minimum_size(Size2(numbers_min_w, 0));
			ae.number->set_horizontal_alignment(HORIZONTAL_ALIGNMENT_RIGHT);
			ae.number->set_vertical_alignment(VERTICAL_ALIGNMENT_CENTER);
			ae.number->set_text(itos(element_position));
			ae.hbox->add_child(ae.number);
		}

		// Right vbox.
		ae.vbox = memnew(VBoxContainer);
		ae.vbox->set_h_size_flags(SIZE_EXPAND_FILL);
		ae.vbox->set_v_size_flags(SIZE_EXPAND_FILL);
		ae.hbox->add_child(ae.vbox);

		if (!unresizable) {
			ae.erase = memnew(Button);
			ae.erase->set_accessibility_name(TTRC("Remove"));
			ae.erase->set_button_icon(get_editor_theme_icon(SNAME("Remove")));
			ae.erase->set_v_size_flags(SIZE_SHRINK_CENTER);
			ae.erase->connect(SceneStringName(pressed), callable_mp(this, &EditorInspectorArray::_remove_item).bind(element_position));
			ae.hbox->add_child(ae.erase);
		}
	}

	// Hide/show the add button.
	add_button->set_visible(page == max_page && !unresizable);

	// Add paginator if there's more than 1 page.
	if (max_page > 0) {
		EditorPaginator *paginator = memnew(EditorPaginator);
		paginator->update(page, max_page);
		paginator->connect("page_changed", callable_mp(this, &EditorInspectorArray::_paginator_page_changed));
		vbox->add_child(paginator);
	}
}

void EditorInspectorArray::_remove_item(int p_index) {
	_move_element(p_index, -1);
}

Variant EditorInspectorArray::get_drag_data_fw(const Point2 &p_point, Control *p_from) {
	if (!movable) {
		return Variant();
	}
	int index = p_from->get_meta("index");
	Dictionary dict;
	dict["type"] = "property_array_element";
	dict["property_array_prefix"] = array_element_prefix;
	dict["index"] = index;

	return dict;
}

void EditorInspectorArray::drop_data_fw(const Point2 &p_point, const Variant &p_data, Control *p_from) {
	Dictionary dict = p_data;

	int to_drop = dict["index"];
	int drop_position = (p_point == Vector2(Math::INF, Math::INF)) ? selected : _drop_position();
	if (drop_position < 0) {
		return;
	}
	_move_element(to_drop, begin_array_index + drop_position);
}

bool EditorInspectorArray::can_drop_data_fw(const Point2 &p_point, const Variant &p_data, Control *p_from) const {
	if (!movable || read_only) {
		return false;
	}
	// First, update drawing.
	control_dropping->queue_redraw();

	if (p_data.get_type() != Variant::DICTIONARY) {
		return false;
	}
	Dictionary dict = p_data;
	int drop_position = (p_point == Vector2(Math::INF, Math::INF)) ? selected : _drop_position();
	if (!dict.has("type") || dict["type"] != "property_array_element" || String(dict["property_array_prefix"]) != array_element_prefix || drop_position < 0) {
		return false;
	}

	// Check in dropping at the given index does indeed move the item.
	int moved_array_index = (int)dict["index"];
	int drop_array_index = begin_array_index + drop_position;

	return drop_array_index != moved_array_index && drop_array_index - 1 != moved_array_index;
}

void ArrayPanelContainer::_accessibility_action_menu(const Variant &p_data) {
	EditorInspectorArray *el = Object::cast_to<EditorInspectorArray>(get_meta("element"));
	if (el) {
		int index = get_meta("index");
		el->show_menu(index, Vector2());
	}
}

void ArrayPanelContainer::_notification(int p_what) {
	switch (p_what) {
		case NOTIFICATION_ACCESSIBILITY_UPDATE: {
			RID ae = get_accessibility_element();
			ERR_FAIL_COND(ae.is_null());

			AccessibilityServer::get_singleton()->update_set_role(ae, AccessibilityServerEnums::AccessibilityRole::ROLE_BUTTON);

			AccessibilityServer::get_singleton()->update_set_name(ae, get_meta("text"));

			AccessibilityServer::get_singleton()->update_set_popup_type(ae, AccessibilityServerEnums::AccessibilityPopupType::POPUP_MENU);
			AccessibilityServer::get_singleton()->update_add_action(ae, AccessibilityServerEnums::AccessibilityAction::ACTION_SHOW_CONTEXT_MENU, callable_mp(this, &ArrayPanelContainer::_accessibility_action_menu));
		} break;
	}
}

ArrayPanelContainer::ArrayPanelContainer() {
	set_focus_mode(FOCUS_ACCESSIBILITY);
}

void EditorInspectorArray::_notification(int p_what) {
	switch (p_what) {
		case NOTIFICATION_ACCESSIBILITY_UPDATE: {
			RID ae = get_accessibility_element();
			ERR_FAIL_COND(ae.is_null());

			AccessibilityServer::get_singleton()->update_set_name(ae, vformat(TTR("Array: %s"), get_label()));
		} break;

		case NOTIFICATION_THEME_CHANGED: {
			Color color = get_theme_color(SNAME("bg"), SNAME("EditorInspectorArray"));
			odd_style->set_bg_color(color.darkened(-0.1));
			even_style->set_bg_color(color.darkened(0.1));

			for (ArrayElement &ae : array_elements) {
				if (ae.move_texture_rect) {
					ae.move_texture_rect->set_texture(get_editor_theme_icon(SNAME("DragHandle")));
				}
				if (ae.move_up) {
					ae.move_up->set_button_icon(get_editor_theme_icon(SNAME("MoveUp")));
				}
				if (ae.move_down) {
					ae.move_down->set_button_icon(get_editor_theme_icon(SNAME("MoveDown")));
				}
				Size2 min_size = get_theme_stylebox(SNAME("Focus"), EditorStringName(EditorStyles))->get_minimum_size();
				ae.margin->begin_bulk_theme_override();
				ae.margin->add_theme_constant_override("margin_left", min_size.x / 2);
				ae.margin->add_theme_constant_override("margin_top", min_size.y / 2);
				ae.margin->add_theme_constant_override("margin_right", min_size.x / 2);
				ae.margin->add_theme_constant_override("margin_bottom", min_size.y / 2);
				ae.margin->end_bulk_theme_override();

				if (ae.erase) {
					ae.erase->set_button_icon(get_editor_theme_icon(SNAME("Remove")));
				}
			}
		} break;

		case NOTIFICATION_DRAG_BEGIN: {
			Dictionary dict = get_viewport()->gui_get_drag_data();
			if (dict.has("type") && dict["type"] == "property_array_element" && String(dict["property_array_prefix"]) == array_element_prefix) {
				dropping = true;
				control_dropping->queue_redraw();
			}
		} break;

		case NOTIFICATION_DRAG_END: {
			if (dropping) {
				dropping = false;
				control_dropping->queue_redraw();
			}
		} break;
	}
}

void EditorInspectorArray::_bind_methods() {
	ADD_SIGNAL(MethodInfo("page_change_request"));
}

void EditorInspectorArray::setup_with_move_element_function(Object *p_object, const String &p_category, const String &p_label, const StringName &p_array_element_prefix, int p_page, const Color &p_bg_color, bool p_foldable, bool p_movable, bool p_is_const, bool p_numbered, int p_page_length, const String &p_add_item_text) {
	count_property = "";
	mode = MODE_USE_MOVE_ARRAY_ELEMENT_FUNCTION;
	array_element_prefix = p_array_element_prefix;
	page = p_page;
	movable = p_movable;
	is_const = p_is_const;
	page_length = p_page_length;
	numbered = p_numbered;

	EditorInspectorSection::setup(String(p_array_element_prefix) + "_array", p_label, p_object, p_bg_color, p_foldable, 0);

	_setup();
}

void EditorInspectorArray::setup_with_count_property(Object *p_object, const String &p_category, const String &p_label, const StringName &p_count_property, const StringName &p_array_element_prefix, int p_page, const Color &p_bg_color, bool p_foldable, bool p_movable, bool p_is_const, bool p_numbered, int p_page_length, const String &p_add_item_text, const String &p_swap_method) {
	count_property = p_count_property;
	mode = MODE_USE_COUNT_PROPERTY;
	array_element_prefix = p_array_element_prefix;
	page = p_page;
	movable = p_movable;
	is_const = p_is_const;
	page_length = p_page_length;
	numbered = p_numbered;
	swap_method = p_swap_method;

	add_button->set_text(p_add_item_text);
	EditorInspectorSection::setup(String(count_property) + "_array", p_label, p_object, p_bg_color, p_foldable, 0);

	_setup();
}

VBoxContainer *EditorInspectorArray::get_vbox(int p_index) {
	if (p_index >= begin_array_index && p_index < end_array_index) {
		return array_elements[p_index - begin_array_index].vbox;
	} else if (p_index < 0) {
		return vbox;
	} else {
		return nullptr;
	}
}

EditorInspectorArray::EditorInspectorArray(bool p_read_only) {
	read_only = p_read_only;

	odd_style.instantiate();
	even_style.instantiate();

	rmb_popup = memnew(PopupMenu);
	rmb_popup->set_accessibility_name(TTRC("Move"));
	rmb_popup->add_item(TTR("Move Up"), OPTION_MOVE_UP);
	rmb_popup->add_item(TTR("Move Down"), OPTION_MOVE_DOWN);
	rmb_popup->add_separator();
	rmb_popup->add_item(TTR("Insert New Before"), OPTION_NEW_BEFORE);
	rmb_popup->add_item(TTR("Insert New After"), OPTION_NEW_AFTER);
	rmb_popup->add_separator();
	rmb_popup->add_item(TTR("Remove"), OPTION_REMOVE);
	rmb_popup->add_separator();
	rmb_popup->add_item(TTR("Clear Array"), OPTION_CLEAR_ARRAY);
	rmb_popup->add_item(TTR("Resize Array..."), OPTION_RESIZE_ARRAY);
	rmb_popup->connect(SceneStringName(id_pressed), callable_mp(this, &EditorInspectorArray::_rmb_popup_id_pressed));
	add_child(rmb_popup);

	elements_vbox = memnew(VBoxContainer);
	elements_vbox->add_theme_constant_override("separation", 0);
	vbox->add_child(elements_vbox);

	add_button = memnew(EditorInspectorActionButton(TTRC("Add Element"), SNAME("Add")));
	add_button->connect(SceneStringName(pressed), callable_mp(this, &EditorInspectorArray::_add_button_pressed));
	add_button->set_disabled(read_only);
	vbox->add_child(add_button);

	control_dropping = memnew(Control);
	control_dropping->connect(SceneStringName(draw), callable_mp(this, &EditorInspectorArray::_control_dropping_draw));
	control_dropping->set_mouse_filter(Control::MOUSE_FILTER_IGNORE);
	add_child(control_dropping);

	resize_dialog = memnew(AcceptDialog);
	resize_dialog->set_title(TTRC("Resize Array"));
	resize_dialog->add_cancel_button();
	resize_dialog->connect(SceneStringName(confirmed), callable_mp(this, &EditorInspectorArray::_resize_dialog_confirmed));
	add_child(resize_dialog);

	VBoxContainer *resize_dialog_vbox = memnew(VBoxContainer);
	resize_dialog->add_child(resize_dialog_vbox);

	new_size_spin_box = memnew(SpinBox);
	new_size_spin_box->set_accessibility_name(TTRC("New Size:"));
	new_size_spin_box->set_max(16384);
	new_size_spin_box->connect(SceneStringName(value_changed), callable_mp(this, &EditorInspectorArray::_new_size_spin_box_value_changed));
	new_size_spin_box->get_line_edit()->connect(SceneStringName(text_submitted), callable_mp(this, &EditorInspectorArray::_new_size_spin_box_text_submitted));
	new_size_spin_box->set_editable(!read_only);
	resize_dialog_vbox->add_margin_child(TTRC("New Size:"), new_size_spin_box);

	vbox->connect(SceneStringName(visibility_changed), callable_mp(this, &EditorInspectorArray::_vbox_visibility_changed));
}

////////////////////////////////////////////////
////////////////////////////////////////////////

void EditorPaginator::_first_page_button_pressed() {
	emit_signal("page_changed", 0);
}

void EditorPaginator::_prev_page_button_pressed() {
	emit_signal("page_changed", MAX(0, page - 1));
}

void EditorPaginator::_page_line_edit_text_submitted(const String &p_text) {
	if (p_text.is_valid_int()) {
		int new_page = p_text.to_int() - 1;
		new_page = MIN(MAX(0, new_page), max_page);
		page_line_edit->set_text(Variant(new_page));
		emit_signal("page_changed", new_page);
	} else {
		page_line_edit->set_text(Variant(page));
	}
}

void EditorPaginator::_next_page_button_pressed() {
	emit_signal("page_changed", MIN(max_page, page + 1));
}

void EditorPaginator::_last_page_button_pressed() {
	emit_signal("page_changed", max_page);
}

void EditorPaginator::update(int p_page, int p_max_page) {
	page = p_page;
	max_page = p_max_page;

	// Update buttons.
	first_page_button->set_disabled(page == 0);
	prev_page_button->set_disabled(page == 0);
	next_page_button->set_disabled(page == max_page);
	last_page_button->set_disabled(page == max_page);

	// Update page number and page count.
	page_line_edit->set_text(vformat("%d", page + 1));
	page_count_label->set_text(vformat("%d", max_page + 1));
}

void EditorPaginator::_notification(int p_what) {
	switch (p_what) {
		case NOTIFICATION_THEME_CHANGED: {
			if (get_parent_control()->is_layout_rtl()) {
				first_page_button->set_button_icon(get_editor_theme_icon(SNAME("PageLast")));
				prev_page_button->set_button_icon(get_editor_theme_icon(SNAME("PageNext")));
				next_page_button->set_button_icon(get_editor_theme_icon(SNAME("PagePrevious")));
				last_page_button->set_button_icon(get_editor_theme_icon(SNAME("PageFirst")));
			} else {
				first_page_button->set_button_icon(get_editor_theme_icon(SNAME("PageFirst")));
				prev_page_button->set_button_icon(get_editor_theme_icon(SNAME("PagePrevious")));
				next_page_button->set_button_icon(get_editor_theme_icon(SNAME("PageNext")));
				last_page_button->set_button_icon(get_editor_theme_icon(SNAME("PageLast")));
			}
		} break;

		case NOTIFICATION_TRANSLATION_CHANGED: {
			page_separator_label->set_text(TTR("/", "Editor Paginator"));
		} break;
	}
}

void EditorPaginator::_bind_methods() {
	ADD_SIGNAL(MethodInfo("page_changed", PropertyInfo(Variant::INT, "page")));
}

EditorPaginator::EditorPaginator() {
	set_h_size_flags(SIZE_EXPAND_FILL);
	set_alignment(ALIGNMENT_CENTER);

	first_page_button = memnew(Button);
	first_page_button->set_accessibility_name(TTRC("First Page"));
	first_page_button->set_flat(true);
	first_page_button->connect(SceneStringName(pressed), callable_mp(this, &EditorPaginator::_first_page_button_pressed));
	add_child(first_page_button);

	prev_page_button = memnew(Button);
	prev_page_button->set_accessibility_name(TTRC("Previous Page"));
	prev_page_button->set_flat(true);
	prev_page_button->connect(SceneStringName(pressed), callable_mp(this, &EditorPaginator::_prev_page_button_pressed));
	add_child(prev_page_button);

	page_line_edit = memnew(LineEdit);
	page_line_edit->set_accessibility_name(TTRC("Page Number"));
	page_line_edit->connect(SceneStringName(text_submitted), callable_mp(this, &EditorPaginator::_page_line_edit_text_submitted));
	page_line_edit->add_theme_constant_override("minimum_character_width", 2);
	add_child(page_line_edit);

	page_separator_label = memnew(Label);
	add_child(page_separator_label);

	page_count_label = memnew(Label);
	page_count_label->set_accessibility_name(TTRC("Page Count"));
	page_count_label->set_focus_mode(FOCUS_ACCESSIBILITY);
	add_child(page_count_label);

	next_page_button = memnew(Button);
	next_page_button->set_accessibility_name(TTRC("Next Page"));
	next_page_button->set_flat(true);
	next_page_button->connect(SceneStringName(pressed), callable_mp(this, &EditorPaginator::_next_page_button_pressed));
	add_child(next_page_button);

	last_page_button = memnew(Button);
	last_page_button->set_accessibility_name(TTRC("Last Page"));
	last_page_button->set_flat(true);
	last_page_button->connect(SceneStringName(pressed), callable_mp(this, &EditorPaginator::_last_page_button_pressed));
	add_child(last_page_button);
}

////////////////////////////////////////////////
////////////////////////////////////////////////

Ref<EditorInspectorPlugin> EditorInspector::inspector_plugins[MAX_PLUGINS];
int EditorInspector::inspector_plugin_count = 0;

EditorProperty *EditorInspector::instantiate_property_editor(Object *p_object, const Variant::Type p_type, const String &p_path, PropertyHint p_hint, const String &p_hint_text, const uint32_t p_usage, const bool p_wide) {
	for (int i = inspector_plugin_count - 1; i >= 0; i--) {
		if (!inspector_plugins[i]->can_handle(p_object)) {
			continue;
		}

		inspector_plugins[i]->parse_property(p_object, p_type, p_path, p_hint, p_hint_text, p_usage, p_wide);
		if (inspector_plugins[i]->added_editors.size()) {
			for (List<EditorInspectorPlugin::AddedEditor>::Element *E = inspector_plugins[i]->added_editors.front()->next(); E; E = E->next()) { //only keep first one
				memdelete(E->get().property_editor);
			}

			EditorProperty *prop = Object::cast_to<EditorProperty>(inspector_plugins[i]->added_editors.front()->get().property_editor);
			if (prop) {
				inspector_plugins[i]->added_editors.clear();
				return prop;
			} else {
				memdelete(inspector_plugins[i]->added_editors.front()->get().property_editor);
				inspector_plugins[i]->added_editors.clear();
			}
		}
	}
	return nullptr;
}

void EditorInspector::initialize_section_theme(EditorInspectorSection::ThemeCache &p_cache, Control *p_control) {
	EditorInspector *parent_inspector = _get_control_parent_inspector(p_control);
	if (parent_inspector && parent_inspector != p_control) {
		p_cache = parent_inspector->section_theme_cache;
		return;
	}

	p_cache.horizontal_separation = p_control->get_theme_constant(SNAME("h_separation"), SNAME("EditorInspectorSection"));
	p_cache.vertical_separation = p_control->get_theme_constant(SNAME("separation"), SNAME("EditorPropertyContainer"));
	p_cache.inspector_margin = p_control->get_theme_constant(SNAME("inspector_margin"), EditorStringName(Editor));
	p_cache.indent_size = p_control->get_theme_constant(SNAME("indent_size"), SNAME("EditorInspectorSection"));
	p_cache.padding_size = int(EDITOR_GET("interface/theme/base_spacing")) * 2;

	p_cache.warning_color = p_control->get_theme_color(SNAME("warning_color"), EditorStringName(Editor));
	p_cache.prop_subsection = p_control->get_theme_color(SNAME("prop_subsection"), EditorStringName(Editor));
	p_cache.font_color = p_control->get_theme_color(SceneStringName(font_color), EditorStringName(Editor));
	p_cache.font_disabled_color = p_control->get_theme_color(SNAME("font_disabled_color"), EditorStringName(Editor));
	p_cache.font_hover_color = p_control->get_theme_color(SNAME("font_hover_color"), EditorStringName(Editor));
	p_cache.font_pressed_color = p_control->get_theme_color(SNAME("font_pressed_color"), EditorStringName(Editor));
	p_cache.font_hover_pressed_color = p_control->get_theme_color(SNAME("font_hover_pressed_color"), EditorStringName(Editor));
	p_cache.font_hover_mono_color = p_control->get_theme_color(SNAME("mono_color"), EditorStringName(Editor)) * Color(1, 1, 1, 0.925);

	p_cache.font = p_control->get_theme_font(SceneStringName(font), SNAME("Tree"));
	p_cache.font_size = p_control->get_theme_font_size(SceneStringName(font_size), SNAME("Tree"));
	p_cache.bold_font = p_control->get_theme_font(SNAME("bold"), EditorStringName(EditorFonts));
	p_cache.bold_font_size = p_control->get_theme_font_size(SNAME("bold_size"), EditorStringName(EditorFonts));
	p_cache.light_font = p_control->get_theme_font(SNAME("main"), EditorStringName(EditorFonts));
	p_cache.light_font_size = p_control->get_theme_font_size(SNAME("main_size"), EditorStringName(EditorFonts));

	p_cache.arrow = p_control->get_theme_icon(SNAME("arrow"), SNAME("Tree"));
	p_cache.arrow_collapsed = p_control->get_theme_icon(SNAME("arrow_collapsed"), SNAME("Tree"));
	p_cache.arrow_collapsed_mirrored = p_control->get_theme_icon(SNAME("arrow_collapsed_mirrored"), SNAME("Tree"));
	p_cache.icon_gui_revert = p_control->get_editor_theme_icon(SNAME("ReloadSmall"));
	p_cache.icon_gui_checked = p_control->get_editor_theme_icon(SNAME("GuiChecked"));
	p_cache.icon_gui_unchecked = p_control->get_editor_theme_icon(SNAME("GuiUnchecked"));
	p_cache.icon_gui_animation_key = p_control->get_editor_theme_icon(SNAME("Key"));
	p_cache.icon_copy = p_control->get_editor_theme_icon(SNAME("ActionCopy"));
	p_cache.icon_paste = p_control->get_editor_theme_icon(SNAME("ActionPaste"));
	p_cache.icon_copy_path = p_control->get_editor_theme_icon(SNAME("CopyNodePath"));
	p_cache.help_icon = p_control->get_editor_theme_icon(SNAME("Help"));

	p_cache.indent_box = p_control->get_theme_stylebox(SNAME("indent_box"), SNAME("EditorInspectorSection"));
	p_cache.icon_hover = p_control->get_theme_stylebox(SceneStringName(hover), SceneStringName(FlatButton));
}

void EditorInspector::initialize_category_theme(EditorInspectorCategory::ThemeCache &p_cache, Control *p_control) {
	EditorInspector *parent_inspector = _get_control_parent_inspector(p_control);
	if (parent_inspector && parent_inspector != p_control) {
		p_cache = parent_inspector->category_theme_cache;
		return;
	}

	p_cache.horizontal_separation = p_control->get_theme_constant(SNAME("h_separation"), SNAME("Tree"));
	p_cache.vertical_separation = p_control->get_theme_constant(SNAME("separation"), SNAME("EditorPropertyContainer"));
	p_cache.class_icon_size = p_control->get_theme_constant(SNAME("class_icon_size"), EditorStringName(Editor));

	p_cache.font_color = p_control->get_theme_color(SceneStringName(font_color), SNAME("Tree"));

	p_cache.bold_font = p_control->get_theme_font(SNAME("bold"), EditorStringName(EditorFonts));
	p_cache.bold_font_size = p_control->get_theme_font_size(SNAME("bold_size"), EditorStringName(EditorFonts));

	p_cache.icon_copy = p_control->get_editor_theme_icon(SNAME("ActionCopy"));
	p_cache.icon_paste = p_control->get_editor_theme_icon(SNAME("ActionPaste"));

	p_cache.icon_favorites = p_control->get_editor_theme_icon(SNAME("Favorites"));
	p_cache.icon_unfavorite = p_control->get_editor_theme_icon(SNAME("Unfavorite"));
	p_cache.icon_help = p_control->get_editor_theme_icon(SNAME("Help"));

	p_cache.background = p_control->get_theme_stylebox(SNAME("bg"), SNAME("EditorInspectorCategory"));

	if (p_control == parent_inspector) {
		// Only initialize for the inspector, as stand-alone categories won't need it.
		p_cache.sub_inspector_background = p_control->get_theme_stylebox("sub_inspector_category_bg", EditorStringName(EditorStyles));
		for (int i = 0; i <= 16; i++) {
			p_cache.sub_inspector_color_background[i] = p_control->get_theme_stylebox("sub_inspector_color_category_bg" + itos(i), EditorStringName(EditorStyles));
		}
	}
}

void EditorInspector::initialize_property_theme(EditorProperty::ThemeCache &p_cache, Control *p_control) {
	EditorInspector *parent_inspector = _get_control_parent_inspector(p_control);
	if (parent_inspector && parent_inspector != p_control) {
		p_cache = parent_inspector->property_theme_cache;
		return;
	}

	p_cache.font = p_control->get_theme_font(SceneStringName(font), SNAME("Tree"));

	p_cache.background = p_control->get_theme_stylebox(SNAME("bg"), SNAME("EditorProperty"));
	p_cache.background_selected = p_control->get_theme_stylebox(SNAME("bg_selected"), SNAME("EditorProperty"));
	p_cache.child_background = p_control->get_theme_stylebox(SNAME("child_bg"), SNAME("EditorProperty"));
	p_cache.read_only_child_background = p_control->get_theme_stylebox(SNAME("read_only_child_bg"), SNAME("EditorProperty"));
	p_cache.hover = p_control->get_theme_stylebox(SceneStringName(hover), SceneStringName(FlatButton));

	p_cache.key_icon = p_control->get_editor_theme_icon(SNAME("Key"));
	p_cache.key_next_icon = p_control->get_editor_theme_icon(SNAME("KeyNext"));
	p_cache.delete_icon = p_control->get_editor_theme_icon(SNAME("Close"));
	p_cache.checked_icon = p_control->get_editor_theme_icon(SNAME("GuiChecked"));
	p_cache.unchecked_icon = p_control->get_editor_theme_icon(SNAME("GuiUnchecked"));
	p_cache.revert_icon = p_control->get_editor_theme_icon(SNAME("ReloadSmall"));
	p_cache.pin_icon = p_control->get_editor_theme_icon(SNAME("Pin"));
	p_cache.copy_icon = p_control->get_editor_theme_icon(SNAME("ActionCopy"));
	p_cache.copy_node_path_icon = p_control->get_editor_theme_icon(SNAME("CopyNodePath"));
	p_cache.paste_icon = p_control->get_editor_theme_icon(SNAME("ActionPaste"));
	p_cache.unfavorite_icon = p_control->get_editor_theme_icon(SNAME("Unfavorite"));
	p_cache.favorite_icon = p_control->get_editor_theme_icon(SNAME("Favorites"));
	p_cache.override_icon = p_control->get_editor_theme_icon(SNAME("Override"));
	p_cache.remove_icon = p_control->get_editor_theme_icon(SNAME("Remove"));
	p_cache.help_icon = p_control->get_editor_theme_icon(SNAME("Help"));

	p_cache.font_size = p_control->get_theme_font_size(SceneStringName(font_size), SNAME("Tree"));
	p_cache.font_offset = p_control->get_theme_constant(SNAME("font_offset"), SNAME("EditorProperty"));
	p_cache.horizontal_separation = p_control->get_theme_constant(SNAME("h_separation"), SNAME("Tree"));
	p_cache.vertical_separation = p_control->get_theme_constant(SNAME("separation"), SNAME("EditorPropertyContainer"));
	p_cache.padding = int(EDITOR_GET("interface/theme/base_spacing")) * 2;
	p_cache.inspector_property_height = p_control->get_theme_constant(SNAME("inspector_property_height"), EditorStringName(Editor));

	p_cache.property_color = p_control->get_theme_color(SNAME("property_color"), SNAME("EditorProperty"));
	p_cache.readonly_property_color = p_control->get_theme_color(SNAME("readonly_color"), SNAME("EditorProperty"));
	p_cache.warning_color = p_control->get_theme_color(SNAME("warning_color"), SNAME("EditorProperty"));
	p_cache.readonly_warning_color = p_control->get_theme_color(SNAME("readonly_warning_color"), SNAME("EditorProperty"));
	p_cache.property_color_x = p_control->get_theme_color(SNAME("property_color_x"), EditorStringName(Editor));
	p_cache.property_color_y = p_control->get_theme_color(SNAME("property_color_y"), EditorStringName(Editor));
	p_cache.property_color_z = p_control->get_theme_color(SNAME("property_color_z"), EditorStringName(Editor));
	p_cache.property_color_w = p_control->get_theme_color(SNAME("property_color_w"), EditorStringName(Editor));
	p_cache.sub_inspector_property_color = p_control->get_theme_color(SNAME("sub_inspector_property_color"), EditorStringName(EditorStyles));

	if (p_control == parent_inspector) {
		// Only initialize for the inspector, as stand-alone properties won't need it.
		for (int i = 0; i <= 16; i++) {
			p_cache.sub_inspector_background[i] = p_control->get_theme_stylebox("sub_inspector_property_bg" + itos(i), EditorStringName(EditorStyles));
		}
	}
}

EditorInspector *EditorInspector::create_default_inspector(LineEdit *p_filter_line_edit) {
	EditorInspector *inspector = memnew(EditorInspector);
	inspector->set_autoclear(true);
	inspector->set_show_categories(true, true);
	inspector->set_use_doc_hints(true);
	inspector->set_hide_script(false);
	inspector->set_hide_metadata(false);
	inspector->set_use_settings_name_style(false);
	inspector->set_property_name_style(EditorPropertyNameProcessor::get_default_inspector_style());
	inspector->set_use_folding(!bool(EDITOR_GET("interface/inspector/disable_folding")));
	inspector->set_scroll_hint_mode(ScrollContainer::SCROLL_HINT_MODE_TOP_AND_LEFT);

	if (p_filter_line_edit != nullptr) {
		inspector->register_text_enter(p_filter_line_edit);
		inspector->set_use_filter(true);
	}

	return inspector;
}

void EditorInspector::add_inspector_plugin(const Ref<EditorInspectorPlugin> &p_plugin) {
	ERR_FAIL_COND(inspector_plugin_count == MAX_PLUGINS);

	for (int i = 0; i < inspector_plugin_count; i++) {
		if (inspector_plugins[i] == p_plugin) {
			return; //already exists
		}
	}
	inspector_plugins[inspector_plugin_count++] = p_plugin;
}

void EditorInspector::remove_inspector_plugin(const Ref<EditorInspectorPlugin> &p_plugin) {
	int idx = -1;
	for (int i = 0; i < inspector_plugin_count; i++) {
		if (inspector_plugins[i] == p_plugin) {
			idx = i;
			break;
		}
	}

	ERR_FAIL_COND_MSG(idx == -1, "Trying to remove nonexistent inspector plugin.");
	for (int i = idx; i < inspector_plugin_count - 1; i++) {
		inspector_plugins[i] = inspector_plugins[i + 1];
	}
	inspector_plugins[inspector_plugin_count - 1] = Ref<EditorInspectorPlugin>();

	inspector_plugin_count--;
}

void EditorInspector::cleanup_plugins() {
	for (int i = 0; i < inspector_plugin_count; i++) {
		inspector_plugins[i].unref();
	}
	inspector_plugin_count = 0;
}

bool EditorInspector::is_main_editor_inspector() const {
	return InspectorDock::get_singleton() && InspectorDock::get_inspector_singleton() == this;
}

String EditorInspector::get_selected_path() const {
	return property_selected;
}

void EditorInspector::_populate_property_map(EditorProperty *p_ep, const PropertyInfo &p_property_info, const EditorInspectorPlugin::AddedEditor &p_editor, const Vector<String> &p_properties, const String &p_property_label_string) {
	if (p_properties.size()) {
		if (p_properties.size() == 1) {
			// Since it's one, associate:
			p_ep->property = p_properties[0];
			p_ep->property_path = property_prefix + p_properties[0];
			p_ep->property_usage = p_property_info.usage;
		}
		if (!p_editor.label.is_empty()) {
			p_ep->set_label(p_editor.label);
		} else {
			// Use the existing one.
			p_ep->set_label(p_property_label_string);
		}

		for (int j = 0; j < p_properties.size(); j++) {
			String prop = p_properties[j];

			if (!editor_property_map.has(prop)) {
				editor_property_map[prop] = List<EditorProperty *>();
			}
			editor_property_map[prop].push_back(p_ep);
		}
	}
}

void EditorInspector::_apply_property_editor_flags(EditorProperty *p_ep, bool p_sub_inspector_use_filter, bool p_disable_favorite, bool p_property_read_only, bool p_all_read_only, bool p_checkable, bool p_checked, bool p_draw_warning, bool p_deletable) {
	if (p_sub_inspector_use_filter) {
		EditorPropertyResource *epr = Object::cast_to<EditorPropertyResource>(p_ep);
		if (epr) {
			epr->set_use_filter(true);
		}
	}

	p_ep->set_deletable(p_deletable);
	p_ep->set_draw_warning(p_draw_warning);
	p_ep->set_use_folding(use_folding);
	p_ep->set_favoritable(can_favorite && !p_disable_favorite && !p_ep->is_deletable());
	p_ep->set_checkable(p_checkable);
	p_ep->set_checked(p_checked);
	p_ep->set_keying(keying);
	p_ep->set_read_only(p_property_read_only || p_all_read_only);
}

void EditorInspector::_connect_property_editor_signals(EditorProperty *p_ep, bool p_update_all) {
	p_ep->connect("property_changed", callable_mp(this, &EditorInspector::_property_changed).bind(p_update_all));
	p_ep->connect("property_keyed", callable_mp(this, &EditorInspector::_property_keyed));
	p_ep->connect("property_deleted", callable_mp(this, &EditorInspector::_property_deleted), CONNECT_DEFERRED);
	p_ep->connect("property_keyed_with_value", callable_mp(this, &EditorInspector::_property_keyed_with_value));
	p_ep->connect("property_favorited", callable_mp(this, &EditorInspector::_set_property_favorited), CONNECT_DEFERRED);
	p_ep->connect("property_checked", callable_mp(this, &EditorInspector::_property_checked));
	p_ep->connect("property_pinned", callable_mp(this, &EditorInspector::_property_pinned));
	p_ep->connect("selected", callable_mp(this, &EditorInspector::_property_selected));
	p_ep->connect("multiple_properties_changed", callable_mp(this, &EditorInspector::_multiple_properties_changed));
	p_ep->connect("resource_selected", callable_mp(get_root_inspector(), &EditorInspector::_resource_selected), CONNECT_DEFERRED);
	p_ep->connect("object_id_selected", callable_mp(this, &EditorInspector::_object_id_selected), CONNECT_DEFERRED);
}

void EditorInspector::_apply_property_editor_doc(EditorProperty *p_ep, const PropertyInfo &p_property_info, const String &p_doc_tooltip_text, const String &p_doc_path) {
	p_ep->set_tooltip_text(p_doc_tooltip_text);
	p_ep->has_doc_tooltip = use_doc_hints;
	p_ep->set_doc_path(p_doc_path);
	p_ep->set_internal(p_property_info.usage & PROPERTY_USAGE_INTERNAL);
}

void EditorInspector::_search_and_connect_sections(EditorProperty *p_ep, Node *p_section_search) {
	while (p_section_search) {
		EditorInspectorSection *section = Object::cast_to<EditorInspectorSection>(p_section_search);
		if (section) {
			p_ep->connect("property_can_revert_changed", callable_mp(section, &EditorInspectorSection::property_can_revert_changed));
		}
		p_section_search = p_section_search->get_parent();
		if (Object::cast_to<EditorInspector>(p_section_search)) {
			// Skip sub-resource inspectors.
			break;
		}
	}
}

void EditorInspector::_update_property_editor(EditorProperty *p_ep) {
	p_ep->update_property();
	p_ep->_update_flags();
	p_ep->update_editor_property_status();
	p_ep->update_cache();
}

void EditorInspector::_parse_added_editors(VBoxContainer *p_current_vbox, EditorInspectorSection *p_section, Ref<EditorInspectorPlugin> p_plugin) {
	Object *object = ObjectDB::get_instance(edited_object_id);
	for (const EditorInspectorPlugin::AddedEditor &F : p_plugin->added_editors) {
		EditorProperty *ep = Object::cast_to<EditorProperty>(F.property_editor);

		if (ep && !F.properties.is_empty() && current_favorites.has(F.properties[0])) {
			ep->favorited = true;
			favorites_vbox->add_child(F.property_editor);
		} else {
			p_current_vbox->add_child(F.property_editor);
		}

		if (ep) {
			ep->object = object;

			_connect_property_editor_signals(ep, true);

			if (F.properties.size()) {
				if (F.properties.size() == 1) {
					//since it's one, associate:
					ep->property = F.properties[0];
					ep->property_path = property_prefix + F.properties[0];
					ep->property_usage = 0;
				}

				if (!F.label.is_empty()) {
					ep->set_label(F.label);
				}

				for (int i = 0; i < F.properties.size(); i++) {
					String prop = F.properties[i];

					if (!editor_property_map.has(prop)) {
						editor_property_map[prop] = List<EditorProperty *>();
					}
					editor_property_map[prop].push_back(ep);
				}
			}

			_search_and_connect_sections(ep, p_section);

			ep->set_read_only(read_only);
			ep->update_property();
			ep->_update_flags();
			ep->update_editor_property_status();
			ep->set_deletable(deletable_properties);
			ep->update_cache();
		}
	}
	p_plugin->added_editors.clear();
}

bool EditorInspector::_is_property_disabled_by_feature_profile(const StringName &p_property) {
	if (!EditorFeatureProfileManager::get_singleton()) {
		return false;
	}

	Ref<EditorFeatureProfile> profile = EditorFeatureProfileManager::get_singleton()->get_current_profile();
	if (profile.is_null()) {
		return false;
	}

	Object *object = ObjectDB::get_instance(edited_object_id);
	StringName class_name = object->get_class();

	while (class_name != StringName()) {
		if (profile->is_class_property_disabled(class_name, p_property)) {
			return true;
		}
		if (profile->is_class_disabled(class_name)) {
			//won't see properties of a disabled class
			return true;
		}
		class_name = ClassDB::get_parent_class(class_name);
	}

	return false;
}

void EditorInspector::_add_section_in_tree(EditorInspectorSection *p_section, VBoxContainer *p_current_vbox) {
	// Place adjacent sections in their own vbox with a theme-specific separation.
	VBoxContainer *container = nullptr;
	if (p_current_vbox->get_child_count() > 0) {
		Node *last_child = p_current_vbox->get_child(-1);
		container = Object::cast_to<VBoxContainer>(last_child);
	}
	if (!container) {
		container = memnew(VBoxContainer);
		container->set_theme_type_variation(SNAME("EditorSectionContainer"));
		p_current_vbox->add_child(container);
	}
	container->add_child(p_section);
}

void EditorInspector::update_tree() {
	Object *object = ObjectDB::get_instance(edited_object_id);
	if (!object) {
		return;
	}

	if (!is_visible_in_tree()) {
		update_tree_pending = true;
		return;
	}

	bool root_inspector_was_following_focus = get_root_inspector()->is_following_focus();
	if (root_inspector_was_following_focus) {
		// Temporarily disable focus following on the root inspector to avoid jumping while the inspector is updating.
		get_root_inspector()->set_follow_focus(false);
	}

	// Store currently selected and focused elements to restore after the update.
	// TODO: Can be useful to store more context for the focusable, such as the caret position in LineEdit.
	StringName current_selected = property_selected;
	int current_focusable = -1;

	if (property_focusable != -1) {
		// Check that focusable is actually focusable.
		bool restore_focus = false;
		Control *focused = get_viewport() ? get_viewport()->gui_get_focus_owner() : nullptr;
		if (focused) {
			Node *parent = focused->get_parent();
			while (parent) {
				EditorInspector *inspector = Object::cast_to<EditorInspector>(parent);
				if (inspector) {
					restore_focus = inspector == this; // May be owned by another inspector.
					break; // Exit after the first inspector is found, since there may be nested ones.
				}
				parent = parent->get_parent();
			}
		}

		if (restore_focus) {
			current_focusable = property_focusable;
		}
	}

	// The call here is for the edited object that has not changed, but the tree needs to be updated (for example, the object's property list has been modified).
	// Since the edited object has not changed, there is no need to hide the plugin at this time.
	_clear(false);

	List<Ref<EditorInspectorPlugin>> valid_plugins;

	for (int i = inspector_plugin_count - 1; i >= 0; i--) { //start by last, so lastly added can override newly added
		if (!inspector_plugins[i]->can_handle(object)) {
			continue;
		}
		valid_plugins.push_back(inspector_plugins[i]);
	}

	// Decide if properties should be drawn with the warning color (yellow),
	// or if the whole object should be considered read-only.
	bool draw_warning = false;
	bool all_read_only = false;
	if (is_inside_tree() && EditorNode::get_singleton()) {
		all_read_only = object->call(SNAME("_is_read_only")).operator bool();

		Node *nod = Object::cast_to<Node>(object);
		Node *es = EditorNode::get_singleton()->get_edited_scene();
		if (nod && es != nod && nod->get_owner() != es) {
			// Draw in warning color edited nodes that are not in the currently edited scene,
			// as changes may be lost in the future.
			draw_warning = true;
		} else {
			if (!all_read_only) {
				Resource *res = Object::cast_to<Resource>(object);
				if (res) {
					all_read_only = EditorNode::get_singleton()->is_resource_read_only(res);
				}
			}
		}
	}

	String filter = search_box ? search_box->get_text() : "";
	// If the inspector filter is active, make everything unfold.
	bool old_use_folding_state = use_folding;
	if (!filter.is_empty()) {
		use_folding = false;
	}
	String group;
	String group_base;
	EditorInspectorSection *group_togglable_property = nullptr;
	String subgroup;
	String subgroup_base;
	EditorInspectorSection *subgroup_togglable_property = nullptr;
	int section_depth = 0;
	bool disable_favorite = false;
	VBoxContainer *category_vbox = nullptr;

	List<PropertyInfo> plist;
	object->get_property_list(&plist, true);

	HashMap<VBoxContainer *, HashMap<String, VBoxContainer *>> vbox_per_path;
	HashMap<String, EditorInspectorArray *> editor_inspector_array_per_prefix;
	HashMap<String, HashMap<String, LocalVector<EditorProperty *>>> favorites_to_add;
	HashMap<String, EditorInspectorSection *> togglable_editor_inspector_sections;

	const Color sscolor = theme_cache.prop_subsection;
	bool sub_inspectors_enabled = EDITOR_GET("interface/inspector/open_resources_in_current_inspector");

	if (!valid_plugins.is_empty()) {
		for (Ref<EditorInspectorPlugin> &ped : valid_plugins) {
			ped->parse_begin(object);
			_parse_added_editors(begin_vbox, nullptr, ped);
		}

		// Show if any of the editors were added to the beginning.
		if (begin_vbox->get_child_count() > 0) {
			begin_vbox->show();
		}
	}

	StringName doc_name;

	// Get the lists of editors for properties.
	for (List<PropertyInfo>::Element *E_property = plist.front(); E_property; E_property = E_property->next()) {
		PropertyInfo &p = E_property->get();

		if (p.usage & PROPERTY_USAGE_SUBGROUP) {
			// Setup a property sub-group.
			subgroup = p.name;
			subgroup_togglable_property = nullptr;

			subgroup_base = p.hint_string.get_slicec(',', 0);
			if (p.hint_string.get_slice_count(",") > 1) {
				section_depth = p.hint_string.get_slicec(',', 1).to_int();
			} else {
				section_depth = 0;
			}

			continue;

		} else if (p.usage & PROPERTY_USAGE_GROUP) {
			// Setup a property group.
			group = p.name;
			group_togglable_property = nullptr;

			group_base = p.hint_string.get_slicec(',', 0);
			if (p.hint_string.get_slice_count(",") > 1) {
				section_depth = p.hint_string.get_slicec(',', 1).to_int();
			} else {
				section_depth = 0;
			}

			subgroup = "";
			subgroup_base = "";
			subgroup_togglable_property = nullptr;

			continue;

		} else if (p.usage & PROPERTY_USAGE_CATEGORY) {
			// Setup a property category.
			group = "";
			group_base = "";
			group_togglable_property = nullptr;
			subgroup = "";
			subgroup_base = "";
			subgroup_togglable_property = nullptr;
			section_depth = 0;
			disable_favorite = false;

			vbox_per_path.clear();
			editor_inspector_array_per_prefix.clear();

			// `hint_script` should contain a native class name or a script path.
			// Otherwise the category was probably added via `@export_category` or `_get_property_list()`.
			const bool is_custom_category = p.hint_string.is_empty();

			// Iterate over remaining properties. If no properties in category, skip the category.
			List<PropertyInfo>::Element *N = E_property->next();
			bool valid = true;
			while (N) {
				if (!N->get().name.begins_with("metadata/_") && N->get().usage & PROPERTY_USAGE_EDITOR &&
						(!filter.is_empty() || !restrict_to_basic || (N->get().usage & PROPERTY_USAGE_EDITOR_BASIC_SETTING))) {
					break;
				}
				// Treat custom categories as second-level ones. Do not skip a normal category if it is followed by a custom one.
				// Skip in the other 3 cases (normal -> normal, custom -> custom, custom -> normal).
				if ((N->get().usage & PROPERTY_USAGE_CATEGORY) && (is_custom_category || !N->get().hint_string.is_empty())) {
					valid = false;
					break;
				}
				N = N->next();
			}
			if (!valid) {
				continue; // Empty, ignore it.
			}

			String category_tooltip;

			// Do not add an icon, do not change the current class (`doc_name`) for custom categories.
			if (is_custom_category) {
				category_tooltip = p.name;
			} else {
				doc_name = p.name;

				// Use category's owner script to update some of its information.
				if (!EditorNode::get_editor_data().is_type_recognized(p.name) && ResourceLoader::exists(p.hint_string, "Script")) {
					Ref<Script> scr = ResourceLoader::load(p.hint_string, "Script");
					if (scr.is_valid()) {
						doc_name = scr->get_doc_class_name();

						// Property favorites aren't compatible with built-in scripts.
						if (scr->is_built_in()) {
							disable_favorite = true;
						}
					}
				}

				if (use_doc_hints) {
					// `|` separators used in `EditorHelpBit`.
					category_tooltip = "class|" + doc_name + "|";
				}
			}

			if ((is_custom_category && !show_custom_categories) || (!is_custom_category && !show_standard_categories)) {
				continue;
			}

			// Hide the "MultiNodeEdit" category for MultiNodeEdit.
			if (Object::cast_to<MultiNodeEdit>(object) && p.name == "MultiNodeEdit") {
				continue;
			}

			// Create an EditorInspectorCategory and add it to the inspector.
			EditorInspectorCategory *category = memnew(EditorInspectorCategory);
			category->set_property_info(p);
			category->set_color_level(category_color_level);
			main_vbox->add_child(category);
			category_vbox = nullptr; // Reset.

			// Set the category info.
			category->set_tooltip_text(category_tooltip);
			if (!is_custom_category) {
				category->set_doc_class_name(doc_name);
			}

			// Add editors at the start of a category.
			for (Ref<EditorInspectorPlugin> &ped : valid_plugins) {
				ped->parse_category(object, p.name);
				_parse_added_editors(main_vbox, nullptr, ped);
			}

			continue;

		} else if (p.name.begins_with("metadata/_") || !(p.usage & PROPERTY_USAGE_EDITOR) || _is_property_disabled_by_feature_profile(p.name) ||
				(filter.is_empty() && restrict_to_basic && !(p.usage & PROPERTY_USAGE_EDITOR_BASIC_SETTING))) {
			// Ignore properties that are not supposed to be in the inspector.
			continue;
		}

		if (p.name == "script") {
			// Script should go into its own category.
			category_vbox = nullptr;
		}

		if (p.usage & PROPERTY_USAGE_HIGH_END_GFX && RS::get_singleton()->is_low_end()) {
			// Do not show this property in low end gfx.
			continue;
		}

		if (p.name == "script" && (hide_script || bool(object->call(SNAME("_hide_script_from_inspector"))))) {
			// Hide script variables from inspector if required.
			continue;
		}

		if (p.name.begins_with("metadata/") && bool(object->call(SNAME("_hide_metadata_from_inspector")))) {
			// Hide metadata from inspector if required.
			continue;
		}

		// Get the path for property.
		String path = p.name;

		// First check if we have an array that fits the prefix.
		String array_prefix = "";
		int array_index = -1;
		for (KeyValue<String, EditorInspectorArray *> &E : editor_inspector_array_per_prefix) {
			if (p.name.begins_with(E.key) && E.key.length() > array_prefix.length()) {
				array_prefix = E.key;
			}
		}

		if (!array_prefix.is_empty()) {
			// If we have an array element, find the according index in array.
			String str = p.name.trim_prefix(array_prefix);
			int to_char_index = 0;
			while (to_char_index < str.length()) {
				if (!is_digit(str[to_char_index])) {
					break;
				}
				to_char_index++;
			}
			if (to_char_index > 0) {
				array_index = str.left(to_char_index).to_int();
			} else {
				array_prefix = "";
			}
		}

		// Don't allow to favorite array items.
		if (!disable_favorite) {
			disable_favorite = !array_prefix.is_empty();
		}

		if (!array_prefix.is_empty()) {
			path = path.trim_prefix(array_prefix);
			int char_index = path.find_char('/');
			if (char_index >= 0) {
				path = path.right(-char_index - 1);
			} else {
				path = vformat(TTR("Element %s"), array_index);
			}
		} else {
			// Check if we exit or not a subgroup. If there is a prefix, remove it from the property label string.
			if (!subgroup.is_empty() && !subgroup_base.is_empty()) {
				if (path.begins_with(subgroup_base)) {
					path = path.trim_prefix(subgroup_base);
				} else if (subgroup_base.begins_with(path)) {
					// Keep it, this is used pretty often.
				} else {
					subgroup = ""; // The prefix changed, we are no longer in the subgroup.
					subgroup_togglable_property = nullptr;
				}
			}

			// Check if we exit or not a group. If there is a prefix, remove it from the property label string.
			if (!group.is_empty() && !group_base.is_empty() && subgroup.is_empty()) {
				if (path.begins_with(group_base)) {
					path = path.trim_prefix(group_base);
				} else if (group_base.begins_with(path)) {
					// Keep it, this is used pretty often.
				} else {
					group = ""; // The prefix changed, we are no longer in the group.
					group_togglable_property = nullptr;
					subgroup = "";
					subgroup_togglable_property = nullptr;
				}
			}

			// Add the group and subgroup to the path.
			if (!subgroup.is_empty()) {
				path = subgroup + "/" + path;
			}
			if (!group.is_empty()) {
				path = group + "/" + path;
			}
		}

		// Get the property label's string.
		String name_override = (path.contains_char('/')) ? path.substr(path.rfind_char('/') + 1) : path;
		String feature_tag;
		{
			const int dot = name_override.find_char('.');
			if (dot != -1) {
				feature_tag = name_override.substr(dot);
				name_override = name_override.substr(0, dot);
			}
		}
		name_override = name_override.uri_decode();

		// Don't localize script variables.
		EditorPropertyNameProcessor::Style name_style = property_name_style;
		if ((p.usage & PROPERTY_USAGE_SCRIPT_VARIABLE) && name_style == EditorPropertyNameProcessor::STYLE_LOCALIZED) {
			name_style = EditorPropertyNameProcessor::STYLE_CAPITALIZED;
		}
		// Metadata entries are accessed by String, so we should show the actual key name directly.
		if (path.begins_with("metadata/")) {
			name_style = EditorPropertyNameProcessor::STYLE_RAW;
		}
		const String property_label_string = EditorPropertyNameProcessor::get_singleton()->process_name(name_override, name_style, p.name, doc_name) + feature_tag;

		// Remove the property from the path.
		int idx = path.rfind_char('/');
		if (idx > -1) {
			path = path.left(idx);
		} else {
			path = "";
		}

		// Ignore properties that do not fit the filter.
		bool sub_inspector_use_filter = false;
		if (use_filter && !filter.is_empty()) {
			const String property_path = property_prefix + (path.is_empty() ? "" : path + "/") + name_override;
			if (!_property_path_matches(property_path, filter, property_name_style)) {
				if (!sub_inspectors_enabled || p.hint != PROPERTY_HINT_RESOURCE_TYPE) {
					continue;
				}

				Ref<Resource> res = object->get(p.name);
				if (res.is_null()) {
					continue;
				}

				// Check if the sub-resource has any properties that match the filter.
				if (!_resource_properties_matches(res, filter)) {
					continue;
				}

				sub_inspector_use_filter = true;
			}
		}

		// Recreate the category vbox if it was reset.
		if (category_vbox == nullptr) {
			category_vbox = memnew(VBoxContainer);
			category_vbox->set_theme_type_variation(SNAME("EditorPropertyContainer"));
			category_vbox->hide();
			main_vbox->add_child(category_vbox);
		}

		// Find the correct section/vbox to add the property editor to.
		VBoxContainer *root_vbox = array_prefix.is_empty() ? category_vbox : editor_inspector_array_per_prefix[array_prefix]->get_vbox(array_index);
		if (!root_vbox) {
			continue;
		}
		category_vbox->show();

		if (!vbox_per_path.has(root_vbox)) {
			vbox_per_path[root_vbox] = HashMap<String, VBoxContainer *>();
			vbox_per_path[root_vbox][""] = root_vbox;
		}

		VBoxContainer *current_vbox = root_vbox;
		String acc_path = "";
		int level = 1;

		Vector<String> components = path.split("/");
		for (int i = 0; i < components.size(); i++) {
			const String &component = components[i];
			acc_path += (i > 0) ? "/" + component : component;

			if (!vbox_per_path[root_vbox].has(acc_path)) {
				// If the section does not exists, create it.
				EditorInspectorSection *section = memnew(EditorInspectorSection);
				get_root_inspector()->get_v_scroll_bar()->connect(SceneStringName(value_changed), callable_mp(section, &EditorInspectorSection::reset_timer).unbind(1));
				_add_section_in_tree(section, current_vbox);
				sections.push_back(section);

				String label;
				String tooltip;

				// Don't localize groups for script variables.
				EditorPropertyNameProcessor::Style section_name_style = property_name_style;
				if ((p.usage & PROPERTY_USAGE_SCRIPT_VARIABLE) && section_name_style == EditorPropertyNameProcessor::STYLE_LOCALIZED) {
					section_name_style = EditorPropertyNameProcessor::STYLE_CAPITALIZED;
				}

				// Only process group label if this is not the group or subgroup.
				if ((i == 0 && component == group) || (i == 1 && component == subgroup)) {
					if (section_name_style == EditorPropertyNameProcessor::STYLE_LOCALIZED) {
						label = EditorPropertyNameProcessor::get_singleton()->translate_group_name(component);
						tooltip = component;
					} else {
						label = component;
						tooltip = EditorPropertyNameProcessor::get_singleton()->translate_group_name(component);
					}
				} else {
					label = EditorPropertyNameProcessor::get_singleton()->process_name(component, section_name_style, p.name, doc_name);
					tooltip = EditorPropertyNameProcessor::get_singleton()->process_name(component, EditorPropertyNameProcessor::get_tooltip_style(section_name_style), p.name, doc_name);
				}

				Color c = sscolor;
				c.a /= level;
				section->setup(acc_path, label, object, c, use_folding, section_depth, level);
				section->set_tooltip_text(tooltip);

				section->connect("section_toggled_by_user", callable_mp(this, &EditorInspector::_section_toggled_by_user));
				section->connect("property_keyed", callable_mp(this, &EditorInspector::_property_keyed));

				// Add editors at the start of a group.
				for (Ref<EditorInspectorPlugin> &ped : valid_plugins) {
					ped->parse_group(object, path);
					_parse_added_editors(section->get_vbox(), section, ped);
				}

				vbox_per_path[root_vbox][acc_path] = section->get_vbox();
			}

			current_vbox = vbox_per_path[root_vbox][acc_path];
			level = (MIN(level + 1, 4));
		}

		// If we did not find a section to add the property to, add it to the category vbox instead (the category vbox handles margins correctly).
		if (current_vbox == main_vbox) {
			category_vbox->show();
			current_vbox = category_vbox;
		}

		// Check if the property is an array counter, if so create a dedicated array editor for the array.
		if (p.usage & PROPERTY_USAGE_ARRAY) {
			EditorInspectorArray *editor_inspector_array = nullptr;
			StringName array_element_prefix;
			Color c = sscolor;
			c.a /= level;

			Vector<String> class_name_components = String(p.class_name).split(",");

			int page_size = 5;
			bool movable = true;
			bool is_const = false;
			bool numbered = false;
			bool foldable = use_folding;
			String add_button_text = TTRC("Add Element");
			String swap_method;
			for (int i = (p.type == Variant::NIL ? 1 : 2); i < class_name_components.size(); i++) {
				if (class_name_components[i].begins_with("page_size") && class_name_components[i].get_slice_count("=") == 2) {
					page_size = class_name_components[i].get_slicec('=', 1).to_int();
				} else if (class_name_components[i].begins_with("add_button_text") && class_name_components[i].get_slice_count("=") == 2) {
					add_button_text = class_name_components[i].get_slicec('=', 1).strip_edges();
				} else if (class_name_components[i] == "static") {
					movable = false;
				} else if (class_name_components[i] == "const") {
					is_const = true;
				} else if (class_name_components[i] == "numbered") {
					numbered = true;
				} else if (class_name_components[i] == "unfoldable") {
					foldable = false;
				} else if (class_name_components[i].begins_with("swap_method") && class_name_components[i].get_slice_count("=") == 2) {
					swap_method = class_name_components[i].get_slicec('=', 1).strip_edges();
				}
			}

			if (p.type == Variant::NIL) {
				// Setup the array to use a method to create/move/delete elements.
				array_element_prefix = class_name_components[0];
				editor_inspector_array = memnew(EditorInspectorArray(all_read_only));

				String array_label = path.contains_char('/') ? path.substr(path.rfind_char('/') + 1) : path;
				array_label = EditorPropertyNameProcessor::get_singleton()->process_name(property_label_string, property_name_style, p.name, doc_name);
				int page = per_array_page.has(array_element_prefix) ? per_array_page[array_element_prefix] : 0;
				editor_inspector_array->setup_with_move_element_function(object, p.hint_string, array_label, array_element_prefix, page, c, use_folding);
				editor_inspector_array->connect("page_change_request", callable_mp(this, &EditorInspector::_page_change_request).bind(array_element_prefix));
			} else if (p.type == Variant::INT) {
				// Setup the array to use the count property and built-in functions to create/move/delete elements.
				if (class_name_components.size() >= 2) {
					array_element_prefix = class_name_components[1];
					editor_inspector_array = memnew(EditorInspectorArray(all_read_only));
					int page = per_array_page.has(array_element_prefix) ? per_array_page[array_element_prefix] : 0;

					String array_label = class_name_components[0];
					if (property_name_style == EditorPropertyNameProcessor::STYLE_LOCALIZED) {
						array_label = EditorPropertyNameProcessor::get_singleton()->translate_group_name(array_label);
					}
					editor_inspector_array->setup_with_count_property(object, p.hint_string, array_label, p.name, array_element_prefix, page, c, foldable, movable, is_const, numbered, page_size, add_button_text, swap_method);
					editor_inspector_array->connect("page_change_request", callable_mp(this, &EditorInspector::_page_change_request).bind(array_element_prefix));
				}
			}

			if (editor_inspector_array) {
				_add_section_in_tree(editor_inspector_array, current_vbox);
				editor_inspector_array_per_prefix[array_element_prefix] = editor_inspector_array;
			}

			continue;
		}

		// Checkable and checked properties.
		bool checkable = false;
		bool checked = false;
		if (p.usage & PROPERTY_USAGE_CHECKABLE) {
			checkable = true;
			checked = p.usage & PROPERTY_USAGE_CHECKED;
		}

		bool property_read_only = (p.usage & PROPERTY_USAGE_READ_ONLY) || read_only;

		// Mark properties that would require an editor restart (mostly when editing editor settings).
		if (p.usage & PROPERTY_USAGE_RESTART_IF_CHANGED) {
			restart_request_props.insert(p.name);
		}

		String doc_path;
		String theme_item_name;
		String doc_tooltip_text;

		// Build the doc hint, to use as tooltip.
		if (use_doc_hints) {
			StringName classname = doc_name;
			if (!object_class.is_empty()) {
				classname = object_class;
			} else if (Object::cast_to<MultiNodeEdit>(object)) {
				classname = Object::cast_to<MultiNodeEdit>(object)->get_edited_class_name();
			} else if (classname == "") {
				classname = object->get_class_name();
				Resource *res = Object::cast_to<Resource>(object);
				if (res && !res->get_script().is_null()) {
					// Grab the script of this resource to get the evaluated script class.
					Ref<Script> scr = res->get_script();
					if (scr.is_valid()) {
						Vector<DocData::ClassDoc> docs = scr->get_documentation();
						if (!docs.is_empty()) {
							// The documentation of a GDScript's main class is at the end of the array.
							// Hacky because this isn't necessarily always guaranteed.
							classname = docs[docs.size() - 1].name;
						}
					}
				}
			}

			StringName propname = property_prefix + p.name;
			for (const KeyValue<String, String> &E : doc_property_class_remaps) {
				if (property_prefix.begins_with(E.key)) {
					propname = property_prefix.trim_prefix(E.key) + p.name;
					classname = E.value;
					break;
				}
			}

			bool found = false;

			// Small hack for theme_overrides. They are listed under Control, but come from another class.
			if ((classname == "Control" || classname == "Window") && p.name.begins_with("theme_override_")) {
				classname = get_edited_object()->get_class();
			}

			// Search for the doc path in the cache.
			HashMap<StringName, HashMap<StringName, DocCacheInfo>>::Iterator E = doc_cache.find(classname);
			if (E) {
				HashMap<StringName, DocCacheInfo>::Iterator F = E->value.find(propname);
				if (F) {
					found = true;
					doc_path = F->value.doc_path;
					theme_item_name = F->value.theme_item_name;
				}
			}

			if (!found) {
				DocTools *dd = EditorHelp::get_doc_data();
				// Do not cache the doc path information of scripts.
				bool is_native_class = ClassDB::class_exists(classname);

				HashMap<String, DocData::ClassDoc>::ConstIterator F = dd->class_list.find(classname);
				while (F) {
					Vector<String> slices = propname.string().split("/");
					// Check if it's a theme item first.
					if (slices.size() == 2 && slices[0].begins_with("theme_override_")) {
						for (int i = 0; i < F->value.theme_properties.size(); i++) {
							String doc_path_current = "class_theme_item:" + F->value.name + ":" + F->value.theme_properties[i].name;
							if (F->value.theme_properties[i].name == slices[1]) {
								doc_path = doc_path_current;
								theme_item_name = F->value.theme_properties[i].name;
							}
						}
					} else {
						for (int i = 0; i < F->value.properties.size(); i++) {
							String doc_path_current = "class_property:" + F->value.name + ":" + F->value.properties[i].name;
							if (F->value.properties[i].name == propname.string()) {
								doc_path = doc_path_current;
							}
						}
					}

					if (is_native_class) {
						DocCacheInfo cache_info;
						cache_info.doc_path = doc_path;
						cache_info.theme_item_name = theme_item_name;
						doc_cache[classname][propname] = cache_info;
					}

					if (!doc_path.is_empty() || F->value.inherits.is_empty()) {
						break;
					}
					// Couldn't find the doc path in the class itself, try its super class.
					F = dd->class_list.find(F->value.inherits);
				}
			}

			// `|` separators used in `EditorHelpBit`.
			if (theme_item_name.is_empty()) {
				if (p.name.contains("shader_parameter/")) {
					doc_tooltip_text = "property|" + p.class_name + "|" + property_prefix + propname;
				} else if (p.usage & PROPERTY_USAGE_INTERNAL) {
					doc_tooltip_text = "internal_property|" + classname + "|" + propname;
				} else {
					doc_tooltip_text = "property|" + classname + "|" + propname;
				}
			} else {
				doc_tooltip_text = "theme_item|" + classname + "|" + theme_item_name;
			}
		}

		// Only used for boolean types. Makes the section header a checkable group and adds tooltips.
		if (p.hint == PROPERTY_HINT_GROUP_ENABLE) {
			if (p.type == Variant::BOOL && (p.name.begins_with(group_base) || p.name.begins_with(subgroup_base))) {
				EditorInspectorSection *last_created_section = Object::cast_to<EditorInspectorSection>(current_vbox->get_parent());
				if (last_created_section) {
					bool valid = false;
					Variant value_checked = object->get(p.name, &valid);

					if (valid) {
						last_created_section->set_checkable(p.name, p.hint_string == "checkbox_only", value_checked.operator bool());
						last_created_section->set_keying(keying);

						if (p.name.begins_with(group_base)) {
							group_togglable_property = last_created_section;
						} else {
							subgroup_togglable_property = last_created_section;
						}

						if (use_doc_hints) {
							last_created_section->set_doc_path(doc_path);
							last_created_section->set_tooltip_text(doc_tooltip_text);
						}
						continue;
					}
				}
			} else {
				ERR_PRINT("PROPERTY_HINT_GROUP_ENABLE can only be used on boolean types and must have the same prefix as the group.");
			}
		}

		Vector<EditorInspectorPlugin::AddedEditor> editors;
		Vector<EditorInspectorPlugin::AddedEditor> late_editors;

		// Search for the inspector plugin that will handle the properties. Then add the correct property editor to it.
		for (Ref<EditorInspectorPlugin> &ped : valid_plugins) {
			bool exclusive = ped->parse_property(object, p.type, p.name, p.hint, p.hint_string, p.usage, wide_editors);

			for (const EditorInspectorPlugin::AddedEditor &F : ped->added_editors) {
				if (F.add_to_end) {
					late_editors.push_back(F);
				} else {
					editors.push_back(F);
				}
			}

			ped->added_editors.clear();

			if (exclusive) {
				break;
			}
		}

		editors.append_array(late_editors);

		const Node *node = Object::cast_to<Node>(object);

		Vector<SceneState::PackState> sstack;
		if (node != nullptr) {
			const Node *es = EditorNode::get_singleton()->get_edited_scene();
			sstack = PropertyUtils::get_node_states_stack(node, es);
		}

		for (int i = 0; i < editors.size(); i++) {
			EditorProperty *ep = Object::cast_to<EditorProperty>(editors[i].property_editor);
			const Vector<String> &properties = editors[i].properties;

			if (ep) {
				// Set all this before the control gets the ENTER_TREE notification.
				ep->object = object;

				_populate_property_map(ep, p, editors[i], properties, property_label_string);

				bool ep_disable_favorite = disable_favorite;
				bool ep_deletable = deletable_properties;

				if (p.name.begins_with("metadata/")) {
					ep_disable_favorite = true;
					if (property_read_only || all_read_only) {
						ep_deletable = false;
					} else {
						Variant _default = Variant();
						if (node != nullptr) {
							_default = PropertyUtils::get_property_default_value(node, p.name, nullptr, &sstack, false, nullptr, nullptr);
						}
						ep_deletable = _default == Variant();
					}
				}

				_apply_property_editor_flags(ep, sub_inspector_use_filter, ep_disable_favorite, property_read_only, all_read_only, checkable, checked, draw_warning, ep_deletable);
			}

			if (ep && ep->is_favoritable() && current_favorites.has(p.name)) {
				ep->favorited = true;
				favorites_to_add[group][subgroup].push_back(ep);

				if (group_togglable_property) {
					togglable_editor_inspector_sections[group] = group_togglable_property;
				}
				if (subgroup_togglable_property) {
					togglable_editor_inspector_sections[group + "/" + subgroup] = subgroup_togglable_property;
				}

				// A copy of the property editor created for the original position. Synced with the main entry.
				EditorProperty *ep_copy = instantiate_property_editor(object, p.type, p.name, p.hint, p.hint_string, p.usage, wide_editors);
				if (ep_copy) {
					ep_copy->object = object;

					_populate_property_map(ep_copy, p, editors[i], properties, property_label_string);
					_apply_property_editor_flags(ep_copy, sub_inspector_use_filter, disable_favorite, property_read_only, all_read_only, checkable, checked, draw_warning, deletable_properties);
					ep_copy->favorited = true;

					current_vbox->add_child(ep_copy);

					bool update_all = (p.usage & PROPERTY_USAGE_UPDATE_ALL_IF_MODIFIED);
					_connect_property_editor_signals(ep_copy, update_all);
					_apply_property_editor_doc(ep_copy, p, doc_tooltip_text, doc_path);
					_search_and_connect_sections(ep_copy, current_vbox->get_parent());

					_update_property_editor(ep_copy);
				}
			} else {
				current_vbox->add_child(editors[i].property_editor);

				if (ep) {
					_search_and_connect_sections(ep, current_vbox->get_parent());
				}
			}

			if (ep) {
				// Eventually, set other properties/signals after the property editor got added to the tree.
				bool update_all = (p.usage & PROPERTY_USAGE_UPDATE_ALL_IF_MODIFIED);
				_connect_property_editor_signals(ep, update_all);

				_apply_property_editor_doc(ep, p, doc_tooltip_text, doc_path);

				// If this property is favorited, it won't be in the tree yet. So don't do this setup right now.
				if (ep->is_inside_tree()) {
					_update_property_editor(ep);

					if (current_selected && ep->property == current_selected) {
						ep->select(current_focusable);
					}
				}
			}
		}
	}

	if (!current_favorites.is_empty()) {
		favorites_section->show();
		favorites_category->set_color_level(category_color_level);

		// Organize the favorited properties in their sections, to keep context and differentiate from others with the same name.
		bool is_localized = property_name_style == EditorPropertyNameProcessor::STYLE_LOCALIZED;
		for (const KeyValue<String, HashMap<String, LocalVector<EditorProperty *>>> &KV : favorites_to_add) {
			String section_name = KV.key;
			String tooltip;
			VBoxContainer *parent_vbox = favorites_vbox;
			if (!section_name.is_empty()) {
				favorites_groups_vbox->show();

				if (is_localized) {
					tooltip = section_name;
				} else {
					tooltip = EditorPropertyNameProcessor::get_singleton()->translate_group_name(section_name);
				}

				EditorInspectorSection *section = memnew(EditorInspectorSection);
				get_root_inspector()->get_v_scroll_bar()->connect(SceneStringName(value_changed), callable_mp(section, &EditorInspectorSection::reset_timer).unbind(1));
				favorites_groups_vbox->add_child(section);
				parent_vbox = section->get_vbox();

				section->setup("", section_name, object, sscolor, false);
				section->set_tooltip_text(tooltip);

				if (togglable_editor_inspector_sections.has(section_name)) {
					EditorInspectorSection *corresponding_section = togglable_editor_inspector_sections.get(section_name);

					bool valid = false;
					Variant value_checked = object->get(corresponding_section->related_enable_property, &valid);
					if (valid) {
						section->section = corresponding_section->section;
						section->label = corresponding_section->label;
						section->set_checkable(corresponding_section->related_enable_property, corresponding_section->checkbox_only, value_checked.operator bool());
						section->set_keying(keying);
						if (use_doc_hints) {
							section->set_doc_path(corresponding_section->doc_path);
							section->set_tooltip_text(corresponding_section->get_tooltip_text());
						}

						section->connect("section_toggled_by_user", callable_mp(this, &EditorInspector::_section_toggled_by_user));
						section->connect("property_keyed", callable_mp(this, &EditorInspector::_property_keyed));
						sections.push_back(section);
					}
				}
			}

			for (const KeyValue<String, LocalVector<EditorProperty *>> &KV2 : KV.value) {
				section_name = KV2.key;
				VBoxContainer *vbox = parent_vbox;
				if (!section_name.is_empty()) {
					if (is_localized) {
						tooltip = section_name;
					} else {
						tooltip = EditorPropertyNameProcessor::get_singleton()->translate_group_name(section_name);
					}

					EditorInspectorSection *section = memnew(EditorInspectorSection);
					get_root_inspector()->get_v_scroll_bar()->connect(SceneStringName(value_changed), callable_mp(section, &EditorInspectorSection::reset_timer).unbind(1));
					vbox->add_child(section);
					vbox = section->get_vbox();
					section->setup("", section_name, object, sscolor, false);
					section->set_tooltip_text(tooltip);

					if (togglable_editor_inspector_sections.has(KV.key + "/" + section_name)) {
						EditorInspectorSection *corresponding_section = togglable_editor_inspector_sections.get(KV.key + "/" + section_name);

						bool valid = false;
						Variant value_checked = object->get(corresponding_section->related_enable_property, &valid);
						if (valid) {
							section->section = corresponding_section->section;
							section->label = corresponding_section->label;
							section->set_checkable(corresponding_section->related_enable_property, corresponding_section->checkbox_only, value_checked.operator bool());
							section->set_keying(keying);
							if (use_doc_hints) {
								section->set_doc_path(corresponding_section->doc_path);
								section->set_tooltip_text(corresponding_section->get_tooltip_text());
							}

							section->connect("section_toggled_by_user", callable_mp(this, &EditorInspector::_section_toggled_by_user));
							section->connect("property_keyed", callable_mp(this, &EditorInspector::_property_keyed));
							sections.push_back(section);
						}
					}
				}

				for (EditorProperty *ep : KV2.value) {
					vbox->add_child(ep);

					_search_and_connect_sections(ep, vbox->get_parent());

					// Now that it's inside the tree, do the setup.
					_update_property_editor(ep);

					if (current_selected && ep->property == current_selected) {
						ep->select(current_focusable);
					}
				}
			}

			if (favorites_vbox->get_child_count() > 0) {
				favorites_vbox->show();
			}
		}

		// Show a separator if there's no category to clearly divide the properties.
		favorites_separator->hide();
		if (main_vbox->get_child_count() > 0) {
			EditorInspectorCategory *category = Object::cast_to<EditorInspectorCategory>(main_vbox->get_child(0));
			if (!category) {
				favorites_separator->show();
			}
		}

		// Clean up empty sections.
		for (List<EditorInspectorSection *>::Element *I = sections.back(); I;) {
			EditorInspectorSection *section = I->get();
			I = I->prev(); // Note: Advance before erasing element.
			if (section->get_vbox()->get_child_count() == 0) {
				sections.erase(section);
				vbox_per_path[main_vbox].erase(section->get_section());
				memdelete(section);
			}
		}
	}

	if (!hide_metadata && !object->call(SNAME("_hide_metadata_from_inspector"))) {
		// Add 4px of spacing between the "Add Metadata" button and the content above it.
		Control *spacer = memnew(Control);
		spacer->set_custom_minimum_size(Size2(0, 4) * EDSCALE);
		main_vbox->add_child(spacer);

		Button *add_md = memnew(EditorInspectorActionButton(TTRC("Add Metadata"), SNAME("Add")));
		add_md->connect(SceneStringName(pressed), callable_mp(this, &EditorInspector::_show_add_meta_dialog));
		main_vbox->add_child(add_md);
		if (all_read_only) {
			add_md->set_disabled(true);
		}
	}

	// Get the lists of to add at the end.
	for (Ref<EditorInspectorPlugin> &ped : valid_plugins) {
		ped->parse_end(object);
		_parse_added_editors(main_vbox, nullptr, ped);
	}

	if (is_main_editor_inspector()) {
		// Updating inspector might invalidate some editing owners.
		EditorNode::get_singleton()->hide_unused_editors();
	}

	if (root_inspector_was_following_focus) {
		get_root_inspector()->set_follow_focus(true);
	}
	use_folding = old_use_folding_state;

	// The minimum size of the properties could have changed.
	update_minimum_size();
}

void EditorInspector::update_property(const String &p_prop) {
	if (!editor_property_map.has(p_prop)) {
		return;
	}

	for (EditorProperty *E : editor_property_map[p_prop]) {
		E->update_property();
		E->update_editor_property_status();
		E->update_cache();
	}

	for (EditorInspectorSection *S : sections) {
		if (S->is_checkable()) {
			S->_property_edited(p_prop);
		}
	}
}

void EditorInspector::update_properties_recursive() {
	for (const KeyValue<StringName, List<EditorProperty *>> &F : editor_property_map) {
		for (EditorProperty *E : F.value) {
			E->update_properties_recursive();
		}
	}
}

void EditorInspector::_clear(bool p_hide_plugins) {
	begin_vbox->hide();
	while (begin_vbox->get_child_count()) {
		memdelete(begin_vbox->get_child(0));
	}

	favorites_section->hide();
	favorites_vbox->hide();
	while (favorites_vbox->get_child_count()) {
		memdelete(favorites_vbox->get_child(0));
	}
	favorites_groups_vbox->hide();
	while (favorites_groups_vbox->get_child_count()) {
		memdelete(favorites_groups_vbox->get_child(0));
	}

	while (main_vbox->get_child_count()) {
		memdelete(main_vbox->get_child(0));
	}

	property_selected = StringName();
	property_focusable = -1;
	editor_property_map.clear();
	sections.clear();
	pending.clear();
	restart_request_props.clear();

	if (p_hide_plugins && is_main_editor_inspector()) {
		EditorNode::get_singleton()->hide_unused_editors(this);
	}
}

Object *EditorInspector::get_edited_object() {
	Object *object = ObjectDB::get_instance(edited_object_id);
	return object;
}

Object *EditorInspector::get_next_edited_object() {
	return next_object;
}

void EditorInspector::cleanup_object() {
	if (!ObjectDB::get_instance(edited_object_id)) {
		_clear();
	}
}

void EditorInspector::edit(Object *p_object) {
	Object *object = ObjectDB::get_instance(edited_object_id);
	if (object == p_object) {
		return;
	}

	next_object = p_object; // Some plugins need to know the next edited object when clearing the inspector.
	if (object) {
		object->disconnect(CoreStringName(property_list_changed), callable_mp(this, &EditorInspector::_changed_callback));
		_clear();
	}
	per_array_page.clear();

	edited_object_id = p_object ? p_object->get_instance_id() : ObjectID();
	object = p_object;

	if (object) {
		update_scroll_request = 0; //reset
		if (scroll_cache.has(edited_object_id)) { // If exists, set something else.
			update_scroll_request = scroll_cache[edited_object_id]; // Done this way because wait until full size is accommodated.
		}
		object->connect(CoreStringName(property_list_changed), callable_mp(this, &EditorInspector::_changed_callback));

		can_favorite = Object::cast_to<Node>(object) || Object::cast_to<Resource>(object) || Object::cast_to<MultiNodeEdit>(object);
		_update_current_favorites();

		update_tree();
	}

	// Keep it available until the end so it works with both main and sub inspectors.
	next_object = nullptr;

	emit_signal(SNAME("edited_object_changed"));
}

void EditorInspector::set_keying(bool p_active) {
	if (keying == p_active) {
		return;
	}
	keying = p_active;
	_keying_changed();
}

void EditorInspector::_keying_changed() {
	for (const KeyValue<StringName, List<EditorProperty *>> &F : editor_property_map) {
		for (EditorProperty *E : F.value) {
			if (E) {
				E->set_keying(keying);
			}
		}
	}

	for (EditorInspectorSection *S : sections) {
		S->set_keying(keying);
	}
}

void EditorInspector::set_read_only(bool p_read_only) {
	if (p_read_only == read_only) {
		return;
	}
	read_only = p_read_only;
	update_tree();
}

EditorPropertyNameProcessor::Style EditorInspector::get_property_name_style() const {
	return property_name_style;
}

void EditorInspector::set_property_name_style(EditorPropertyNameProcessor::Style p_style) {
	if (property_name_style == p_style) {
		return;
	}
	property_name_style = p_style;
	update_tree();
}

void EditorInspector::set_use_settings_name_style(bool p_enable) {
	if (use_settings_name_style == p_enable) {
		return;
	}
	use_settings_name_style = p_enable;
	if (use_settings_name_style) {
		set_property_name_style(EditorPropertyNameProcessor::get_singleton()->get_settings_style());
	}
}

void EditorInspector::set_autoclear(bool p_enable) {
	autoclear = p_enable;
}

void EditorInspector::set_show_categories(bool p_show_standard, bool p_show_custom) {
	show_standard_categories = p_show_standard;
	show_custom_categories = p_show_custom;
	update_tree();
}

void EditorInspector::set_category_color_level(int p_color_level) {
	if (category_color_level != p_color_level) {
		category_color_level = p_color_level;
		update_tree();
	}
}

void EditorInspector::set_use_doc_hints(bool p_enable) {
	use_doc_hints = p_enable;
	update_tree();
}

void EditorInspector::set_hide_script(bool p_hide) {
	hide_script = p_hide;
	update_tree();
}

void EditorInspector::set_hide_metadata(bool p_hide) {
	hide_metadata = p_hide;
	update_tree();
}

void EditorInspector::set_use_filter(bool p_use) {
	use_filter = p_use;
	update_tree();
}

void EditorInspector::register_text_enter(Node *p_line_edit) {
	search_box = Object::cast_to<LineEdit>(p_line_edit);
	if (search_box) {
		search_box->connect(SceneStringName(text_changed), callable_mp(this, &EditorInspector::update_tree).unbind(1));
	}
}

void EditorInspector::set_use_folding(bool p_use_folding, bool p_update_tree) {
	use_folding = p_use_folding;

	if (p_update_tree) {
		update_tree();
	}
}

bool EditorInspector::is_using_folding() {
	return use_folding;
}

void EditorInspector::collapse_all_folding() {
	for (EditorInspectorSection *E : sections) {
		E->fold();
	}

	for (const KeyValue<StringName, List<EditorProperty *>> &F : editor_property_map) {
		for (EditorProperty *E : F.value) {
			E->collapse_all_folding();
		}
	}
}

void EditorInspector::expand_all_folding() {
	for (EditorInspectorSection *E : sections) {
		E->unfold();
	}
	for (const KeyValue<StringName, List<EditorProperty *>> &F : editor_property_map) {
		for (EditorProperty *E : F.value) {
			E->expand_all_folding();
		}
	}
}

void EditorInspector::expand_revertable() {
	HashSet<EditorInspectorSection *> sections_to_unfold[2];
	for (EditorInspectorSection *E : sections) {
		if (E->has_revertable_properties()) {
			sections_to_unfold[0].insert(E);
		}
	}

	// Climb up the hierarchy doing double buffering with the sets.
	int a = 0;
	int b = 1;
	while (sections_to_unfold[a].size()) {
		for (EditorInspectorSection *E : sections_to_unfold[a]) {
			E->unfold();

			Node *n = E->get_parent();
			while (n) {
				if (Object::cast_to<EditorInspector>(n)) {
					break;
				}
				if (Object::cast_to<EditorInspectorSection>(n) && !sections_to_unfold[a].has((EditorInspectorSection *)n)) {
					sections_to_unfold[b].insert((EditorInspectorSection *)n);
				}
				n = n->get_parent();
			}
		}

		sections_to_unfold[a].clear();
		SWAP(a, b);
	}

	for (const KeyValue<StringName, List<EditorProperty *>> &F : editor_property_map) {
		for (EditorProperty *E : F.value) {
			E->expand_revertable();
		}
	}
}

void EditorInspector::set_scroll_offset(int p_offset) {
	// This can be called before the container finishes sorting its children, so defer it.
	callable_mp((ScrollContainer *)this, &ScrollContainer::set_v_scroll).call_deferred(p_offset);
}

int EditorInspector::get_scroll_offset() const {
	return get_v_scroll();
}

void EditorInspector::set_use_wide_editors(bool p_enable) {
	wide_editors = p_enable;
}

void EditorInspector::set_root_inspector(EditorInspector *p_root_inspector) {
	root_inspector = p_root_inspector;
	// Only the root inspector should follow focus.
	set_follow_focus(false);
}

void EditorInspector::_section_toggled_by_user(const String &p_path, bool p_value) {
	_property_changed(p_path, p_value);
}

void EditorInspector::set_use_deletable_properties(bool p_enabled) {
	deletable_properties = p_enabled;
}

void EditorInspector::_page_change_request(int p_new_page, const StringName &p_array_prefix) {
	int prev_page = per_array_page.has(p_array_prefix) ? per_array_page[p_array_prefix] : 0;
	int new_page = MAX(0, p_new_page);
	if (new_page != prev_page) {
		per_array_page[p_array_prefix] = new_page;
		update_tree_pending = true;
	}
}

void EditorInspector::_edit_request_change(Object *p_object, const String &p_property) {
	Object *object = ObjectDB::get_instance(edited_object_id);
	if (object != p_object) { //may be undoing/redoing for a non edited object, so ignore
		return;
	}

	if (changing) {
		return;
	}

	if (p_property.is_empty()) {
		update_tree_pending = true;
	} else {
		pending.insert(p_property);
	}
}

void EditorInspector::_edit_set(const String &p_name, const Variant &p_value, bool p_refresh_all, const String &p_changed_field) {
	if (autoclear && editor_property_map.has(p_name)) {
		for (EditorProperty *E : editor_property_map[p_name]) {
			if (E->is_checkable()) {
				E->set_checked(true);
			}
		}
	}

	Object *object = ObjectDB::get_instance(edited_object_id);
	Variant new_value = p_value;

	// Check if we are setting a built-in resource from another scene.
	Resource *res = Object::cast_to<Resource>(new_value.get_validated_object());
	if (res && res->is_built_in()) {
		String src_domain = res->get_path().get_slice("::", 0);
		String owner_path;
		bool should_duplicate = false;
		Node *edited_node = Object::cast_to<Node>(get_edited_object());
		Ref<Resource> edited_res = Object::cast_to<Resource>(get_edited_object());
		if (edited_node) {
			if (edited_node->is_part_of_edited_scene()) {
				Node *edited_scene = EditorNode::get_singleton()->get_edited_scene();
				owner_path = edited_scene ? edited_scene->get_scene_file_path() : "";
			} else {
				do {
					owner_path = edited_node->get_scene_file_path();
					edited_node = edited_node->get_owner();
				} while (owner_path.is_empty() && edited_node != nullptr);
			}
			should_duplicate = owner_path != src_domain;
		} else if (edited_res.is_valid()) {
			owner_path = edited_res->get_path().get_slice("::", 0);
			should_duplicate = owner_path != src_domain;
		} else {
			// Edited object is RefCounted or Object. We can't know it's scope so we always duplicate.
			should_duplicate = true;
		}

		if (should_duplicate) {
			Resource *revert_res = Object::cast_to<Resource>(EditorPropertyRevert::get_property_revert_value(object, p_name, nullptr).get_validated_object());
			if (res != revert_res) { // Only duplicate the resource if the new value is different from the default.
				Ref<Resource> duplicated_res = res->duplicate();
				EditorNode::setup_built_in_resource(duplicated_res, owner_path);
				new_value = duplicated_res;
			}
		}
	}

	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	if (!undo_redo || bool(object->call(SNAME("_dont_undo_redo")))) {
		object->set(p_name, new_value);
		if (p_refresh_all) {
			_edit_request_change(object, "");
		} else {
			_edit_request_change(object, p_name);
		}

		emit_signal(_prop_edited, p_name);
	} else if (Object::cast_to<MultiNodeEdit>(object)) {
		Object::cast_to<MultiNodeEdit>(object)->set_property_field(p_name, new_value, p_changed_field);
		_edit_request_change(object, p_name);
		emit_signal(_prop_edited, p_name);
	} else if (Object::cast_to<EditorDebuggerRemoteObjects>(object)) {
		Object::cast_to<EditorDebuggerRemoteObjects>(object)->set_property_field(p_name, new_value, p_changed_field);
		_edit_request_change(object, p_name);
		emit_signal(_prop_edited, p_name);
	} else {
		undo_redo->create_action(vformat(TTR("Set %s"), p_name), UndoRedo::MERGE_ENDS, nullptr, false, mark_unsaved);
		undo_redo->add_do_property(object, p_name, new_value);
		bool valid = false;
		Variant value = object->get(p_name, &valid);
		Variant::Type type = new_value.get_type();
		Variant::Type prev_type = value.get_type();
		if (valid) {
			if (Object::cast_to<Control>(object) && (p_name == "anchors_preset" || p_name == "layout_mode")) {
				undo_redo->add_undo_method(object, "_edit_set_state", Object::cast_to<Control>(object)->_edit_get_state());
			} else {
				undo_redo->add_undo_property(object, p_name, value);
			}
			Node *N = Object::cast_to<Node>(object);
			bool double_counting = Object::cast_to<Node>(new_value) == N || Object::cast_to<Node>(value) == N;
			if (N && !double_counting && (type == Variant::OBJECT || type == Variant::ARRAY || type == Variant::DICTIONARY || prev_type == Variant::OBJECT || prev_type == Variant::ARRAY || prev_type == Variant::DICTIONARY) && value != new_value) {
				undo_redo->add_do_method(EditorNode::get_singleton(), "update_node_reference", value, N, true);
				undo_redo->add_do_method(EditorNode::get_singleton(), "update_node_reference", new_value, N, false);
				// Perhaps an inefficient way of updating the resource count.
				// We could go in depth and check which Resource values changed/got removed and which ones stayed the same, but this is more readable at the moment.
				undo_redo->add_undo_method(EditorNode::get_singleton(), "update_node_reference", new_value, N, true);
				undo_redo->add_undo_method(EditorNode::get_singleton(), "update_node_reference", value, N, false);
			}
		}

		List<StringName> linked_properties;
		ClassDB::get_linked_properties_info(object->get_class_name(), p_name, &linked_properties);

		for (const StringName &linked_prop : linked_properties) {
			valid = false;
			Variant undo_value = object->get(linked_prop, &valid);
			if (valid) {
				undo_redo->add_undo_property(object, linked_prop, undo_value);
			}
		}

		const PackedStringArray linked_properties_dynamic = object->call(SNAME("_get_linked_undo_properties"), p_name, new_value);
		for (const String &prop : linked_properties_dynamic) {
			valid = false;
			Variant undo_value = object->get(prop, &valid);
			if (valid) {
				undo_redo->add_undo_property(object, prop, undo_value);
			}
		}

		Variant v_undo_redo = undo_redo;
		Variant v_object = object;
		Variant v_name = p_name;
		const Vector<Callable> &callbacks = EditorNode::get_editor_data().get_undo_redo_inspector_hook_callback();
		for (const Callable &callback : callbacks) {
			const Variant *p_arguments[] = { &v_undo_redo, &v_object, &v_name, &new_value };
			Variant return_value;
			Callable::CallError call_error;

			callback.callp(p_arguments, 4, return_value, call_error);
			if (call_error.error != Callable::CallError::CALL_OK) {
				ERR_PRINT("Invalid UndoRedo callback.");
			}
		}

		if (p_refresh_all) {
			undo_redo->add_do_method(this, "_edit_request_change", object, "");
			undo_redo->add_undo_method(this, "_edit_request_change", object, "");
		} else {
			undo_redo->add_do_method(this, "_edit_request_change", object, p_name);
			undo_redo->add_undo_method(this, "_edit_request_change", object, p_name);
		}

		Resource *r = Object::cast_to<Resource>(object);

		if (r) {
			//Setting a Subresource. Since there's possibly multiple Nodes referencing 'r', we need to link them to the Subresource.
			List<Node *> shared_nodes = EditorNode::get_singleton()->get_resource_node_list(r);
			for (Node *N : shared_nodes) {
				if ((type == Variant::OBJECT || type == Variant::ARRAY || type == Variant::DICTIONARY || prev_type == Variant::OBJECT || prev_type == Variant::ARRAY || prev_type == Variant::DICTIONARY) && value != new_value) {
					undo_redo->add_do_method(EditorNode::get_singleton(), "update_node_reference", value, N, true);
					undo_redo->add_do_method(EditorNode::get_singleton(), "update_node_reference", new_value, N, false);
					// Perhaps an inefficient way of updating the resource count.
					// We could go in depth and check which Resource values changed/got removed and which ones stayed the same, but this is more readable at the moment.
					undo_redo->add_undo_method(EditorNode::get_singleton(), "update_node_reference", new_value, N, true);
					undo_redo->add_undo_method(EditorNode::get_singleton(), "update_node_reference", value, N, false);
				}
			}
			if (String(p_name) == "resource_local_to_scene") {
				bool prev = object->get(p_name);
				bool next = new_value;
				if (next) {
					undo_redo->add_do_method(r, "setup_local_to_scene");
				}
				if (prev) {
					undo_redo->add_undo_method(r, "setup_local_to_scene");
				}
			}
		}
		undo_redo->add_do_method(this, "emit_signal", _prop_edited, p_name);
		undo_redo->add_undo_method(this, "emit_signal", _prop_edited, p_name);
		undo_redo->commit_action();
	}

	if (editor_property_map.has(p_name)) {
		for (EditorProperty *E : editor_property_map[p_name]) {
			E->update_editor_property_status();
		}
	}
}

void EditorInspector::_property_changed(const String &p_path, const Variant &p_value, const String &p_name, bool p_changing, bool p_update_all) {
	// The "changing" variable must be true for properties that trigger events as typing occurs,
	// like "text_changed" signal. E.g. text property of Label, Button, RichTextLabel, etc.
	if (p_changing) {
		changing++;
	}

	_edit_set(p_path, p_value, p_update_all, p_name);

	if (p_changing) {
		changing--;
	}

	if (restart_request_props.has(p_path)) {
		emit_signal(SNAME("restart_requested"));
	}
}

void EditorInspector::_multiple_properties_changed(const Vector<String> &p_paths, const Array &p_values, bool p_changing) {
	ERR_FAIL_COND(p_paths.is_empty() || p_values.is_empty());
	ERR_FAIL_COND(p_paths.size() != p_values.size());
	String names;
	for (int i = 0; i < p_paths.size(); i++) {
		if (i > 0) {
			names += ",";
		}
		names += p_paths[i];
	}
	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	// TRANSLATORS: This is describing a change to multiple properties at once. The parameter is a list of property names.
	undo_redo->create_action(vformat(TTR("Set Multiple: %s"), names), UndoRedo::MERGE_ENDS);
	for (int i = 0; i < p_paths.size(); i++) {
		_edit_set(p_paths[i], p_values[i], false, "");
		if (restart_request_props.has(p_paths[i])) {
			emit_signal(SNAME("restart_requested"));
		}
	}
	if (p_changing) {
		changing++;
	}
	undo_redo->commit_action();
	if (p_changing) {
		changing--;
	}
}

void EditorInspector::_property_keyed(const String &p_path, bool p_advance) {
	Object *object = ObjectDB::get_instance(edited_object_id);
	if (!object) {
		return;
	}

	// The second parameter could be null, causing the event to fire with less arguments, so use the pointer call which preserves it.
	const Variant args[3] = { p_path, object->get(p_path), p_advance };
	const Variant *argp[3] = { &args[0], &args[1], &args[2] };
	emit_signalp(SNAME("property_keyed"), argp, 3);
}

void EditorInspector::_property_deleted(const String &p_path) {
	Object *object = ObjectDB::get_instance(edited_object_id);
	if (!object) {
		return;
	}

	if (p_path.begins_with("metadata/")) {
		String name = p_path.replace_first("metadata/", "");
		EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
		undo_redo->create_action(vformat(TTR("Remove metadata %s"), name));
		undo_redo->add_do_method(object, "remove_meta", name);
		undo_redo->add_undo_method(object, "set_meta", name, object->get_meta(name));
		undo_redo->commit_action();
	}

	if (restart_request_props.has(p_path)) {
		emit_signal(SNAME("restart_requested"));
	}
	emit_signal(SNAME("property_deleted"), p_path);
}

void EditorInspector::_property_keyed_with_value(const String &p_path, const Variant &p_value, bool p_advance) {
	Object *object = ObjectDB::get_instance(edited_object_id);
	if (!object) {
		return;
	}

	// The second parameter could be null, causing the event to fire with less arguments, so use the pointer call which preserves it.
	const Variant args[3] = { p_path, p_value, p_advance };
	const Variant *argp[3] = { &args[0], &args[1], &args[2] };
	emit_signalp(SNAME("property_keyed"), argp, 3);
}

void EditorInspector::_property_checked(const String &p_path, bool p_checked) {
	Object *object = ObjectDB::get_instance(edited_object_id);
	if (!object) {
		return;
	}

	//property checked
	if (autoclear) {
		if (!p_checked) {
			_edit_set(p_path, Variant(), false, "");
		} else {
			Variant to_create;
			Control *control = Object::cast_to<Control>(object);
			if (control && p_path.begins_with("theme_override_")) {
				to_create = control->get_used_theme_item(p_path);
			} else {
				List<PropertyInfo> pinfo;
				object->get_property_list(&pinfo);
				for (const PropertyInfo &E : pinfo) {
					if (E.name == p_path) {
						Callable::CallError ce;
						Variant::construct(E.type, to_create, nullptr, 0, ce);
						break;
					}
				}
			}
			_edit_set(p_path, to_create, false, "");
		}

		if (editor_property_map.has(p_path)) {
			for (EditorProperty *E : editor_property_map[p_path]) {
				E->set_checked(p_checked);
				E->update_property();
				E->update_editor_property_status();
				E->update_cache();
			}
		}
	} else {
		emit_signal(SNAME("property_toggled"), p_path, p_checked);
	}
}

void EditorInspector::_property_pinned(const String &p_path, bool p_pinned) {
	Object *object = ObjectDB::get_instance(edited_object_id);
	if (!object) {
		return;
	}

	Node *node = Object::cast_to<Node>(object);
	ERR_FAIL_NULL(node);

	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	undo_redo->create_action(vformat(p_pinned ? TTR("Pinned %s") : TTR("Unpinned %s"), p_path));
	undo_redo->add_do_method(node, "_set_property_pinned", p_path, p_pinned);
	undo_redo->add_undo_method(node, "_set_property_pinned", p_path, !p_pinned);
	if (editor_property_map.has(p_path)) {
		for (List<EditorProperty *>::Element *E = editor_property_map[p_path].front(); E; E = E->next()) {
			undo_redo->add_do_method(E->get(), "_update_editor_property_status");
			undo_redo->add_undo_method(E->get(), "_update_editor_property_status");
		}
	}
	undo_redo->commit_action();
}

void EditorInspector::_property_selected(const String &p_path, int p_focusable) {
	property_selected = p_path;
	property_focusable = p_focusable;
	// Deselect the others.
	for (const KeyValue<StringName, List<EditorProperty *>> &F : editor_property_map) {
		if (F.key == property_selected) {
			continue;
		}
		for (EditorProperty *E : F.value) {
			if (E->is_selected()) {
				E->deselect();
			}
		}
	}

	emit_signal(SNAME("property_selected"), p_path);
}

void EditorInspector::_object_id_selected(const String &p_path, ObjectID p_id) {
	emit_signal(SNAME("object_id_selected"), p_id);
}

void EditorInspector::_resource_selected(const String &p_path, Ref<Resource> p_resource) {
	emit_signal(SNAME("resource_selected"), p_resource, p_path);
}

void EditorInspector::_node_removed(Node *p_node) {
	Object *object = ObjectDB::get_instance(edited_object_id);
	if (p_node == object) {
		edit(nullptr);
	}
}

void EditorInspector::_update_current_favorites() {
	current_favorites.clear();
	if (!can_favorite) {
		return;
	}

	HashMap<String, PackedStringArray> favorites = EditorSettings::get_singleton()->get_favorite_properties();

	// Fetch script properties.
	Object *object = ObjectDB::get_instance(edited_object_id);
	Ref<Script> scr = object->get_script();
	if (scr.is_valid()) {
		List<PropertyInfo> plist;
		// FIXME: Only properties from a saved script will be available, unsaved ones will be ignored.
		// Can cause a little wonkiness, while nothing serious, would be nice to find a way to get
		// unsaved ones without needing to get the entire property list of an object.
		scr->get_script_property_list(&plist);

		String path;
		HashMap<String, LocalVector<String>> props;

		for (PropertyInfo &p : plist) {
			if (p.usage & PROPERTY_USAGE_CATEGORY) {
				path = favorites.has(p.hint_string) ? p.hint_string : String();
			} else if (p.usage & PROPERTY_USAGE_SCRIPT_VARIABLE && !path.is_empty()) {
				props[path].push_back(p.name);
			}
		}

		// Add favorited properties while removing invalid ones.
		bool invalid_props = false;
		for (const KeyValue<String, LocalVector<String>> &KV : props) {
			path = KV.key;
			for (int i = 0; i < favorites[path].size(); i++) {
				String prop = favorites[path][i];
				if (KV.value.has(prop)) {
					current_favorites.append(prop);
				} else {
					invalid_props = true;
					favorites[path].erase(prop);
					i--;
				}
			}

			if (favorites[path].is_empty()) {
				favorites.erase(path);
			}
		}

		if (invalid_props) {
			EditorSettings::get_singleton()->set_favorite_properties(favorites);
		}
	}

	// Fetch built-in properties.
	const MultiNodeEdit *multi_node_edit = Object::cast_to<MultiNodeEdit>(object);
	StringName class_name = multi_node_edit ? multi_node_edit->get_edited_class_name() : object->get_class_name();
	for (const KeyValue<String, PackedStringArray> &KV : favorites) {
		if (ClassDB::is_parent_class(class_name, KV.key)) {
			current_favorites.append_array(KV.value);
		}
	}
}

void EditorInspector::_set_property_favorited(const String &p_path, bool p_favorited) {
	Object *object = ObjectDB::get_instance(edited_object_id);
	if (!object) {
		return;
	}

	const MultiNodeEdit *mne = Object::cast_to<MultiNodeEdit>(object);
	StringName validate_name = mne ? mne->get_edited_class_name() : object->get_class_name();
	StringName class_name;

	String theme_property;
	if (p_path.begins_with("theme_override_")) {
		theme_property = p_path.get_slicec('/', 1);
	}

	while (!validate_name.is_empty()) {
		class_name = validate_name;

		if (!theme_property.is_empty()) { // Deal with theme properties.
			bool found = false;
			HashMap<String, DocData::ClassDoc>::ConstIterator F = EditorHelp::get_doc_data()->class_list.find(class_name);
			if (F) {
				for (const DocData::ThemeItemDoc &prop : F->value.theme_properties) {
					if (prop.name == theme_property) {
						found = true;
						break;
					}
				}
			}

			if (found) {
				break;
			}
		} else if (ClassDB::has_property(class_name, p_path, true)) { // Check if the property is built-in.
			break;
		}

		validate_name = ClassDB::get_parent_class_nocheck(class_name);
	}

	// "script" isn't a real property, so a hack is necessary.
	if (validate_name.is_empty() && p_path != "script") {
		class_name = "";
	}

	if (class_name.is_empty()) {
		// Check if it's part of a script.
		Ref<Script> scr = object->get_script();
		if (scr.is_valid()) {
			List<PropertyInfo> plist;
			scr->get_script_property_list(&plist);

			String path;
			for (PropertyInfo &p : plist) {
				if (p.usage & PROPERTY_USAGE_CATEGORY) {
					path = p.hint_string;
				} else if (p.usage & PROPERTY_USAGE_SCRIPT_VARIABLE && p.name == p_path) {
					class_name = path;
					break;
				}
			}
		}

		ERR_FAIL_COND_MSG(class_name.is_empty(), "Can't favorite invalid property. If said property was from a script and recently renamed, try saving it first.");
	}

	HashMap<String, PackedStringArray> favorites = EditorSettings::get_singleton()->get_favorite_properties();
	if (p_favorited) {
		current_favorites.append(p_path);
		favorites[class_name].append(p_path);
	} else {
		current_favorites.erase(p_path);

		if (favorites.has(class_name) && favorites[class_name].has(p_path)) {
			if (favorites[class_name].size() > 1) {
				favorites[class_name].erase(p_path);
			} else {
				favorites.erase(class_name);
			}
		}
	}
	EditorSettings::get_singleton()->set_favorite_properties(favorites);

	update_tree();
}

void EditorInspector::_clear_current_favorites() {
	current_favorites.clear();

	HashMap<String, PackedStringArray> favorites = EditorSettings::get_singleton()->get_favorite_properties();

	Object *object = ObjectDB::get_instance(edited_object_id);
	Ref<Script> scr = object->get_script();
	if (scr.is_valid()) {
		List<PropertyInfo> plist;
		scr->get_script_property_list(&plist);

		for (PropertyInfo &p : plist) {
			if (p.usage & PROPERTY_USAGE_CATEGORY && favorites.has(p.hint_string)) {
				favorites.erase(p.hint_string);
			}
		}
	}

	StringName class_name = object->get_class_name();
	while (class_name) {
		if (favorites.has(class_name)) {
			favorites.erase(class_name);
		}

		class_name = ClassDB::get_parent_class(class_name);
	}

	EditorSettings::get_singleton()->set_favorite_properties(favorites);
	update_tree();
}

void EditorInspector::_notification(int p_what) {
	switch (p_what) {
		case NOTIFICATION_TRANSLATION_CHANGED: {
			update_tree_pending = true;
		} break;

		case NOTIFICATION_THEME_CHANGED: {
			if (updating_theme) {
				break;
			}

			theme_cache.prop_subsection = get_theme_color(SNAME("prop_subsection"), EditorStringName(Editor));

			initialize_section_theme(section_theme_cache, this);
			initialize_category_theme(category_theme_cache, this);
			initialize_property_theme(property_theme_cache, this);
		} break;

		case NOTIFICATION_READY: {
			if (EditorFeatureProfileManager::get_singleton()) {
				EditorFeatureProfileManager::get_singleton()->connect("current_feature_profile_changed", callable_mp(this, &EditorInspector::_feature_profile_changed));
			}
			set_process(is_visible_in_tree());
			if (!is_sub_inspector()) {
				get_tree()->connect("node_removed", callable_mp(this, &EditorInspector::_node_removed));
			}
		} break;

		case NOTIFICATION_PREDELETE: {
			if (!is_sub_inspector() && is_inside_tree()) {
				get_tree()->disconnect("node_removed", callable_mp(this, &EditorInspector::_node_removed));
			}
			edit(nullptr);
		} break;

		case NOTIFICATION_VISIBILITY_CHANGED: {
			set_process(is_visible_in_tree());
		} break;

		case NOTIFICATION_PROCESS: {
			if (update_scroll_request >= 0) {
				callable_mp((Range *)get_v_scroll_bar(), &Range::set_value).call_deferred(update_scroll_request);
				update_scroll_request = -1;
			}
			if (update_tree_pending) {
				refresh_countdown = float(EDITOR_GET("docks/property_editor/auto_refresh_interval"));
			} else if (refresh_countdown > 0) {
				refresh_countdown -= get_process_delta_time();
				if (refresh_countdown <= 0) {
					for (const KeyValue<StringName, List<EditorProperty *>> &F : editor_property_map) {
						for (EditorProperty *E : F.value) {
							if (E && !E->is_cache_valid()) {
								E->update_property();
								E->update_editor_property_status();
								E->update_cache();
							}
						}
					}

					for (EditorInspectorSection *S : sections) {
						S->update_property();
					}

					refresh_countdown = float(EDITOR_GET("docks/property_editor/auto_refresh_interval"));
				}
			}

			changing++;

			if (update_tree_pending) {
				update_tree();
				update_tree_pending = false;
			} else {
				for (const StringName &prop : pending) {
					if (editor_property_map.has(prop)) {
						for (EditorProperty *E : editor_property_map[prop]) {
							E->update_property();
							E->update_editor_property_status();
							E->update_cache();
						}
					}
				}

				for (EditorInspectorSection *S : sections) {
					S->update_property();
				}
			}

			pending.clear();

			changing--;
		} break;

		case EditorSettings::NOTIFICATION_EDITOR_SETTINGS_CHANGED: {
			if (use_settings_name_style && EditorSettings::get_singleton()->check_changed_settings_in_group("interface/editor/localization/localize_settings")) {
				EditorPropertyNameProcessor::Style style = EditorPropertyNameProcessor::get_settings_style();
				if (property_name_style != style) {
					property_name_style = style;
					update_tree_pending = true;
				}
			}

			if (EditorSettings::get_singleton()->check_changed_settings_in_group("interface/inspector")) {
				update_tree_pending = true;
			}
		} break;
	}
}

void EditorInspector::_changed_callback() {
	//this is called when property change is notified via notify_property_list_changed()
	Object *object = ObjectDB::get_instance(edited_object_id);
	if (object != nullptr) {
		_update_current_favorites();
		_edit_request_change(object, String());
	}
}

void EditorInspector::_vscroll_changed(double p_offset) {
	if (update_scroll_request >= 0) { //waiting, do nothing
		return;
	}

	if (edited_object_id.is_valid()) {
		scroll_cache[edited_object_id] = p_offset;
	}
}

void EditorInspector::set_scroll_cache(ObjectID p_id, int p_offset) {
	scroll_cache[p_id] = p_offset;
}

void EditorInspector::remove_scroll_cache(ObjectID p_id) {
	scroll_cache.erase(p_id);
}

void EditorInspector::set_property_prefix(const String &p_prefix) {
	property_prefix = p_prefix;
}

String EditorInspector::get_property_prefix() const {
	return property_prefix;
}

void EditorInspector::add_custom_property_description(const String &p_class, const String &p_property, const String &p_description) {
	const String key = vformat("property|%s|%s", p_class, p_property);
	custom_property_descriptions[key] = p_description;
}

String EditorInspector::get_custom_property_description(const String &p_property) const {
	HashMap<String, String>::ConstIterator E = custom_property_descriptions.find(p_property);
	if (E) {
		return TTR(E->value);
	}
	return "";
}

void EditorInspector::remap_doc_property_class(const String &p_property_prefix, const String &p_class) {
	doc_property_class_remaps[p_property_prefix] = p_class;
}

void EditorInspector::set_object_class(const String &p_class) {
	object_class = p_class;
}

String EditorInspector::get_object_class() const {
	return object_class;
}

void EditorInspector::_feature_profile_changed() {
	update_tree();
}

void EditorInspector::set_restrict_to_basic_settings(bool p_restrict) {
	restrict_to_basic = p_restrict;
	update_tree();
}

void EditorInspector::set_property_clipboard(EditorInspector::PropertyClipboard::Type p_type, const Variant &p_value) {
	property_clipboard.type = p_type;
	property_clipboard.value = p_value;
}

void EditorInspector::set_property_clipboard_property_value(const Variant &p_value) {
	property_clipboard.type = EditorInspector::PropertyClipboard::Type::PROPERTY;
	property_clipboard.value = p_value;
}

Variant EditorInspector::get_property_clipboard_property_value() {
	if (get_property_clipboard_type() == EditorInspector::PropertyClipboard::Type::PROPERTY) {
		return get_property_clipboard_value();
	} else {
		return Variant();
	}
}

void EditorInspector::_show_add_meta_dialog() {
	if (!add_meta_dialog) {
		add_meta_dialog = memnew(AddMetadataDialog());
		add_meta_dialog->connect(SceneStringName(confirmed), callable_mp(this, &EditorInspector::_add_meta_confirm));
		add_child(add_meta_dialog);
	}

	StringName dialog_title;
	Object *object = ObjectDB::get_instance(edited_object_id);
	Node *node = Object::cast_to<Node>(object);
	// If object is derived from Node use node name, if derived from Resource use classname.
	dialog_title = node ? node->get_name() : StringName(object->get_class());

	List<StringName> existing_meta_keys;
	object->get_meta_list(&existing_meta_keys);
	add_meta_dialog->open(dialog_title, existing_meta_keys);
}

void EditorInspector::_add_meta_confirm() {
	Object *object = ObjectDB::get_instance(edited_object_id);
	// Ensure metadata is unfolded when adding a new metadata.
	object->editor_set_section_unfold("metadata", true);

	String name = add_meta_dialog->get_meta_name();
	EditorUndoRedoManager *undo_redo = EditorUndoRedoManager::get_singleton();
	undo_redo->create_action(vformat(TTR("Add metadata %s"), name));
	undo_redo->add_do_method(object, "set_meta", name, add_meta_dialog->get_meta_defval());
	undo_redo->add_undo_method(object, "remove_meta", name);
	undo_redo->commit_action();
}

EditorInspector *EditorInspector::_get_control_parent_inspector(Control *p_control) {
	{
		EditorInspector *inspector = Object::cast_to<EditorInspector>(p_control);
		if (inspector) {
			return inspector;
		}
	}

	Control *parent = p_control->get_parent_control();
	while (parent) {
		EditorInspector *inspector = Object::cast_to<EditorInspector>(parent);
		if (inspector) {
			return inspector;
		}
		parent = parent->get_parent_control();
	}
	return nullptr;
}

void EditorInspector::_bind_methods() {
	ClassDB::bind_method(D_METHOD("edit", "object"), &EditorInspector::edit);
	ClassDB::bind_method("_edit_request_change", &EditorInspector::_edit_request_change);
	ClassDB::bind_method("get_selected_path", &EditorInspector::get_selected_path);
	ClassDB::bind_method("get_edited_object", &EditorInspector::get_edited_object);
	ClassDB::bind_method("collapse_all_folding", &EditorInspector::collapse_all_folding);
	ClassDB::bind_method("expand_all_folding", &EditorInspector::expand_all_folding);
	ClassDB::bind_method("expand_revertable", &EditorInspector::expand_revertable);

	ClassDB::bind_static_method("EditorInspector", D_METHOD("instantiate_property_editor", "object", "type", "path", "hint", "hint_text", "usage", "wide"), &EditorInspector::instantiate_property_editor, DEFVAL(false));
	ClassDB::bind_static_method("EditorInspector", D_METHOD("create_default_inspector", "filter_line_edit"), &EditorInspector::create_default_inspector, DEFVAL(Variant()));

	ClassDB::bind_static_method("EditorInspector", D_METHOD("set_property_clipboard", "value"), &EditorInspector::set_property_clipboard_property_value);
	ClassDB::bind_static_method("EditorInspector", "get_property_clipboard", &EditorInspector::get_property_clipboard_property_value);

	ADD_SIGNAL(MethodInfo("property_selected", PropertyInfo(Variant::STRING, "property")));
	ADD_SIGNAL(MethodInfo("property_keyed", PropertyInfo(Variant::STRING, "property"), PropertyInfo(Variant::NIL, "value", PROPERTY_HINT_NONE, "", PROPERTY_USAGE_NIL_IS_VARIANT), PropertyInfo(Variant::BOOL, "advance")));
	ADD_SIGNAL(MethodInfo("property_deleted", PropertyInfo(Variant::STRING, "property")));
	ADD_SIGNAL(MethodInfo("resource_selected", PropertyInfo(Variant::OBJECT, "resource", PROPERTY_HINT_RESOURCE_TYPE, Resource::get_class_static()), PropertyInfo(Variant::STRING, "path")));
	ADD_SIGNAL(MethodInfo("object_id_selected", PropertyInfo(Variant::INT, "id")));
	ADD_SIGNAL(MethodInfo("property_edited", PropertyInfo(Variant::STRING, "property")));
	ADD_SIGNAL(MethodInfo("property_toggled", PropertyInfo(Variant::STRING, "property"), PropertyInfo(Variant::BOOL, "checked")));
	ADD_SIGNAL(MethodInfo("edited_object_changed"));
	ADD_SIGNAL(MethodInfo("restart_requested"));
}

EditorInspector::EditorInspector() {
	base_vbox = memnew(VBoxContainer);
	base_vbox->set_theme_type_variation(SNAME("EditorInspectorContainer"));
	base_vbox->set_h_size_flags(SIZE_EXPAND_FILL);
	add_child(base_vbox);

	begin_vbox = memnew(VBoxContainer);
	begin_vbox->set_theme_type_variation(SNAME("EditorInspectorContainer"));
	base_vbox->add_child(begin_vbox);
	begin_vbox->hide();

	favorites_section = memnew(VBoxContainer);
	favorites_section->set_theme_type_variation(SNAME("EditorInspectorContainer"));
	base_vbox->add_child(favorites_section);
	favorites_section->hide();

	favorites_category = memnew(EditorInspectorCategory);
	favorites_category->set_as_favorite();
	favorites_category->connect("unfavorite_all", callable_mp(this, &EditorInspector::_clear_current_favorites));
	favorites_section->add_child(favorites_category);

	favorites_vbox = memnew(VBoxContainer);
	favorites_vbox->set_theme_type_variation(SNAME("EditorPropertyContainer"));
	favorites_section->add_child(favorites_vbox);
	favorites_vbox->hide();
	favorites_groups_vbox = memnew(VBoxContainer);
	favorites_groups_vbox->set_theme_type_variation(SNAME("EditorInspectorContainer"));
	favorites_section->add_child(favorites_groups_vbox);
	favorites_groups_vbox->hide();

	favorites_separator = memnew(HSeparator);
	favorites_section->add_child(favorites_separator);
	favorites_separator->hide();

	main_vbox = memnew(VBoxContainer);
	main_vbox->set_theme_type_variation(SNAME("EditorInspectorContainer"));
	base_vbox->add_child(main_vbox);

	set_horizontal_scroll_mode(SCROLL_MODE_DISABLED);
	set_follow_focus(true);

	changing = 0;
	search_box = nullptr;
	_prop_edited = "property_edited";
	set_process(false);
	set_focus_mode(FocusMode::FOCUS_ALL);
	property_focusable = -1;

	get_v_scroll_bar()->connect(SceneStringName(value_changed), callable_mp(this, &EditorInspector::_vscroll_changed));
	update_scroll_request = -1;
	if (EditorSettings::get_singleton()) {
		refresh_countdown = float(EDITOR_GET("docks/property_editor/auto_refresh_interval"));
	} else {
		//used when class is created by the docgen to dump default values of everything bindable, editorsettings may not be created
		refresh_countdown = 0.33;
	}

	ED_SHORTCUT("property_editor/copy_value", TTRC("Copy Value"), KeyModifierMask::CMD_OR_CTRL | Key::C);
	ED_SHORTCUT("property_editor/paste_value", TTRC("Paste Value"), KeyModifierMask::CMD_OR_CTRL | Key::V);
	ED_SHORTCUT("property_editor/copy_property_path", TTRC("Copy Property Path"), KeyModifierMask::CMD_OR_CTRL | KeyModifierMask::SHIFT | Key::C);

	// `use_settings_name_style` is true by default, set the name style accordingly.
	set_property_name_style(EditorPropertyNameProcessor::get_singleton()->get_settings_style());

	set_draw_focus_border(true);
	set_scroll_on_drag_hover(true);
	set_translation_domain(EditorStringName(godot_editor));
}
