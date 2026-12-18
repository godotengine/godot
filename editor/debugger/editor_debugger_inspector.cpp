/**************************************************************************/
/*  editor_debugger_inspector.cpp                                         */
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

#include "editor_debugger_inspector.h"

#include "core/debugger/debugger_marshalls.h"
#include "core/io/marshalls.h"
#include "core/io/resource_loader.h"
#include "core/object/callable_mp.h"
#include "core/object/class_db.h"
#include "core/variant/typed_dictionary.h"
#include "editor/docks/inspector_dock.h"
#include "editor/editor_node.h"
#include "editor/editor_undo_redo_manager.h"
#include "scene/debugger/scene_debugger_object.h"

bool EditorDebuggerRemoteObjects::_set(const StringName &p_name, const Variant &p_value) {
	return _set_impl(p_name, p_value, "");
}

bool EditorDebuggerRemoteObjects::_set_impl(const StringName &p_name, const Variant &p_value, const String &p_field) {
	String name = p_name;
	if (!prop_values.has(name) || String(name).begins_with("Constants/")) {
		return false;
	}

	// Change it back to the real name when sending it.
	if (name == "Script") {
		name = "script";
	} else if (name.begins_with("Metadata/")) {
		name = name.replace_first("Metadata/", "metadata/");
	}

	Dictionary &values = prop_values[p_name];
	Dictionary old_values = values.duplicate();
	for (const uint64_t key : values.keys()) {
		values.set(key, p_value);
	}

	EditorUndoRedoManager *ur = EditorUndoRedoManager::get_singleton();
	const int size = remote_object_ids.size();
	ur->create_action(size == 1 ? vformat(TTR("Set %s"), name) : vformat(TTR("Set %s on %d objects"), name, size), UndoRedo::MERGE_ENDS);

	ur->add_do_method(this, SNAME("emit_signal"), SNAME("values_edited"), name, values, p_field);
	ur->add_undo_method(this, SNAME("emit_signal"), SNAME("values_edited"), name, old_values, p_field);
	ur->commit_action();

	return true;
}

bool EditorDebuggerRemoteObjects::_get(const StringName &p_name, Variant &r_ret) const {
	if (!prop_values.has(p_name)) {
		return false;
	}

	r_ret = prop_values[p_name][remote_object_ids[0]];
	return true;
}

void EditorDebuggerRemoteObjects::_get_property_list(List<PropertyInfo> *p_list) const {
	p_list->clear(); // Sorry, don't want any categories.
	for (const PropertyInfo &prop : prop_list) {
		p_list->push_back(prop);
	}
}

void EditorDebuggerRemoteObjects::set_property_field(const StringName &p_property, const Variant &p_value, const String &p_field) {
	_set_impl(p_property, p_value, p_field);
}

String EditorDebuggerRemoteObjects::get_title() {
	if (!remote_object_ids.is_empty() && ObjectID(remote_object_ids[0].operator uint64_t()).is_valid()) {
		const int size = remote_object_ids.size();
		if (size == 1) {
			if (node_name.is_empty() || node_name == type_name) {
				return vformat(TTR("Remote %s: %d"), type_name, remote_object_ids[0]);
			}
			return vformat(TTR("Remote %s (%s): %d"), type_name, node_name, remote_object_ids[0]);
		}
		return vformat(TTR("Remote %s (%d Selected)"), type_name, size);
	}

	return "<null>";
}

Variant EditorDebuggerRemoteObjects::get_variant(const StringName &p_name) {
	Variant var;
	_get(p_name, var);
	return var;
}

void EditorDebuggerRemoteObjects::clear() {
	prop_list.clear();
	prop_values.clear();
}

void EditorDebuggerRemoteObjects::_bind_methods() {
	ClassDB::bind_method(D_METHOD("get_title"), &EditorDebuggerRemoteObjects::get_title);
	ClassDB::bind_method("_hide_script_from_inspector", &EditorDebuggerRemoteObjects::_hide_script_from_inspector);
	ClassDB::bind_method("_hide_metadata_from_inspector", &EditorDebuggerRemoteObjects::_hide_metadata_from_inspector);

	ADD_SIGNAL(MethodInfo("values_edited", PropertyInfo(Variant::STRING, "property"), PropertyInfo(Variant::DICTIONARY, "values", PROPERTY_HINT_DICTIONARY_TYPE, "uint64_t;Variant"), PropertyInfo(Variant::STRING, "field")));
}

/// EditorDebuggerInspector

EditorDebuggerInspector::EditorDebuggerInspector() {
	variables = memnew(EditorDebuggerRemoteObjects);
}

EditorDebuggerInspector::~EditorDebuggerInspector() {
	clear_cache();
	memdelete(variables);
}

void EditorDebuggerInspector::_bind_methods() {
	ADD_SIGNAL(MethodInfo("object_selected", PropertyInfo(Variant::INT, "id")));
	ADD_SIGNAL(MethodInfo("objects_edited", PropertyInfo(Variant::STRING, "property"), PropertyInfo(Variant::DICTIONARY, "values", PROPERTY_HINT_DICTIONARY_TYPE, "int;Variant"), PropertyInfo(Variant::STRING, "field")));
	ADD_SIGNAL(MethodInfo("object_property_updated", PropertyInfo(Variant::INT, "id"), PropertyInfo(Variant::STRING, "property")));
	ADD_SIGNAL(MethodInfo("canvas_item_objects_changed", PropertyInfo(Variant::DICTIONARY, "states")));
	ADD_SIGNAL(MethodInfo("evaluation_deleted", PropertyInfo(Variant::STRING, "expression")));
	ADD_SIGNAL(MethodInfo("evaluation_edited", PropertyInfo(Variant::STRING, "old_expression"), PropertyInfo(Variant::STRING, "new_expression")));
}

void EditorDebuggerInspector::_notification(int p_what) {
	switch (p_what) {
		case NOTIFICATION_POSTINITIALIZE: {
			connect("object_id_selected", callable_mp(this, &EditorDebuggerInspector::_object_selected));
		} break;

		case NOTIFICATION_ENTER_TREE: {
			variables->remote_object_ids.append(0);
			edit(variables);
		} break;
	}
}

void EditorDebuggerInspector::_objects_edited(const String &p_prop, const TypedDictionary<uint64_t, Variant> &p_values, const String &p_field) {
	emit_signal(SNAME("objects_edited"), p_prop, p_values, p_field);
}

void EditorDebuggerInspector::_object_selected(ObjectID p_object) {
	emit_signal(SNAME("object_selected"), p_object);
}

void EditorDebuggerInspector::_property_activated(EditorProperty *p_editor) {
	EditorInspector::_property_activated(p_editor);

	String prop_name = p_editor->get_edited_property();
	if (!prop_name.begins_with("Evaluated/")) {
		return;
	}
	prop_name = prop_name.substr(10);
	prop_name = prop_name.replace("%2E", ".").uri_decode();
	edited_expression = prop_name;

	if (edit_expression == nullptr) {
		edit_expression = memnew(LineEdit);
		edit_expression->connect(SceneStringName(text_submitted), callable_mp(this, &EditorDebuggerInspector::_edit_expression_submitted).unbind(1));
		edit_expression->connect(SceneStringName(focus_exited), callable_mp(this, &EditorDebuggerInspector::_edit_expression_submitted));
		Control *pivot = memnew(Control); // Used to break container relationship with (this) ScrollContainer
		pivot->set_mouse_filter(Control::MOUSE_FILTER_IGNORE);
		pivot->add_child(edit_expression);
		add_child(pivot);
	}
	Rect2 edit_rect = p_editor->get_label_rect();

	Control *p = Object::cast_to<Control>(p_editor);
	while (p != nullptr && p != this) {
		edit_rect.position += p->get_rect().position;
		p = Object::cast_to<Control>(p->get_parent());
	}

	edit_rect.position.y += get_v_scroll();
	float size_delta = edit_expression->get_combined_minimum_size().height - edit_rect.size.height;
	edit_rect.grow_by(size_delta / 2.0);

	edit_expression->set_text(prop_name);
	edit_expression->set_position(edit_rect.position);
	edit_expression->set_size(edit_rect.size);
	edit_expression->show();
	callable_mp(static_cast<Control *>(edit_expression), &Control::grab_focus).call_deferred(false);
	callable_mp(edit_expression, &LineEdit::select_all).call_deferred();
}

void EditorDebuggerInspector::_edit_expression_submitted() {
	edit_expression->hide();
	if (edit_expression->get_text() == edited_expression) {
		edited_expression = "";
		return;
	}

	if (edit_expression->get_text().is_empty()) {
		edited_expression = "";
		emit_signal("evaluation_deleted", edited_expression, edit_expression->get_text());
	}

	emit_signal("evaluation_edited", edited_expression, edit_expression->get_text());
	edited_expression = "";
}

EditorDebuggerRemoteObjects *EditorDebuggerInspector::set_objects(const Array &p_array, int p_debugger_id) {
	ERR_FAIL_COND_V(p_array.is_empty(), nullptr);

	TypedArray<uint64_t> ids;
	LocalVector<SceneDebuggerObject> objects;
	for (const Array arr : p_array) {
		SceneDebuggerObject obj;
		obj.deserialize(arr);
		if (obj.id.is_valid()) {
			ids.push_back((uint64_t)obj.id);
			objects.push_back(obj);
		}
	}
	ERR_FAIL_COND_V(ids.is_empty(), nullptr);

	// Sorting is necessary, as selected nodes in the remote tree are ordered by index.
	ids.sort();

	bool pre_existing = false;

	EditorDebuggerRemoteObjects *remote_objects = nullptr;
	for (EditorDebuggerRemoteObjects *robjs : remote_objects_list) {
		if (robjs->remote_object_ids == ids) {
			remote_objects = robjs;
			pre_existing = true;
			break;
		}
	}

	if (!remote_objects) {
		remote_objects = memnew(EditorDebuggerRemoteObjects);
		remote_objects->remote_object_ids = ids;
		remote_objects->remote_object_ids.make_read_only();
		remote_objects->debugger_id = p_debugger_id;
		remote_objects->connect("values_edited", callable_mp(this, &EditorDebuggerInspector::_objects_edited));
		remote_objects_list.push_back(remote_objects);
	}

	// Search for properties that are present in all selected objects.
	struct UsageData {
		int qty = 0;
		SceneDebuggerObject::SceneDebuggerProperty prop;
		TypedDictionary<uint64_t, Variant> values;
	};
	HashMap<String, UsageData> usage;
	int nc = 0;
	for (const SceneDebuggerObject &obj : objects) {
		for (const SceneDebuggerObject::SceneDebuggerProperty &prop : obj.properties) {
			PropertyInfo pinfo = prop.first;
			// Rename those variables, so they don't conflict with the ones from the resource itself.
			if (pinfo.name == "script") {
				pinfo.name = "Script";
			} else if (pinfo.name.begins_with("metadata/")) {
				pinfo.name = pinfo.name.replace_first("metadata/", "Metadata/");
			}

			if (!usage.has(pinfo.name)) {
				UsageData usage_dt;
				usage_dt.prop = prop;
				usage_dt.prop.first.name = pinfo.name;
				usage_dt.values[obj.id] = prop.second;
				usage[pinfo.name] = usage_dt;
			}

			// Make sure only properties with matching PropertyInfo data will appear.
			if (usage[pinfo.name].prop.first.name == pinfo.name &&
					usage[pinfo.name].prop.first.type == pinfo.type &&
					usage[pinfo.name].prop.first.class_name == pinfo.class_name &&
					usage[pinfo.name].prop.first.hint == pinfo.hint &&
					usage[pinfo.name].prop.first.hint_string == pinfo.hint_string) {
				if (usage[pinfo.name].prop.first.usage != pinfo.usage) {
					// Checkable properties (mostly theme items) need special treatment.
					if (usage[pinfo.name].prop.first.usage & PROPERTY_USAGE_CHECKABLE && pinfo.usage & PROPERTY_USAGE_CHECKABLE) {
						if (usage[pinfo.name].prop.first.usage & PROPERTY_USAGE_CHECKED) {
							pinfo.usage |= PROPERTY_USAGE_STORAGE | PROPERTY_USAGE_CHECKED;
						} else {
							pinfo.usage &= ~(PROPERTY_USAGE_STORAGE | PROPERTY_USAGE_CHECKED);
						}

						if (usage[pinfo.name].prop.first.usage != pinfo.usage) {
							continue;
						}
					}
				}

				usage[pinfo.name].qty++;
				usage[pinfo.name].values[obj.id] = prop.second;
			}
		}

		if (!pre_existing && ClassDB::is_parent_class(obj.class_name, CanvasItem::get_class_static())) {
			remote_objects->has_canvas_items = true;
		}

		nc++;
	}

	for (HashMap<String, UsageData>::Iterator E = usage.begin(); E;) {
		HashMap<String, UsageData>::Iterator next = E;
		++next;

		UsageData usage_dt = E->value;
		if (nc != usage_dt.qty) {
			// Doesn't appear on all of them, remove it.
			usage.erase(E->key);
		}

		E = next;
	}

	int old_prop_size = remote_objects->prop_list.size();

	remote_objects->prop_list.clear();
	int new_props_added = 0;
	HashSet<String> changed;
	for (KeyValue<String, UsageData> &KV : usage) {
		const PropertyInfo &pinfo = KV.value.prop.first;
		Variant var = KV.value.values[remote_objects->remote_object_ids[0]];

		if (pinfo.type == Variant::OBJECT && var.is_string()) {
			String path = var;

			if (path.contains("::")) {
				// Built-in resource.
				String base_path = path.get_slice("::", 0);
				Ref<Resource> dependency = ResourceLoader::load(base_path);
				if (dependency.is_valid()) {
					remote_dependencies.insert(dependency);
				}
			}

			if (ResourceLoader::exists(path)) {
				KV.value.values[remote_objects->remote_object_ids[0]] = ResourceLoader::load(path);
			}
		}

		// Always add the property, since props may have been added or removed.
		remote_objects->prop_list.push_back(pinfo);

		if (!remote_objects->prop_values.has(pinfo.name)) {
			new_props_added++;
		} else if (bool(Variant::evaluate(Variant::OP_NOT_EQUAL, remote_objects->prop_values[pinfo.name], var))) {
			changed.insert(pinfo.name);
		}

		remote_objects->prop_values[pinfo.name] = KV.value.values;
	}

	StringName class_name = objects[0].class_name;
	bool has_custom_class = true;

	if (usage.has("Script")) {
		// Check if all objects have the same script.
		Ref<Script> common_scr;
		LocalVector<Variant> keys = usage["Script"].values.get_key_list();
		for (const Variant &key : keys) {
			Ref<Script> scr = usage["Script"].values[key];
			if (scr.is_null()) {
				has_custom_class = false;
				break;
			}

			if (common_scr.is_null()) {
				common_scr = scr;
			} else if (scr != common_scr) {
				has_custom_class = false;
				break;
			}
		}

		if (has_custom_class) {
			// Now check if the script has a custom class.
			if (common_scr.is_null()) {
				has_custom_class = false;
			} else {
				const StringName scr_class = common_scr->get_global_name();
				if (scr_class.is_empty()) {
					has_custom_class = false;
				} else {
					class_name = scr_class;
				}
			}
		}
	} else {
		has_custom_class = false;
	}

	if (!has_custom_class && class_name != SNAME("Object")) {
		// Search for the common class between all selected objects.
		bool check_type_again = true;
		while (check_type_again) {
			check_type_again = false;

			if (class_name.is_empty() || class_name == SNAME("Object")) {
				// All objects inherit from Object, so no need to continue checking.
				class_name = SNAME("Object");
				break;
			}

			// Check that all objects inherit from type_name.
			for (const SceneDebuggerObject &obj : objects) {
				if (obj.class_name == class_name || ClassDB::is_parent_class(obj.class_name, class_name)) {
					continue; // class_name is the same or a parent of the object's class.
				}

				// class_name is not a parent of the node's class, so check again with the parent class.
				class_name = ClassDB::get_parent_class(class_name);
				check_type_again = true;
				break;
			}
		}
	}
	remote_objects->type_name = class_name;
	remote_objects->node_name = "";
	if (objects.size() == 1) {
		for (const SceneDebuggerObject::SceneDebuggerProperty &prop : objects[0].properties) {
			if (prop.first.name == "name") {
				remote_objects->node_name = prop.second;
				break;
			}
		}
	}

	if (old_prop_size == remote_objects->prop_list.size() && new_props_added == 0) {
		// Only some may have changed, if so, then update those, if they exist.
		for (const String &E : changed) {
			emit_signal(SNAME("object_property_updated"), remote_objects->get_instance_id(), E);
		}
	} else {
		// Full update, because props were added or removed.
		remote_objects->update();
	}

	return remote_objects;
}

void EditorDebuggerInspector::add_undo_redo_action(const Array &p_array) {
	Dictionary states = p_array[1];
	ERR_FAIL_COND(states.is_empty());

	Object *obj = InspectorDock::get_inspector_singleton()->get_edited_object();
	EditorDebuggerRemoteObjects *remote_objects = Object::cast_to<EditorDebuggerRemoteObjects>(obj);
	if (!remote_objects) {
		return;
	}

	for (const Variant &var : states.get_key_list()) {
		if (!remote_objects->remote_object_ids.has(var)) {
			return;
		}
	}

	Dictionary undo_state;
	for (const KeyValue<Variant, Variant> &kv : states) {
		undo_state[kv.key] = Dictionary(kv.value)["undo"];
	}
	Dictionary redo_state;
	for (const KeyValue<Variant, Variant> &kv : states) {
		redo_state[kv.key] = Dictionary(kv.value)["redo"];
	}

	EditorUndoRedoManager *ur = EditorUndoRedoManager::get_singleton();
	ur->create_action(p_array[0], UndoRedo::MERGE_DISABLE, remote_objects);
	ur->add_do_method(this, SNAME("emit_signal"), SNAME("canvas_item_objects_changed"), redo_state);
	ur->add_undo_method(this, SNAME("emit_signal"), SNAME("canvas_item_objects_changed"), undo_state);
	ur->commit_action(false);
}

void EditorDebuggerInspector::clear_remote_inspector() {
	if (remote_objects_list.is_empty()) {
		return;
	}

	InspectorDock *inspector_dock = InspectorDock::get_singleton();
	if (!inspector_dock) {
		return; // Can already be freed if exiting with an active debug session.
	}

	const Object *obj = inspector_dock->get_inspector()->get_edited_object();
	// Check if the inspector holds remote items, and take it out if so.
	if (Object::cast_to<EditorDebuggerRemoteObjects>(obj)) {
		EditorNode::get_singleton()->push_item(nullptr);
	}
}

void EditorDebuggerInspector::clear_cache() {
	clear_remote_inspector();

	for (EditorDebuggerRemoteObjects *robjs : remote_objects_list) {
		memdelete(robjs);
	}
	remote_objects_list.clear();

	remote_dependencies.clear();
}

void EditorDebuggerInspector::invalidate_selection_from_cache(const TypedArray<uint64_t> &p_ids) {
	for (EditorDebuggerRemoteObjects *robjs : remote_objects_list) {
		if (robjs->remote_object_ids == p_ids) {
			const Object *obj = InspectorDock::get_inspector_singleton()->get_edited_object();
			if (obj == robjs) {
				EditorNode::get_singleton()->push_item(nullptr);
			}

			remote_objects_list.erase(robjs);
			memdelete(robjs);
			break;
		}
	}
}

PackedStringArray EditorDebuggerInspector::get_evaluated_expressions() const {
	PackedStringArray vars;
	for (const KeyValue<StringName, TypedDictionary<uint64_t, Variant>> &pair : variables->prop_values) {
		String prop_name = String(pair.key);
		if (prop_name.begins_with("Evaluated/")) {
			prop_name = prop_name.substr(10);
			prop_name = prop_name.replace("%2E", ".").uri_decode();
			vars.append(prop_name);
		}
	}
	return vars;
}

void EditorDebuggerInspector::add_stack_variable(const Array &p_array, int p_offset) {
	DebuggerMarshalls::ScriptStackVariable var;
	var.deserialize(p_array);
	String n = var.name;
	Variant v = var.value;

	PropertyHint h = PROPERTY_HINT_NONE;
	String hs;

	if (var.var_type == Variant::OBJECT && v) {
		v = Object::cast_to<EncodedObjectAsID>(v)->get_object_id();
		h = PROPERTY_HINT_OBJECT_ID;
		hs = var.type_hint;

		// Makes the call stack select the node in the remote tree.
		// FIXME: Disabled until the feedback loop with breakpoints inside getters is fixed. See GH-122339.
		//if (n == "self") {
		//	_object_selected(v);
		//}
	}

	String type;
	switch (var.type) {
		case 0:
			type = "Locals/";
			break;
		case 1:
			if (n.begins_with("@")) {
				return; // Skip groups.
			}

			type = "Members/";
			break;
		case 2:
			type = "Globals/";
			break;
		case 3:
			type = "Evaluated/";
			break;
		default:
			type = "Unknown/";
	}

	PropertyInfo pinfo;
	// Encode special characters to avoid issues with expressions in Evaluator.
	// Dots are skipped by uri_encode(), but uri_decode() process them correctly when replaced with "%2E".
	pinfo.name = type + n.uri_encode().replace(".", "%2E");
	pinfo.type = v.get_type();
	pinfo.hint = h;
	pinfo.hint_string = hs;

	if ((p_offset == -1) || variables->prop_list.is_empty()) {
		variables->prop_list.push_back(pinfo);
	} else {
		List<PropertyInfo>::Element *current = variables->prop_list.front();
		for (int i = 0; i < p_offset; i++) {
			current = current->next();
		}
		variables->prop_list.insert_before(current, pinfo);
	}
	variables->prop_values[pinfo.name][0] = v;
	variables->update();
	edit(variables);
}

void EditorDebuggerInspector::clear_stack_variables() {
	variables->clear();
	variables->update();
}

String EditorDebuggerInspector::get_stack_variable(const String &p_var) {
	for (KeyValue<StringName, TypedDictionary<uint64_t, Variant>> &E : variables->prop_values) {
		String v = E.key.string();
		if (v.get_slicec('/', 1) == p_var) {
			return variables->get_variant(v);
		}
	}
	return String();
}
