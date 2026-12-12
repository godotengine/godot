/**************************************************************************/
/*  type_helpers.cpp                                                      */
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

#include "type_helpers.h"

#include "core/variant/container_type_validate.h"

#include "modules/modules_enabled.gen.h"
#ifdef MODULE_GDSCRIPT_ENABLED
#include "modules/gdscript/gdscript.h"
#endif

String VariantTypeHelpers::get_display_name(const Script &p_script) {
	const StringName &global_name = p_script.get_global_name();
	if (!global_name.is_empty()) {
		return global_name;
	}

	const String path = p_script.get_path();
	if (!path.is_empty()) {
		return path;
	}

	// HACK: Core has no way to get a readable name from inner classes. We use a GDS specific solution for now.
#ifdef MODULE_GDSCRIPT_ENABLED
	const GDScript *gds = Object::cast_to<GDScript>(&p_script);
	if (gds != nullptr) {
		return gds->get_fully_qualified_name();
	}
#endif

	return "<anonymous script>";
}

String VariantTypeHelpers::get_display_name(const ContainerType &p_type) {
	if (p_type.variant_type != Variant::OBJECT) {
		return Variant::get_type_name(p_type.variant_type);
	}
	if (p_type.script.is_valid()) {
		return get_display_name(**p_type.script);
	}
	return p_type.class_name;
}

String VariantTypeHelpers::get_type_display_name(const Variant &p_value) {
	if (p_value.get_type() == Variant::ARRAY) {
		const Array &arr = p_value.to<Array>();
		if (arr.is_typed()) {
			return vformat("Array[%s]", get_display_name(arr.get_element_type()));
		}
	}
	if (p_value.get_type() == Variant::DICTIONARY) {
		const Dictionary &dict = p_value.to<Dictionary>();
		if (dict.is_typed()) {
			return vformat("Dictionary[%s, %s]", get_display_name(dict.get_key_type()), get_display_name(dict.get_value_type()));
		}
	}
	if (p_value.get_type() != Variant::OBJECT) {
		return Variant::get_type_name(p_value.get_type());
	}

	bool was_freed = false;
	const Object *obj = p_value.get_validated_object_with_check(was_freed);
	if (was_freed) {
		return "<freed object>";
	} else if (obj == nullptr) {
		return Variant::get_type_name(Variant::NIL);
	}

#ifdef MODULE_GDSCRIPT_ENABLED
	if (obj->is_class_ptr(GDScriptNativeClass::get_class_ptr_static())) {
		return "GDScriptNativeClass<" + Object::cast_to<GDScriptNativeClass>(obj)->get_name() + ">";
	}
#endif

	const ScriptInstance *si = obj->get_script_instance();
	if (si != nullptr) {
		const Script *scr = si->get_script();
		if (scr != nullptr) {
			return get_display_name(*scr);
		}
	}
	return obj->get_class();
}
