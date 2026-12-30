/**************************************************************************/
/*  object_gdtype.h                                                       */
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

#include "core/object/gdtype.h"

class ObjectGDType : public GDType {
protected:
#ifdef TOOLS_ENABLED
	AHashMap<StringName, LocalVector<StringName>> self_linked_properties;
#endif

#ifdef DEBUG_ENABLED
	HashMap<StringName, MethodInfo> virtual_methods_map;
	HashMap<StringName, MethodInfo> self_virtual_methods_map;
	HashMap<StringName, Vector<Error>> method_error_values;
#endif // DEBUG_ENABLED
public:
	ObjectGDType(const GDType *p_super_type, StringName p_name) : GDType(p_super_type, p_name) {}

	void initialize() override;

#ifdef TOOLS_ENABLED
	void link_properties(const StringName &p_property, const StringName &p_linked_property);
	const AHashMap<StringName, LocalVector<StringName>> &get_self_linked_properties() const { return self_linked_properties; }
#endif

#ifdef DEBUG_ENABLED
	void add_virtual_method(const MethodInfo &p_method, bool p_virtual = true, const Vector<String> &p_arg_names = Vector<String>(), bool p_object_core = false);
	const HashMap<StringName, MethodInfo> &get_virtual_methods_map(bool p_no_inheritance = false) const { return p_no_inheritance ? self_virtual_methods_map : virtual_methods_map; }
	void set_method_error_return_values(const StringName &p_method, const Vector<Error> &p_values);
	const HashMap<StringName, Vector<Error>> &get_method_error_return_values() const { return method_error_values; }
#endif // DEBUG_ENABLED
};
