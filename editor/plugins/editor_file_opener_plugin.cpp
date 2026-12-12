/**************************************************************************/
/*  editor_file_opener_plugin.cpp                                         */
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

#include "editor_file_opener_plugin.h"

#include "core/object/class_db.h" // IWYU pragma: keep. `GDVIRTUAL_BIND` macro.

void EditorFileOpenerPlugin::_bind_methods() {
	GDVIRTUAL_BIND(_handles, "path", "context");
	GDVIRTUAL_BIND(_open_file, "path", "line", "column", "context");

	BIND_ENUM_CONSTANT(OPEN_CONTEXT_FILESYSTEM);
	BIND_ENUM_CONSTANT(OPEN_CONTEXT_LOG);
}

bool EditorFileOpenerPlugin::handles(const String &p_path, OpenContext p_context) const {
	bool ret = false;
	GDVIRTUAL_CALL(_handles, p_path, p_context, ret);
	return ret;
}

bool EditorFileOpenerPlugin::open_file(const String &p_path, int p_line, int p_column, OpenContext p_context) {
	bool ret = false;
	GDVIRTUAL_CALL(_open_file, p_path, p_line, p_column, p_context, ret);
	return ret;
}
