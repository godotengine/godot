/**************************************************************************/
/*  container_editor_plugin.h                                             */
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

#include "editor/plugins/editor_plugin.h"

class Container;

class ContainerEditorPlugin : public EditorPlugin {
	GDCLASS(ContainerEditorPlugin, EditorPlugin);

	enum ContainerType {
		CONTAINER_TYPE_NONE,
		CONTAINER_TYPE_CONTENT_RECT,
		CONTAINER_TYPE_ASPECT_RATIO,
		CONTAINER_TYPE_GRID,
		CONTAINER_TYPE_CENTER,
		CONTAINER_TYPE_SPLIT,
		CONTAINER_TYPE_FLOW,
		CONTAINER_TYPE_BOX,
	};

	ContainerType type = CONTAINER_TYPE_NONE;
	Container *container = nullptr;

	static ContainerType _get_container_type(Object *p_object);
	static Rect2 _get_container_content_rect(Container *p_container);

public:
	void forward_canvas_draw_over_viewport(Control *p_viewport_control) override;

	virtual void edit(Object *p_object) override;
	virtual bool handles(Object *p_object) const override;
};
