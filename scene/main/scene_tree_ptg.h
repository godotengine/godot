/**************************************************************************/
/*  scene_tree_ptg.h                                                      */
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

#include "core/object/message_queue.h"
#include "core/templates/self_list.h"
#include "core/templates/vector.h"

class SceneTree;
class Node;

class SceneTreePTG {
	friend SceneTree;
#ifdef DEV_ENABLED
	const char *debugger_name = "VALID PTG";

	SceneTreePTG() {}
	SceneTreePTG(const char *p_debugger_name) { debugger_name = p_debugger_name; }
#endif
	Vector<Node *> nodes;
	Vector<Node *> physics_nodes;
	bool node_order_dirty = true;
	bool physics_node_order_dirty = true;
	bool removed = false;

	static SceneTreePTG *current_main_thread_ptg;

	static inline void set_current_main_thread_ptg(SceneTreePTG *p_group) {
		current_main_thread_ptg = p_group;
	}

public:
	CallQueue call_queue;
	bool threaded = false;
	int order = 0;
	Node *owner = nullptr;
	uint64_t last_pass = 0;
	mutable SelfList<Node>::List pg_xform_change_list;

	void is_group_processing() {
	}

	static inline bool in_list(SelfList<Node> &xform_change) {
		// Add checks here that it is this list
		return xform_change.in_list();
	}

	static inline SceneTreePTG *get_current_main_thread_ptg() {
		DEV_ASSERT(current_main_thread_ptg != &NULL_PTG);
		return current_main_thread_ptg;
	}

	static SceneTreePTG NULL_PTG;

	void add_to_list(SelfList<Node> &xform_change) {
		DEV_ASSERT(this != &NULL_PTG);
		pg_xform_change_list.add(&xform_change);
	}

	void remove_from_list(SelfList<Node> &xform_change) {
		// does this make an error if it is not in the list? Do we need to check? DEV_ASSERT()?
		DEV_ASSERT(this != &NULL_PTG);
		pg_xform_change_list.remove(&xform_change);
	}
};

#ifdef DEV_ENABLED
inline SceneTreePTG SceneTreePTG::NULL_PTG = SceneTreePTG("NULL_PTG");
#else
inline SceneTreePTG SceneTreePTG::NULL_PTG = {};
#endif

inline SceneTreePTG *SceneTreePTG::current_main_thread_ptg = &SceneTreePTG::NULL_PTG;
