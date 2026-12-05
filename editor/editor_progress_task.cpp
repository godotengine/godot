/**************************************************************************/
/*  editor_progress_task.cpp                                              */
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

#include "editor_progress_task.h"

#include "core/config/engine.h"

bool EditorProgressTask::_call_callback(const Callable &p_callable) {
	const Variant arg = Ref<EditorProgressTask>(this);
	const Variant *argptr = &arg;
	Variant ret;
	Callable::CallError ce;
	p_callable.callp(&argptr, 1, ret, ce);
	ERR_FAIL_COND_V_MSG(ce.error != Callable::CallError::CALL_OK, false, vformat("Error calling editor progress callback: %s", Variant::get_callable_error_text(p_callable, &argptr, 1, ce)));
	return true;
}

bool EditorProgressTask::call_step_callback() {
	return _call_callback(step_callback);
}

bool EditorProgressTask::call_finished_callback() {
	if (!finished_callback.is_valid()) {
		return false;
	}
	return _call_callback(finished_callback);
}

void EditorProgressTask::set_memory(const StringName &p_key, const Variant &p_value) {
	memory[p_key] = p_value;
}

Variant EditorProgressTask::get_memory(const StringName &p_key, const Variant &p_default) {
	Variant *value = memory.getptr(p_key);
	if (value) {
		return *value;
	}
	return p_default;
}

bool EditorProgressTask::has_memory(const StringName &p_key) {
	return memory.has(p_key);
}

void EditorProgressTask::set_max(int p_max) {
	max.set(MAX(1, p_max));
	ui_dirty.set();
}

void EditorProgressTask::set_progress(int p_current, const String &p_status) {
	{
		MutexLock lock(mutex);
		status = p_status;
	}
	current.set(p_current);
	ui_dirty.set();
}

bool EditorProgressTask::is_cancel_requested() const {
	return cancel_requested.is_set();
}

void EditorProgressTask::await_frames(int p_frames) {
	ERR_FAIL_COND_MSG(flags.has_flag(FLAG_THREADED), "Threaded editor progress can't await frames.");
	resume_frame = MAX(resume_frame, Engine::get_singleton()->get_process_frames() + p_frames);
}

bool EditorProgressTask::_is_awaiting_frames() const {
	return Engine::get_singleton()->get_process_frames() < resume_frame;
}

void EditorProgressTask::set_finished(Error p_error, const Variant &p_result) {
	MutexLock lock(mutex);
	ERR_FAIL_COND_MSG(finished.is_set(), "Editor progress is already finished.");
	error = p_error;
	result = p_result;
	finished.set();
}

bool EditorProgressTask::is_finished() const {
	return finished.is_set();
}

Error EditorProgressTask::get_error() const {
	MutexLock lock(mutex);
	return error;
}

Variant EditorProgressTask::get_result() const {
	MutexLock lock(mutex);
	return result;
}

EditorProgressTask::EditorProgressTask(const String &p_label, const Callable &p_step_callback, const Callable &p_finished_callback, BitField<Flags> p_flags) {
	label = p_label;
	step_callback = p_step_callback;
	finished_callback = p_finished_callback;
	flags = p_flags;
}
