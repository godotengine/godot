/**************************************************************************/
/*  editor_progress_state.cpp                                             */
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

#include "editor_progress_state.h"

#include "core/config/engine.h"

bool EditorProgressState::_call_callback(const Callable &p_callable) {
	const Variant arg = Ref<EditorProgressState>(this);
	const Variant *argptr = &arg;
	Variant ret;
	Callable::CallError ce;
	p_callable.callp(&argptr, 1, ret, ce);
	ERR_FAIL_COND_V_MSG(ce.error != Callable::CallError::CALL_OK, false, vformat("Error calling editor progress callback: %s", Variant::get_callable_error_text(p_callable, &argptr, 1, ce)));
	return true;
}

void EditorProgressState::set_max(int p_max) {
	max.set(MAX(1, p_max));
	ui_dirty.set();
}

void EditorProgressState::set_progress(int p_current, const String &p_status) {
	{
		MutexLock lock(mutex);
		status = p_status;
	}
	current.set(p_current);
	ui_dirty.set();
}

bool EditorProgressState::is_cancel_requested() const {
	return cancel_requested.is_set();
}

void EditorProgressState::await_frames(int p_frames) {
	ERR_FAIL_COND_MSG(flags.has_flag(FLAG_THREADED), "Threaded editor progress can't await frames.");
	resume_frame = MAX(resume_frame, Engine::get_singleton()->get_process_frames() + p_frames);
}

bool EditorProgressState::_is_awaiting_frames() const {
	return Engine::get_singleton()->get_process_frames() < resume_frame;
}

void EditorProgressState::set_finished(Error p_error, const Variant &p_result) {
	MutexLock lock(mutex);
	ERR_FAIL_COND_MSG(finished.is_set(), "Editor progress is already finished.");
	error = p_error;
	result = p_result;
	finished.set();
}

bool EditorProgressState::is_finished() const {
	return finished.is_set();
}

Error EditorProgressState::get_error() const {
	MutexLock lock(mutex);
	return error;
}

Variant EditorProgressState::get_result() const {
	MutexLock lock(mutex);
	return result;
}

bool EditorProgressState::call_step_callback() {
	return _call_callback(step_callback);
}

bool EditorProgressState::call_finished_callback() {
	if (!finished_callback.is_valid()) {
		return false;
	}
	return _call_callback(finished_callback);
}
