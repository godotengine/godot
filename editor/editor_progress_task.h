/**************************************************************************/
/*  editor_progress_task.h                                                */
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

#include "core/object/ref_counted.h"
#include "core/object/worker_thread_pool.h"
#include "core/os/mutex.h"
#include "core/string/string_name.h"
#include "core/templates/bit_field.h"
#include "core/templates/hash_map.h"
#include "core/templates/safe_refcount.h"
#include "core/variant/callable.h"
#include "core/variant/variant.h"

class EditorProgressTask : public RefCounted {
	GDCLASS(EditorProgressTask, RefCounted);

	friend class EditorNode;

public:
	enum Flags {
		// Show a "Cancel" button in the progress dialog. You need to poll is_cancel_requested() to detect if it was pressed.
		FLAG_CANCELABLE = 1 << 0,
		// Run on a thread from WorkerThreadPool (rather than as part of `NOTIFICATION_PROCESS` on the main thread).
		FLAG_THREADED = 1 << 1,
		// No visible progress UI is shown. Useful when:
		//  - the task is a child of a parent task that does show progress UI,
		//  - the task is too small to be worth showing the UI, or
		//  - the task shows its own custom UI (ex `EditorNode::immediate_confirmation_dialog()`)
		FLAG_NO_UI = 1 << 2,
		// Any waiting via await_frames() is "idle" and doesn't need to disable low-processor mode. Useful when waiting for user input.
		FLAG_IDLE_WAIT = 1 << 3,
	};

private:
	String label;
	BitField<Flags> flags;
	Callable step_callback;
	Callable finished_callback;

	String task_id;
	void *handle = nullptr;
	HashMap<StringName, Variant> memory;

	mutable Mutex mutex;
	String status;
	Error error = OK;
	Variant result;

	SafeNumeric<int> current;
	SafeNumeric<int> max{ 1 };
	SafeFlag ui_dirty{ true };
	SafeFlag cancel_requested;
	SafeFlag finished;
	SafeFlag thread_done;

	WorkerThreadPool::TaskID thread_task = WorkerThreadPool::INVALID_TASK_ID;
	uint64_t resume_frame = 0;
	bool in_step = false;
	SafeFlag finalized;
	int printed_step = -1;
	String printed_status;

	bool _call_callback(const Callable &p_callable);
	bool _is_awaiting_frames() const;

	bool call_step_callback();
	bool call_finished_callback();

public:
	void set_memory(const StringName &p_key, const Variant &p_value);
	Variant get_memory(const StringName &p_key, const Variant &p_default = Variant());
	bool has_memory(const StringName &p_key);

	void set_handle(void *p_handle) { handle = p_handle; }

	template <typename T>
	T *get_handle() const { return static_cast<T *>(handle); }

	void set_max(int p_max);
	void set_progress(int p_current, const String &p_status = String());
	bool is_cancel_requested() const;

	void await_frames(int p_frames);

	void set_finished(Error p_error = OK, const Variant &p_result = Variant());
	bool is_finished() const;
	Error get_error() const;
	Variant get_result() const;

	EditorProgressTask(const String &p_label, const Callable &p_step_callback, const Callable &p_finished_callback = Callable(), BitField<Flags> p_flags = 0);
};
