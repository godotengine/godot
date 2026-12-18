/**************************************************************************/
/*  physics_server_3d_wrap_mt.cpp                                         */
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

#include "physics_server_3d_wrap_mt.h"

#include "core/object/script_language.h"

/* SERVER THREAD FUNCTIONS */

void PhysicsServer3DWrapMT::_thread_exit() {
	DEV_ASSERT(Thread::get_caller_id() == server_thread);
	exit = true;
}

void PhysicsServer3DWrapMT::_thread_loop() {
	Thread::set_name("Physics Thread 3D");
	server_thread = Thread::get_caller_id();

	while (!exit) {
		command_queue.wait_for_commands();
		ScriptServer::thread_enter();
		command_queue.flush_all();

		if (request_server_thread_pause) {
			request_server_thread_pause = false;
			server_thread_paused.post();
			server_thread_resume.wait();
		}
	}
}

void PhysicsServer3DWrapMT::_thread_loop(void *p_user) {
	((PhysicsServer3DWrapMT *)p_user)->_thread_loop();
}

void PhysicsServer3DWrapMT::_thread_sync() {
	DEV_ASSERT(Thread::get_caller_id() == server_thread);
	request_server_thread_pause = true;
}

void PhysicsServer3DWrapMT::_thread_step(real_t p_step) {
	DEV_ASSERT(Thread::get_caller_id() == server_thread);
	physics_server_3d->step(p_step);
	in_step_period.store(false, std::memory_order_relaxed);
}

/* MAIN THREAD FUNCTIONS */

void PhysicsServer3DWrapMT::_set_flush_on_main_thread(bool p_enable) {
	DEV_ASSERT(Thread::is_main_thread());
	if (!create_thread || flush_on_main_thread == p_enable) {
		return;
	}

	if (p_enable) {
		command_queue.push(this, &PhysicsServer3DWrapMT::_thread_sync);
		server_thread_paused.wait();
		flush_on_main_thread = true;
	} else {
		flush_on_main_thread = false;
		server_thread_resume.post();
	}
}

void PhysicsServer3DWrapMT::step(real_t p_step) {
	DEV_ASSERT(Thread::is_main_thread());
	DEV_ASSERT(!in_sync_period && (!create_thread || !flush_on_main_thread));

	// This atomic is just for DEBUG_ENABLED thread safety checks.
	in_step_period.store(true, std::memory_order_relaxed);
	if (create_thread) {
		command_queue.push(this, &PhysicsServer3DWrapMT::_thread_step, p_step);
		// `_thread_step()` will clear `in_step_period`.
	} else {
		physics_server_3d->step(p_step);
		in_step_period.store(false, std::memory_order_relaxed);
	}
}

// Outside of the sync period, the physics engine may be busy with its `step` and commands will queue or stall.
// Inside the sync period the engine will switch to flushing on the main thread (generally). This enables flush_queries() to
// operate without the wrapper among other things. However, the engine can temporarily be switched back to
// flushing on its `server_thread` in response to `prepare_for_sub_thread_group_processing()`, so don't assume too much.
// Don't confuse `in_sync_period` for `flush_on_main_thread`. They are not synonymous.
void PhysicsServer3DWrapMT::sync() {
	DEV_ASSERT(Thread::is_main_thread());
	DEV_ASSERT(!in_sync_period && (!create_thread || !flush_on_main_thread));

	_set_flush_on_main_thread(true);
	if (!create_thread) {
		command_queue.flush_all(); // Flush all pending from other threads.
	}
	physics_server_3d->sync();
	in_sync_period = true;
}

void PhysicsServer3DWrapMT::flush_queries() {
	DEV_ASSERT(Thread::is_main_thread());
	DEV_ASSERT(in_sync_period && flush_on_main_thread);
	physics_server_3d->flush_queries();
}

void PhysicsServer3DWrapMT::end_sync() {
	DEV_ASSERT(Thread::is_main_thread());
	DEV_ASSERT(in_sync_period && flush_on_main_thread);
	physics_server_3d->end_sync();

	_set_flush_on_main_thread(false);
	in_sync_period = false;
}

void PhysicsServer3DWrapMT::init() {
	DEV_ASSERT(Thread::is_main_thread());
	if (create_thread) {
		print_verbose("PhysicsServer3DWrapMT: Starting 3D physics thread");
		command_queue.enable_waiting_for_commands();
		physics_thread.start(_thread_loop, this);
		command_queue.push_and_sync(physics_server_3d, &PhysicsServer3D::init);
		flush_on_main_thread = false;
	} else {
		server_thread = Thread::MAIN_ID;
		physics_server_3d->init();
	}
}

void PhysicsServer3DWrapMT::finish() {
	DEV_ASSERT(Thread::is_main_thread());
	DEV_ASSERT(!in_sync_period);
	if (create_thread) {
		_set_flush_on_main_thread(false);
		command_queue.push(physics_server_3d, &PhysicsServer3D::finish);
		command_queue.push(this, &PhysicsServer3DWrapMT::_thread_exit);
		physics_thread.wait_to_finish();
		server_thread = Thread::MAIN_ID;
	} else {
		physics_server_3d->finish();
	}
}

void PhysicsServer3DWrapMT::prepare_for_main_thread_group_processing() {
	DEV_ASSERT(Thread::is_main_thread());
	_set_flush_on_main_thread(in_sync_period);
}

void PhysicsServer3DWrapMT::prepare_for_sub_thread_group_processing() {
	DEV_ASSERT(Thread::is_main_thread());
	ERR_FAIL_COND_MSG(!create_thread, "Using Process Thread Groups with Sub Thread requires `Run On Separate Thread` enabled for 3D Physics.");
	_set_flush_on_main_thread(false);
}

void PhysicsServer3DWrapMT::end_thread_group_processing() {
	DEV_ASSERT(Thread::is_main_thread());
	_set_flush_on_main_thread(in_sync_period);
}

PhysicsServer3DWrapMT::PhysicsServer3DWrapMT(PhysicsServer3D *p_contained, bool p_create_thread) :
		physics_server_3d(p_contained), create_thread(p_create_thread), engine_blocks_on_workers_during_step(p_contained->is_class("GodotPhysicsServer3D")) {}

PhysicsServer3DWrapMT::~PhysicsServer3DWrapMT() {
	memdelete(physics_server_3d);
}
