/**************************************************************************/
/*  physics_server_2d_wrap_mt.cpp                                         */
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

#include "physics_server_2d_wrap_mt.h"

void PhysicsServer2DWrapMT::_thread_exit() {
	exit = true;
}

void PhysicsServer2DWrapMT::_thread_loop() {
	Thread::set_name("Physics Thread 2D");
	server_thread = Thread::get_caller_id();

	while (!exit) {
		command_queue.wait_for_commands_and_predicate([this]() { return this->doing_sync.is_set(); });
		command_queue.flush_all();
		if (sync_after_next_flush) {
			sync_after_next_flush = false;
			doing_sync.set();
			sync_ready.post();
		}
	}
}

void PhysicsServer2DWrapMT::_thread_loop(void *p_user) {
	((PhysicsServer2DWrapMT *)p_user)->_thread_loop();
}

void PhysicsServer2DWrapMT::_thread_sync() {
	// This function is not necessary the last one in the queue.
	sync_after_next_flush = true;
}

/* EVENT QUEUING */

void PhysicsServer2DWrapMT::step(real_t p_step) {
	if (create_thread) {
		command_queue.push(physics_server_2d, &PhysicsServer2D::step, p_step);
	} else {
		physics_server_2d->step(p_step);
	}
}

void PhysicsServer2DWrapMT::sync() {
	if (create_thread) {
		command_queue.push_and_sync(this, &PhysicsServer2DWrapMT::_thread_sync);
		sync_ready.wait(); // Wait for command queue flush
	} else {
		command_queue.flush_all(); // Flush all pending from other threads.
	}
	physics_server_2d->sync();
}

void PhysicsServer2DWrapMT::flush_queries() {
	physics_server_2d->flush_queries();
}

void PhysicsServer2DWrapMT::end_sync() {
	physics_server_2d->end_sync();

	if (create_thread) {
		doing_sync.clear();
		command_queue.wake_wait_for_commands_and_predicate();
	}
}

void PhysicsServer2DWrapMT::init() {
	if (create_thread) {
		command_queue.enable_waiting_for_commands();
		physics_thread.start(_thread_loop, this);
		command_queue.push_and_sync(physics_server_2d, &PhysicsServer2D::init);
	} else {
		server_thread = Thread::MAIN_ID;
		physics_server_2d->init();
	}
}

void PhysicsServer2DWrapMT::finish() {
	if (create_thread) {
		command_queue.push(physics_server_2d, &PhysicsServer2D::finish);
		command_queue.push(this, &PhysicsServer2DWrapMT::_thread_exit);
		physics_thread.wait_to_finish();
		server_thread = Thread::MAIN_ID;
	} else {
		physics_server_2d->finish();
	}
}

PhysicsServer2DWrapMT::PhysicsServer2DWrapMT(PhysicsServer2D *p_contained, bool p_create_thread) {
	physics_server_2d = p_contained;
	create_thread = p_create_thread;
}

PhysicsServer2DWrapMT::~PhysicsServer2DWrapMT() {
	memdelete(physics_server_2d);
}
