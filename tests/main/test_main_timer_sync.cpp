/**************************************************************************/
/*  test_main_timer_sync.cpp                                              */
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

#include "tests/test_macros.h"

TEST_FORCE_LINK(test_main_timer_sync)

#include "main/main_timer_sync.h"

namespace TestMainTimerSync {

TEST_CASE("[MainTimerSync] advance_with_delta accumulates sub-tick deltas into whole physics steps") {
	MainTimerSync sync;
	const double delta = 0.0075; // 0.45 ticks at 60 Hz.

	MainFrameTime frame = sync.advance_with_delta(delta, 60, 8);
	CHECK(frame.process_step == doctest::Approx(delta));
	CHECK(frame.physics_steps == 0);
	CHECK(frame.interpolation_fraction == doctest::Approx(0.45));

	frame = sync.advance_with_delta(delta, 60, 8);
	CHECK(frame.physics_steps == 0);
	CHECK(frame.interpolation_fraction == doctest::Approx(0.9));

	frame = sync.advance_with_delta(delta, 60, 8);
	CHECK(frame.physics_steps == 1);
	CHECK(frame.interpolation_fraction == doctest::Approx(0.35));
}

TEST_CASE("[MainTimerSync] advance_with_delta caps the physics steps of a long stall") {
	MainTimerSync sync;
	const MainFrameTime frame = sync.advance_with_delta(2.0, 60, 8);
	CHECK(frame.process_step == doctest::Approx(2.0));
	CHECK(frame.physics_steps == 8);
}

} // namespace TestMainTimerSync
