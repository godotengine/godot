/**************************************************************************/
/*  test_gpu_frame_pacing.cpp                                             */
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

TEST_FORCE_LINK(test_gpu_frame_pacing)

#include "platform/web/gpu_frame_pacing.h"

namespace TestGpuFramePacing {

// Desktop doctests supply the RD queue and pipeline state directly. The Web wrappers read it from the live renderer.
TEST_CASE("[Web] GPU frame pacing counts only frames without skipped draws during boot") {
	GpuFramePacing pacing;
	REQUIRE(pacing.begin_frame(true, false, false, 10));
	CHECK(pacing.end_frame(10, false));
	REQUIRE(pacing.begin_frame(true, false, false, 10));
	CHECK_FALSE(pacing.end_frame(11, true));
	CHECK(pacing.waiting_for_pipelines);
	CHECK_FALSE(pacing.begin_frame(true, true, true, 11));
	CHECK(pacing.gpu_queue_skips == 0);
	CHECK(pacing.begin_frame(false, true, true, 11));
	CHECK_FALSE(pacing.begin_frame(true, false, true, 11));
	CHECK_FALSE(pacing.waiting_for_pipelines);
	CHECK(pacing.gpu_queue_skips == 1);
	for (uint32_t i = 1; i < GpuFramePacing::BOOT_FRAMES; i++) {
		REQUIRE(pacing.begin_frame(true, false, false, 11));
		CHECK(pacing.end_frame(11, false));
	}
	CHECK_FALSE(pacing.end_frame(11, false));
	CHECK(pacing.complete_frames == GpuFramePacing::BOOT_FRAMES);
}

} // namespace TestGpuFramePacing
