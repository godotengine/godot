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

#include "main/main.h"
#include "servers/rendering/rendering_server_globals.h"

namespace TestGpuFramePacing {

TEST_CASE("[Main] GPU frame pacing counts only frames without skipped draws during boot") {
	GpuFramePacing pacing;
	const uint64_t saved_skipped_draws = RSG::pipeline_skipped_draws;

	// The test harness has no RenderingDevice, so no frame is paced away.
	REQUIRE(pacing.begin_frame(true));
	CHECK(pacing.end_frame());
	CHECK(pacing.complete_frames == 1);

	REQUIRE(pacing.begin_frame(true));
	RSG::pipeline_skipped_draws++;
	CHECK_FALSE(pacing.end_frame());
	CHECK(pacing.complete_frames == 1);

	for (uint32_t i = 1; i < GpuFramePacing::BOOT_FRAMES; i++) {
		REQUIRE(pacing.begin_frame(false));
		CHECK(pacing.end_frame());
	}
	CHECK(pacing.complete_frames == GpuFramePacing::BOOT_FRAMES);

	REQUIRE(pacing.begin_frame(false));
	CHECK_FALSE(pacing.end_frame());
	CHECK(pacing.complete_frames == GpuFramePacing::BOOT_FRAMES);

	RSG::pipeline_skipped_draws = saved_skipped_draws;
}

} // namespace TestGpuFramePacing
