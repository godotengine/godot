/**************************************************************************/
/*  test_texture_streaming.h                                              */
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

#include "modules/modules_enabled.gen.h"

#ifdef MODULE_TEXTURE_STREAMING_ENABLED

#include "../texture_streaming.h"

#include "tests/test_macros.h"

namespace TestTextureStreaming {

TEST_CASE("[TextureStreaming] Feedback is sampled every frame with an interval of 1") {
	for (uint64_t instance = 0; instance < 64; instance++) {
		for (uint64_t frame = 0; frame < 8; frame++) {
			CHECK(TextureStreaming::is_feedback_sampled(instance * 4099, frame, 1));
			CHECK(TextureStreaming::is_feedback_sampled(instance * 4099, frame, 0));
		}
	}
}

TEST_CASE("[TextureStreaming] Each instance is sampled exactly once per interval") {
	for (uint32_t interval = 2; interval <= 16; interval++) {
		for (uint64_t instance = 0; instance < 256; instance++) {
			const uint64_t instance_id = 0x10000 + instance * 48;
			for (uint64_t start = 0; start < 3; start++) {
				uint32_t sampled = 0;
				for (uint64_t frame = start * 1000; frame < start * 1000 + interval; frame++) {
					sampled += TextureStreaming::is_feedback_sampled(instance_id, frame, interval) ? 1 : 0;
				}
				CHECK_MESSAGE(sampled == 1, vformat("Instance %d with interval %d was sampled %d times.", instance, interval, sampled));
			}
		}
	}
}

TEST_CASE("[TextureStreaming] Sampled instances are spread across frames") {
	// Instances allocated next to each other must not all be sampled on the same frame,
	// otherwise the cost of feedback would be concentrated on one frame out of every interval.
	const uint32_t interval = 4;
	const uint64_t instance_count = 1024;
	for (uint64_t frame = 0; frame < interval; frame++) {
		uint32_t sampled = 0;
		for (uint64_t instance = 0; instance < instance_count; instance++) {
			sampled += TextureStreaming::is_feedback_sampled(0x10000 + instance * 48, frame, interval) ? 1 : 0;
		}
		CHECK(sampled > instance_count / interval / 2);
		CHECK(sampled < instance_count / interval * 2);
	}
}

} // namespace TestTextureStreaming

#endif // MODULE_TEXTURE_STREAMING_ENABLED
