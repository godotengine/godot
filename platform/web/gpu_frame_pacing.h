/**************************************************************************/
/*  gpu_frame_pacing.h                                                    */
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

#include <cstdint>

struct GpuFramePacing {
	static constexpr uint32_t BOOT_FRAMES = 8;
	bool waiting_for_pipelines = false;
	uint32_t gpu_queue_skips = 0;
	uint32_t complete_frames = 0;
	uint64_t skipped_draws = 0;

	bool begin_frame(bool p_automatic);
	bool end_frame();

	bool begin_frame(bool p_automatic, bool p_pending, bool p_full, uint64_t p_skipped_draws) {
		waiting_for_pipelines = waiting_for_pipelines && p_pending;
		if (p_automatic && waiting_for_pipelines) {
			return false;
		}
		if (p_automatic && p_full) {
			gpu_queue_skips++;
			return false;
		}
		skipped_draws = p_skipped_draws;
		return true;
	}

	bool end_frame(uint64_t p_skipped_draws, bool p_pending) {
		if (complete_frames >= BOOT_FRAMES) {
			return false;
		}
		if (skipped_draws == p_skipped_draws) {
			complete_frames++;
			return true;
		}
		waiting_for_pipelines = p_pending;
		return false;
	}
};
