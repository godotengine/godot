/**************************************************************************/
/*  gpu_frame_pacing.cpp                                                  */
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

#include "gpu_frame_pacing.h"

#include "servers/rendering/rendering_server_globals.h"

#ifdef RD_ENABLED
#include "servers/rendering/rendering_device.h"
#endif

bool GpuFramePacing::begin_frame(bool p_automatic) {
	bool pending = false;
	bool full = false;
#ifdef RD_ENABLED
	if (RD *rd = RD::get_singleton()) {
		pending = waiting_for_pipelines && rd->has_pending_pipelines();
		full = p_automatic && !pending && rd->is_gpu_queue_full();
	}
#endif
	return begin_frame(p_automatic, pending, full, RSG::pipeline_skipped_draws);
}

bool GpuFramePacing::end_frame() {
	bool pending = false;
#ifdef RD_ENABLED
	if (complete_frames < BOOT_FRAMES && skipped_draws != RSG::pipeline_skipped_draws) {
		RD *rd = RD::get_singleton();
		pending = rd && rd->has_pending_pipelines();
	}
#endif
	return end_frame(RSG::pipeline_skipped_draws, pending);
}
