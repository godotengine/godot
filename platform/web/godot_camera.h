/**************************************************************************/
/*  godot_camera.h                                                        */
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

#include <emscripten.h>

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

extern void godot_js_camera_stop_monitoring();
extern void godot_js_camera_start_monitoring(
		void *p_context,
		void *p_callback,
		void (*p_callback_ptr)(void *p_context, void *p_callback, const char *p_result));

// Keep these values in sync with the event codes in library_godot_camera.js.
enum GodotCameraEvent {
	GODOT_CAMERA_EVENT_FORMATS,
	GODOT_CAMERA_EVENT_ERROR,
	GODOT_CAMERA_EVENT_PERMISSION_REVOKED,
	GODOT_CAMERA_EVENT_ENDED,
};

typedef void (*GodotCameraFrameCallback)(void *p_context, const uint8_t *p_data, int p_length, int p_width, int p_height, int p_pixel_format, int p_facing_mode, int p_rotation);
typedef void (*GodotCameraEventCallback)(void *p_context, enum GodotCameraEvent p_event, const char *p_payload);

extern void godot_js_camera_get_pixel_data(
		void *p_context,
		const char *p_device_id,
		const int p_width,
		const int p_height,
		int p_separate_yuv,
		GodotCameraFrameCallback p_frame_callback,
		GodotCameraEventCallback p_event_callback);

extern void godot_js_camera_stop_stream(const char *p_device_id);

extern void godot_js_camera_abort(void *p_context);

#ifdef __cplusplus
}
#endif
