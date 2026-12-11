/**************************************************************************/
/*  camera_win.h                                                          */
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

#include "buffer_decoder.h"

#include "servers/camera/camera_feed.h"
#include "servers/camera/camera_server.h"

#include <windows.h>

#include <cfgmgr32.h>
#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mfreadwrite.h>

#include <thread>

class CameraFeedWindows : public CameraFeed {
private:
	// Format tracking structures.
	struct FormatKey {
		int width;
		int height;
		int frame_numerator;
		int frame_denominator;
		GUID video_format;
		bool is_rgb24; // Track if this was originally RGB24.

		bool operator==(const FormatKey &p_other) const {
			return width == p_other.width &&
					height == p_other.height &&
					frame_numerator == p_other.frame_numerator &&
					frame_denominator == p_other.frame_denominator &&
					video_format == p_other.video_format;
		}
	};

	struct TempFormat {
		FeedFormat format;
		GUID video_format;
		DWORD media_type_index;
		bool is_rgb24;
	};

	IMFActivate *imf_activate = nullptr;
	IMFMediaSource *imf_media_source = nullptr;

	IMFSourceReader *imf_source_reader = nullptr;
	std::thread *worker = nullptr;
	Vector<GUID> format_guids;
	Vector<uint32_t> format_mediatypes;

	Vector<uint32_t> warned_formats;

	BufferDecoder *buffer_decoder = nullptr;
	bool use_mf_conversion = false;
	SafeFlag exit_flag;

	static void capture(CameraFeedWindows *p_feed);

	void read();
	void fill_formats(IMFMediaTypeHandler *p_media_type_handler);
	BufferDecoder *_create_buffer_decoder();

public:
	static Ref<CameraFeedWindows> create(IMFActivate *p_camera_device);
	virtual ~CameraFeedWindows();

	virtual Array get_formats() const override;
	virtual FeedFormat get_format() const override;
	virtual bool set_format(int p_index, const Dictionary &p_parameters) override;

	virtual bool activate_feed() override;
	virtual void deactivate_feed() override;
};

class CameraWindows : public CameraServer {
private:
	bool is_mf_initialized = false;

	HCMNOTIFICATION notification = nullptr;
	HashMap<String, Ref<CameraFeedWindows>> device_feeds;
	uint64_t monitoring_generation = 0;

	static DWORD CALLBACK device_changed(HCMNOTIFICATION p_notification, void *p_context, CM_NOTIFY_ACTION p_action, CM_NOTIFY_EVENT_DATA *p_data, DWORD p_size);
	void update_feeds(bool p_is_initial_scan);
	void remove_all_feeds();

public:
	CameraWindows();
	~CameraWindows();

	virtual void set_monitoring_feeds(bool p_monitoring_feeds) override;
};
