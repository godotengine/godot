/**************************************************************************/
/*  camera_win.cpp                                                        */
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

#include "camera_win.h"

#include "core/object/callable_mp.h"
#include "servers/camera/camera_feed.h"

namespace {

struct MediaFoundation {
	HMODULE platform = LoadLibraryExW(L"mfplat.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
	HMODULE devices = LoadLibraryExW(L"mf.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
	HMODULE reader = LoadLibraryExW(L"mfreadwrite.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);

	decltype(&MFStartup) startup = nullptr;
	decltype(&MFShutdown) shutdown = nullptr;
	decltype(&MFCreateAttributes) create_attributes = nullptr;
	decltype(&MFCreateMediaType) create_media_type = nullptr;
	decltype(&MFEnumDeviceSources) enum_device_sources = nullptr;
	decltype(&MFCreateSourceReaderFromMediaSource) create_source_reader = nullptr;

	MediaFoundation() {
		if (!platform || !devices || !reader) {
			return;
		}
		startup = (decltype(startup))(void *)GetProcAddress(platform, "MFStartup");
		shutdown = (decltype(shutdown))(void *)GetProcAddress(platform, "MFShutdown");
		create_attributes = (decltype(create_attributes))(void *)GetProcAddress(platform, "MFCreateAttributes");
		create_media_type = (decltype(create_media_type))(void *)GetProcAddress(platform, "MFCreateMediaType");
		enum_device_sources = (decltype(enum_device_sources))(void *)GetProcAddress(devices, "MFEnumDeviceSources");
		create_source_reader = (decltype(create_source_reader))(void *)GetProcAddress(reader, "MFCreateSourceReaderFromMediaSource");
	}

	bool is_available() const {
		return startup && shutdown && create_attributes && create_media_type && enum_device_sources && create_source_reader;
	}

	~MediaFoundation() {
		if (reader) {
			FreeLibrary(reader);
		}
		if (devices) {
			FreeLibrary(devices);
		}
		if (platform) {
			FreeLibrary(platform);
		}
	}
};

const MediaFoundation &get_media_foundation() {
	static const MediaFoundation media_foundation;
	return media_foundation;
}

} // namespace

//////////////////////////////////////////////////////////////////////////
// CameraFeedWindows - Subclass for our camera feed on windows

Ref<CameraFeedWindows> CameraFeedWindows::create(IMFActivate *imf_camera_device) {
	Ref<CameraFeedWindows> feed = memnew(CameraFeedWindows);

	UINT32 len;
	HRESULT hr;

	// Store IMFActivate for reactivation.
	feed->imf_activate = imf_camera_device;
	feed->imf_activate->AddRef();

	// Get name.
	wchar_t *camera_name = nullptr;
	hr = imf_camera_device->GetAllocatedString(MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME, &camera_name, &len);
	ERR_FAIL_COND_V_MSG(FAILED(hr), {}, "Unable to get camera name.");
	feed->name = camera_name;
	CoTaskMemFree(camera_name);

	// Get media imf_media_source.
	IMFMediaSource *imf_media_source = nullptr;
	hr = imf_camera_device->ActivateObject(IID_PPV_ARGS(&imf_media_source));
	ERR_FAIL_COND_V_MSG(FAILED(hr), {}, "Unable to activate device.");

	// Get information about device.
	IMFPresentationDescriptor *imf_presentation_descriptor = nullptr;
	hr = imf_media_source->CreatePresentationDescriptor(&imf_presentation_descriptor);
	if (FAILED(hr)) {
		ERR_PRINT("Unable to create presentation descriptor.");
		imf_media_source->Release();
		imf_camera_device->ShutdownObject();
		return {};
	}

	// Get information about video stream.
	BOOL selected;
	IMFStreamDescriptor *imf_stream_descriptor = nullptr;
	hr = imf_presentation_descriptor->GetStreamDescriptorByIndex(0, &selected, &imf_stream_descriptor);
	if (FAILED(hr)) {
		ERR_PRINT("Unable to get stream descriptor.");
		imf_presentation_descriptor->Release();
		imf_media_source->Release();
		imf_camera_device->ShutdownObject();
		return {};
	}

	// Get information about supported media types.
	IMFMediaTypeHandler *imf_media_type_handler = nullptr;
	hr = imf_stream_descriptor->GetMediaTypeHandler(&imf_media_type_handler);
	if (FAILED(hr)) {
		ERR_PRINT("Unable to get media type handler.");
		imf_stream_descriptor->Release();
		imf_presentation_descriptor->Release();
		imf_media_source->Release();
		imf_camera_device->ShutdownObject();
		return {};
	}

	// Actually fill the feed formats.
	feed->fill_formats(imf_media_type_handler);

	// Release all COM objects.
	imf_media_type_handler->Release();
	imf_stream_descriptor->Release();
	imf_presentation_descriptor->Release();
	imf_media_source->Release();

	// Shut down the temporary media source so the device is not held open
	// between format enumeration and the eventual activate_feed() call.
	imf_camera_device->ShutdownObject();

	return feed;
}

void CameraFeedWindows::fill_formats(IMFMediaTypeHandler *imf_media_type_handler) {
	HRESULT hr;
	// Get supported media types.
	DWORD media_type_count = 0;
	hr = imf_media_type_handler->GetMediaTypeCount(&media_type_count);
	ERR_FAIL_COND_MSG(FAILED(hr), "Unable to get media type count.");

	// Track unique format combinations after RGB24 conversion.
	Vector<FormatKey> seen_formats;

	// First pass: collect all formats and check for RGB24.
	Vector<TempFormat> temp_formats;

	for (DWORD i = 0; i < media_type_count; i++) {
		// Get media type.
		IMFMediaType *imf_media_type;
		hr = imf_media_type_handler->GetMediaTypeByIndex(i, &imf_media_type);
		ERR_CONTINUE_MSG(FAILED(hr), "Unable to get media type at index.");

		// Get video_format.
		GUID video_format;
		hr = imf_media_type->GetGUID(MF_MT_SUBTYPE, &video_format);
		if (FAILED(hr)) {
			ERR_PRINT("Unable to get video format for media type.");
			imf_media_type->Release();
			continue;
		}

		// Check if this format can be converted to RGB24.
		bool supported_fmt = false;

		// Formats directly supported by BufferDecoder.
		if (video_format == MFVideoFormat_RGB24 ||
				video_format == MFVideoFormat_NV12 ||
				video_format == MFVideoFormat_YUY2 ||
				video_format == MFVideoFormat_MJPG) {
			supported_fmt = true;
		}
		// Additional formats commonly supported by Media Foundation conversion.
		else if (video_format == MFVideoFormat_RGB32 ||
				video_format == MFVideoFormat_ARGB32 ||
				video_format == MFVideoFormat_UYVY ||
				video_format == MFVideoFormat_YVYU ||
				video_format == MFVideoFormat_I420 ||
				video_format == MFVideoFormat_IYUV ||
				video_format == MFVideoFormat_YV12) {
			supported_fmt = true;
		}
		// H264 requires codec availability - exclude by default.
		// Users can install Media Feature Pack if needed.

		if (!supported_fmt) {
			uint32_t format = video_format.Data1;
			if (!warned_formats.has(format)) {
				if (format <= 255) {
					print_verbose(vformat("Skipping unsupported video format %d.", format));
				} else {
					uint8_t *chars = (uint8_t *)&format;
					print_verbose(vformat("Skipping unsupported video format %c%c%c%c.", chars[0], chars[1], chars[2], chars[3]));
				}
				warned_formats.append(format);
			}

			imf_media_type->Release();
			continue;
		}

		// Get image size.
		UINT32 width = 0, height = 0;
		hr = MFGetAttributeSize(imf_media_type, MF_MT_FRAME_SIZE, &width, &height);
		if (FAILED(hr)) {
			ERR_PRINT("Unable to get frame size for media type.");
			imf_media_type->Release();
			continue;
		}

		UINT32 numerator = 0, denominator = 0;
		hr = MFGetAttributeRatio(imf_media_type, MF_MT_FRAME_RATE, &numerator, &denominator);
		if (FAILED(hr)) {
			ERR_PRINT("Unable to get frame rate for media type.");
			imf_media_type->Release();
			continue;
		}

		// Store format information temporarily.
		TempFormat temp;
		temp.video_format = video_format;
		temp.media_type_index = i;
		temp.is_rgb24 = (video_format == MFVideoFormat_RGB24);

		// Set format string.
		FeedFormat format;
		if (video_format == MFVideoFormat_RGB24) {
			format.format = "RGB24";
		} else if (video_format == MFVideoFormat_RGB32) {
			format.format = "RGB32";
		} else if (video_format == MFVideoFormat_ARGB32) {
			format.format = "ARGB32";
		} else if (video_format == MFVideoFormat_NV12) {
			format.format = "NV12";
		} else if (video_format == MFVideoFormat_YUY2) {
			format.format = "YUY2";
		} else if (video_format == MFVideoFormat_UYVY) {
			format.format = "UYVY";
		} else if (video_format == MFVideoFormat_YVYU) {
			format.format = "YVYU";
		} else if (video_format == MFVideoFormat_I420) {
			format.format = "I420";
		} else if (video_format == MFVideoFormat_IYUV) {
			format.format = "IYUV";
		} else if (video_format == MFVideoFormat_YV12) {
			format.format = "YV12";
		} else if (video_format == MFVideoFormat_MJPG) {
			format.format = "MJPG";
		}
		format.width = width;
		format.height = height;
		format.frame_numerator = denominator;
		format.frame_denominator = numerator;

		temp.format = format;
		temp_formats.append(temp);

		imf_media_type->Release();
	}

	// Second pass: add formats, prioritizing RGB24.
	for (const TempFormat &temp : temp_formats) {
		FormatKey key;
		key.width = temp.format.width;
		key.height = temp.format.height;
		key.frame_numerator = temp.format.frame_numerator;
		key.frame_denominator = temp.format.frame_denominator;
		key.video_format = temp.video_format;
		key.is_rgb24 = temp.is_rgb24;

		// Check if this combination already exists.
		bool should_add = true;
		bool replaced_existing = false;
		for (const FormatKey &seen : seen_formats) {
			if (seen == key) {
				// If we already have this combination and it was RGB24, skip non-RGB24.
				if (seen.is_rgb24 && !temp.is_rgb24) {
					should_add = false;
					break;
				} else if (!seen.is_rgb24 && temp.is_rgb24) {
					// If we have non-RGB24 and this is RGB24, replace it.
					// Remove the existing non-RGB24 format.
					for (int j = formats.size() - 1; j >= 0; j--) {
						if (formats[j].width == key.width &&
								formats[j].height == key.height &&
								formats[j].frame_numerator == key.frame_numerator &&
								formats[j].frame_denominator == key.frame_denominator) {
							formats.remove_at(j);
							format_guids.remove_at(j);
							format_mediatypes.remove_at(j);
							break;
						}
					}
					// Update seen_formats in-place; do not append a new entry.
					for (int j = 0; j < seen_formats.size(); j++) {
						if (seen_formats[j] == key) {
							seen_formats.write[j].is_rgb24 = true;
							break;
						}
					}
					replaced_existing = true;
					break;
				}
				// Both are the same type, skip.
				else {
					should_add = false;
					break;
				}
			}
		}

		if (should_add) {
			// Only append a new seen_formats entry if we did not update one in-place.
			if (!replaced_existing) {
				seen_formats.append(key);
			}

			// Add format.
			formats.append(temp.format);
			format_guids.append(temp.video_format);
			format_mediatypes.append(temp.media_type_index);
		}
	}
}

CameraFeedWindows::~CameraFeedWindows() {
	if (is_active()) {
		deactivate_feed();
	}

	// Release IMFActivate.
	if (imf_activate != nullptr) {
		imf_activate->Release();
		imf_activate = nullptr;
	}
}

bool IMFMediaSource_set_media_type(IMFMediaSource *imf_media_source, uint32_t media_type_index) {
	bool result = false;
	HRESULT hr;

	IMFPresentationDescriptor *imf_presentation_descriptor;
	hr = imf_media_source->CreatePresentationDescriptor(&imf_presentation_descriptor);
	if (SUCCEEDED(hr)) {
		BOOL selected;
		IMFStreamDescriptor *imf_stream_descriptor;
		hr = imf_presentation_descriptor->GetStreamDescriptorByIndex(0, &selected, &imf_stream_descriptor);
		if (SUCCEEDED(hr)) {
			// Get information about supported media types.
			IMFMediaTypeHandler *imf_media_type_handler;
			hr = imf_stream_descriptor->GetMediaTypeHandler(&imf_media_type_handler);
			if (SUCCEEDED(hr)) {
				IMFMediaType *imf_media_type;
				hr = imf_media_type_handler->GetMediaTypeByIndex(media_type_index, &imf_media_type);
				if (SUCCEEDED(hr)) {
					// Set media type.
					hr = imf_media_type_handler->SetCurrentMediaType(imf_media_type);
					if (SUCCEEDED(hr)) {
						result = true;
					}
					imf_media_type->Release();
				}

				imf_media_type_handler->Release();
			}

			imf_stream_descriptor->Release();
		}

		imf_presentation_descriptor->Release();
	}

	return result;
}

bool CameraFeedWindows::activate_feed() {
	ERR_FAIL_COND_V_MSG(selected_format == -1, false, "CameraFeed format needs to be set before activating.");
	ERR_FAIL_INDEX_V_MSG(selected_format, formats.size(), false, "Invalid format index for CameraFeed.");
	ERR_FAIL_COND_V_MSG(imf_activate == nullptr, false, "IMFActivate is null, cannot activate camera feed.");

	bool result = false;
	HRESULT hr;

	// Create media source.
	hr = imf_activate->ActivateObject(IID_PPV_ARGS(&imf_media_source));
	if (SUCCEEDED(hr)) {
		bool media_type_set = IMFMediaSource_set_media_type(imf_media_source, format_mediatypes[selected_format]);

		if (media_type_set) {
			// Create media imf_source_reader.
			IMFAttributes *reader_attributes = nullptr;
			hr = get_media_foundation().create_attributes(&reader_attributes, 2);
			if (SUCCEEDED(hr)) {
				// Enable hardware acceleration if available.
				hr = reader_attributes->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE);
				// Hint to disconnect media source on shutdown to help unblock.
				reader_attributes->SetUINT32(MF_SOURCE_READER_DISCONNECT_MEDIASOURCE_ON_SHUTDOWN, TRUE);

				hr = get_media_foundation().create_source_reader(imf_media_source, reader_attributes, &imf_source_reader);
				reader_attributes->Release();

				if (SUCCEEDED(hr)) {
					// Ensure we are reading the first video stream.
					imf_source_reader->SetStreamSelection(MF_SOURCE_READER_FIRST_VIDEO_STREAM, TRUE);

					// Configure source reader to convert to RGB24.
					IMFMediaType *output_type = nullptr;
					hr = get_media_foundation().create_media_type(&output_type);
					if (SUCCEEDED(hr)) {
						hr = output_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
						hr = output_type->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB24);

						// Try to set RGB24 as output format.
						hr = imf_source_reader->SetCurrentMediaType(
								MF_SOURCE_READER_FIRST_VIDEO_STREAM,
								nullptr,
								output_type);

						if (SUCCEEDED(hr)) {
							result = true;
							use_mf_conversion = true;
							// Windows RGB24 uses BGR byte order. See:
							// https://learn.microsoft.com/en-us/windows/win32/directshow/uncompressed-rgb-video-subtypes
							buffer_decoder = memnew(CopyBufferDecoder(this, CopyBufferDecoder::bgr));
						} else {
							print_verbose(vformat("Media Foundation RGB24 conversion unavailable (0x%08x); trying manual decoder.", (uint32_t)hr));
							// Fallback to manual conversion for formats that support it.
							const GUID &video_format = format_guids[selected_format];
							if (video_format == MFVideoFormat_MJPG ||
									video_format == MFVideoFormat_NV12 ||
									video_format == MFVideoFormat_YUY2 ||
									video_format == MFVideoFormat_RGB24 ||
									video_format == MFVideoFormat_RGB32 ||
									video_format == MFVideoFormat_ARGB32) {
								result = true;
								use_mf_conversion = false;
								// Create buffer decoder.
								buffer_decoder = _create_buffer_decoder();
							} else {
								// Format not supported by either method.
								ERR_PRINT("Format not supported by Media Foundation conversion or manual decoder.");
								result = false;
							}
						}

						output_type->Release();
					}

					if (result) {
						// Start reading.
						exit_flag.clear();
						worker = memnew(std::thread(capture, this));
					}
				}
			}
		}
	} else {
		ERR_PRINT(vformat("IMFActivate::ActivateObject failed: 0x%08x.", (uint32_t)hr));
		// If another application is using the device, provide a human-readable hint.
		if (hr == HRESULT_FROM_WIN32(ERROR_SHARING_VIOLATION)) {
			ERR_PRINT("Check that no other applications are currently using the camera.");
		}
	}

	if (!result) {
		// Clean up COM resources on failure to prevent leaks.
		if (imf_source_reader != nullptr) {
			imf_source_reader->Release();
			imf_source_reader = nullptr;
		}
		if (imf_media_source != nullptr) {
			imf_media_source->Release();
			imf_media_source = nullptr;
		}
	}

	return result;
}

void CameraFeedWindows::deactivate_feed() {
	if (worker != nullptr) {
		exit_flag.set();
		// Attempt to unblock ReadSample by deselecting and flushing the stream.
		if (imf_source_reader) {
			imf_source_reader->SetStreamSelection(MF_SOURCE_READER_FIRST_VIDEO_STREAM, FALSE);
			imf_source_reader->Flush(MF_SOURCE_READER_FIRST_VIDEO_STREAM);
		}
		worker->join();
		memdelete(worker);
		worker = nullptr;
	}

	if (buffer_decoder != nullptr) {
		memdelete(buffer_decoder);
		buffer_decoder = nullptr;
	}

	// Release in safe order: reader first, then media source.
	if (imf_source_reader != nullptr) {
		imf_source_reader->Release();
		imf_source_reader = nullptr;
	}

	if (imf_media_source != nullptr) {
		imf_media_source->Release();
		imf_media_source = nullptr;
	}

	// Shutdown the device.
	if (imf_activate != nullptr) {
		imf_activate->ShutdownObject();
	}
}

void CameraFeedWindows::capture(CameraFeedWindows *feed) {
	print_verbose("Camera feed is now streaming.");
	// Initialize COM on this worker thread to safely use MF objects here.
	HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
	if (FAILED(hr)) {
		ERR_PRINT(vformat("CoInitializeEx failed on capture thread: 0x%08x.", (uint32_t)hr));
		return;
	}
	while (!feed->exit_flag.is_set()) {
		feed->read();
	}
	CoUninitialize();
}

void CameraFeedWindows::read() {
	HRESULT hr = S_OK;
	DWORD flags;
	IMFSample *pSample = nullptr;

	hr = imf_source_reader->ReadSample(
			MF_SOURCE_READER_FIRST_VIDEO_STREAM, // Stream index.
			0, // Flags.
			nullptr, // Actual stream index (not needed).
			&flags, // Receives status flags.
			nullptr, // Timestamp (not needed).
			&pSample // Receives the sample or nullptr.
	);

	if (FAILED(hr)) {
		ERR_PRINT(vformat("ReadSample failed: 0x%08x.", (uint32_t)hr));
		exit_flag.set();
		return;
	}

	// End of stream.
	if (flags & MF_SOURCE_READERF_ENDOFSTREAM) {
		print_verbose("\tEnd of stream.");
		exit_flag.set();
	}
	if (flags & MF_SOURCE_READERF_NEWSTREAM) {
		print_verbose("\tNew stream.");
	}
	if (flags & MF_SOURCE_READERF_NATIVEMEDIATYPECHANGED) {
		print_verbose("\tNative type changed.");
	}
	if (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) {
		print_verbose("\tCurrent type changed.");
	}
	if (flags & MF_SOURCE_READERF_STREAMTICK) {
		print_verbose("\tStream tick.");
	}

	// Process sample.
	if (pSample) {
		IMFMediaBuffer *buffer = nullptr;
		hr = pSample->ConvertToContiguousBuffer(&buffer);
		if (SUCCEEDED(hr) && buffer) {
			BYTE *data = nullptr;
			DWORD buffer_length = 0;
			bool used_2d_buffer = false;

			// Try IMF2DBuffer for stride information (faster).
			IMF2DBuffer *buffer2d = nullptr;
			if (SUCCEEDED(buffer->QueryInterface(IID_PPV_ARGS(&buffer2d)))) {
				LONG pitch = 0;
				BYTE *scan_line = nullptr;
				hr = buffer2d->Lock2D(&scan_line, &pitch);
				if (SUCCEEDED(hr)) {
					data = scan_line;
					buffer_length = abs(pitch) * get_format().height;
					used_2d_buffer = true;

					StreamingBuffer streaming_buffer;
					streaming_buffer.start = data;
					streaming_buffer.length = buffer_length;
					streaming_buffer.pitch = pitch;

					if (buffer_decoder) {
						buffer_decoder->decode(streaming_buffer);
					}

					buffer2d->Unlock2D();
				}
				buffer2d->Release();
			}

			// Fallback: Use standard buffer lock.
			if (!used_2d_buffer) {
				hr = buffer->Lock(&data, nullptr, &buffer_length);
				if (SUCCEEDED(hr)) {
					StreamingBuffer streaming_buffer;
					streaming_buffer.length = buffer_length;

					streaming_buffer.start = data;
					const GUID &subtype = use_mf_conversion ? MFVideoFormat_RGB24 : format_guids[selected_format];
					bool valid_layout = true;
					if (subtype == MFVideoFormat_RGB24 || subtype == MFVideoFormat_RGB32 || subtype == MFVideoFormat_ARGB32) {
						// Contiguous Windows RGB rows are bottom-up and DWORD-aligned.
						const FeedFormat format = get_format();
						const int bytes_per_pixel = subtype == MFVideoFormat_RGB24 ? 3 : 4;
						const int64_t stride = (int64_t(format.width) * bytes_per_pixel + 3) & ~int64_t(3);
						valid_layout = stride > 0 && stride <= INT32_MAX && format.height > 0 && stride * format.height <= buffer_length;
						if (valid_layout) {
							streaming_buffer.start = data + stride * (format.height - 1);
							streaming_buffer.pitch = -int32_t(stride);
						}
					}

					if (buffer_decoder && valid_layout) {
						buffer_decoder->decode(streaming_buffer);
					}

					buffer->Unlock();
				} else {
					ERR_PRINT(vformat("IMFMediaBuffer::Lock failed: 0x%08x.", (uint32_t)hr));
				}
			}

			buffer->Release();
		} else {
			ERR_PRINT(vformat("ConvertToContiguousBuffer failed: 0x%08x.", (uint32_t)hr));
		}
		pSample->Release();
	}
}

Array CameraFeedWindows::get_formats() const {
	Array result;
	for (const FeedFormat &format : formats) {
		Dictionary dictionary;
		dictionary["width"] = format.width;
		dictionary["height"] = format.height;
		dictionary["format"] = format.format;
		dictionary["frame_numerator"] = format.frame_numerator;
		dictionary["frame_denominator"] = format.frame_denominator;
		result.push_back(dictionary);
	}
	return result;
}

CameraFeed::FeedFormat CameraFeedWindows::get_format() const {
	FeedFormat feed_format = {};
	return selected_format == -1 ? feed_format : formats[selected_format];
}

bool CameraFeedWindows::set_format(int p_index, const Dictionary &p_parameters) {
	ERR_FAIL_COND_V_MSG(active, false, "Feed is active.");
	ERR_FAIL_INDEX_V_MSG(p_index, formats.size(), false, "Invalid format index for CameraFeed.");
	selected_format = p_index;
	parameters = p_parameters.duplicate();
	emit_signal(SNAME("format_changed"));

	return true;
}

BufferDecoder *CameraFeedWindows::_create_buffer_decoder() {
	const GUID &video_format = format_guids[selected_format];

	// Only create decoder for formats that Media Foundation can't convert.
	if (video_format == MFVideoFormat_MJPG) {
		return memnew(JpegBufferDecoder(this));
	} else if (video_format == MFVideoFormat_NV12) {
		return memnew(Nv12BufferDecoder(this));
	} else if (video_format == MFVideoFormat_YUY2) {
		return memnew(SeparateYuyvBufferDecoder(this));
	} else if (video_format == MFVideoFormat_RGB24) {
		// Windows RGB24 uses BGR byte order. See:
		// https://learn.microsoft.com/en-us/windows/win32/directshow/uncompressed-rgb-video-subtypes
		return memnew(CopyBufferDecoder(this, CopyBufferDecoder::bgr));
	} else if (video_format == MFVideoFormat_RGB32 || video_format == MFVideoFormat_ARGB32) {
		// Windows RGB32/ARGB32 are stored as BGRX/BGRA; drop the 4th byte and swap to RGB24.
		return memnew(CopyBufferDecoder(this, CopyBufferDecoder::bgrx));
	}

	// Default to null decoder for unsupported formats.
	// These formats will rely on Media Foundation conversion.
	return memnew(NullBufferDecoder(this));
}

//////////////////////////////////////////////////////////////////////////
// CameraWindows - Subclass for our camera server on windows

DWORD CALLBACK CameraWindows::device_changed(HCMNOTIFICATION p_notification, void *p_context, CM_NOTIFY_ACTION p_action, CM_NOTIFY_EVENT_DATA *p_data, DWORD p_size) {
	if (p_action == CM_NOTIFY_ACTION_DEVICEINTERFACEARRIVAL || p_action == CM_NOTIFY_ACTION_DEVICEINTERFACEREMOVAL) {
		// MinGW headers do not provide all camera category GUIDs.
		static constexpr GUID capture = { 0x65e8773d, 0x8f56, 0x11d0, { 0xa3, 0xb9, 0x00, 0xa0, 0xc9, 0x22, 0x31, 0x96 } };
		static constexpr GUID video_camera = { 0xe5323777, 0xf976, 0x4f5b, { 0x9b, 0x55, 0xb9, 0x46, 0x99, 0xc4, 0x6e, 0x44 } };
		static constexpr GUID sensor_camera = { 0x24e552d7, 0x6523, 0x47f7, { 0xa6, 0x47, 0xd3, 0x46, 0x5b, 0xf1, 0xf5, 0xca } };
		const GUID &category = p_data->u.DeviceInterface.ClassGuid;
		if (category == capture || category == video_camera || category == sensor_camera) {
			callable_mp(static_cast<CameraWindows *>(p_context), &CameraWindows::update_feeds).call_deferred(false);
		}
	}
	return ERROR_SUCCESS;
}

void CameraWindows::update_feeds(bool p_initial) {
	if (!monitoring_feeds) {
		return;
	}
	const uint64_t generation = monitoring_generation;
	IMFAttributes *attributes = nullptr;
	HRESULT hr = get_media_foundation().create_attributes(&attributes, 1);
	ERR_FAIL_COND(FAILED(hr));
	IMFActivate **devices = nullptr;
	UINT32 count = 0;
	hr = attributes->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID);
	if (SUCCEEDED(hr)) {
		hr = get_media_foundation().enum_device_sources(attributes, &devices, &count);
	}
	attributes->Release();
	ERR_FAIL_COND_MSG(FAILED(hr), "Error enumerating camera devices.");

	HashSet<String> present;
	bool changed = false;
	for (UINT32 i = 0; i < count; i++) {
		wchar_t *link = nullptr;
		UINT32 length = 0;
		if (generation == monitoring_generation && SUCCEEDED(devices[i]->GetAllocatedString(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK, &link, &length))) {
			String id = link;
			CoTaskMemFree(link);
			present.insert(id);
			if (!device_feeds.has(id)) {
				Ref<CameraFeedWindows> feed = CameraFeedWindows::create(devices[i]);
				if (feed.is_valid()) {
					device_feeds.insert(id, feed);
					changed = true;
					add_feed(feed);
				}
			}
		}
		devices[i]->Release();
	}
	CoTaskMemFree(devices);

	// Signal handlers can stop or restart monitoring during reconciliation.
	Vector<String> removed;
	for (const KeyValue<String, Ref<CameraFeedWindows>> &entry : device_feeds) {
		if (!present.has(entry.key)) {
			removed.push_back(entry.key);
		}
	}
	for (const String &id : removed) {
		if (generation != monitoring_generation) {
			return;
		}
		Ref<CameraFeedWindows> feed = device_feeds[id];
		device_feeds.erase(id);
		changed = true;
		remove_feed(feed);
	}
	if (generation == monitoring_generation && (changed || p_initial)) {
		emit_signal(SNAME(CameraServer::feeds_updated_signal_name));
	}
}

void CameraWindows::remove_all_feeds() {
	HashMap<String, Ref<CameraFeedWindows>> previous(std::move(device_feeds));
	for (const KeyValue<String, Ref<CameraFeedWindows>> &entry : previous) {
		remove_feed(entry.value);
	}
}

CameraWindows::CameraWindows() {
	// The Media Foundation platform is initialized lazily on first use
	// (see set_monitoring_feeds()), so projects that don't use the camera
	// never load or initialize it.
}

CameraWindows::~CameraWindows() {
	if (notification) {
		CM_Unregister_Notification(notification);
	}
	remove_all_feeds();
	if (mf_initialized) {
		get_media_foundation().shutdown();
	}
}

void CameraWindows::set_monitoring_feeds(bool p_monitoring_feeds) {
	if (p_monitoring_feeds == monitoring_feeds) {
		return;
	}

	if (p_monitoring_feeds && !mf_initialized) {
		// Initialize the Media Foundation platform on first use.
		const MediaFoundation &mf = get_media_foundation();
		ERR_FAIL_COND_MSG(!mf.is_available(), "Camera capture requires Media Foundation. On Windows N, install the Media Feature Pack.");
		HRESULT hr = mf.startup(MF_VERSION, MFSTARTUP_FULL);
		ERR_FAIL_COND_MSG(FAILED(hr), "Unable to initialize Media Foundation platform.");
		mf_initialized = true;
	}

	if (p_monitoring_feeds) {
		CM_NOTIFY_FILTER filter = {};
		filter.cbSize = sizeof(filter);
		filter.FilterType = CM_NOTIFY_FILTER_TYPE_DEVICEINTERFACE;
		filter.Flags = CM_NOTIFY_FILTER_FLAG_ALL_INTERFACE_CLASSES;
		CONFIGRET result = CM_Register_Notification(&filter, this, device_changed, &notification);
		ERR_FAIL_COND_MSG(result != CR_SUCCESS, "Unable to monitor camera device changes.");
	} else {
		CM_Unregister_Notification(notification);
		notification = nullptr;
	}
	monitoring_generation++;
	CameraServer::set_monitoring_feeds(p_monitoring_feeds);
	if (monitoring_feeds) {
		update_feeds(true);
	} else {
		remove_all_feeds();
	}
}
