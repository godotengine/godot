/**************************************************************************/
/*  buffer_decoder.cpp                                                    */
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

#include "buffer_decoder.h"

#include "core/os/thread.h"
#include "servers/camera/camera_feed.h"

#ifdef LINUXBSD_ENABLED
#include <linux/videodev2.h>
#endif

BufferDecoder::BufferDecoder(CameraFeed *p_camera_feed) {
	camera_feed = p_camera_feed;
	width = camera_feed->get_format().width;
	height = camera_feed->get_format().height;
	image.instantiate();
}

AbstractYuyvBufferDecoder::AbstractYuyvBufferDecoder(CameraFeed *p_camera_feed) :
		BufferDecoder(p_camera_feed) {
#ifdef LINUXBSD_ENABLED
	switch (camera_feed->get_format().pixel_format) {
		case V4L2_PIX_FMT_YYUV:
			component_indexes = new int[4]{ 0, 1, 2, 3 };
			break;
		case V4L2_PIX_FMT_YVYU:
			component_indexes = new int[4]{ 0, 2, 3, 1 };
			break;
		case V4L2_PIX_FMT_UYVY:
			component_indexes = new int[4]{ 1, 3, 0, 2 };
			break;
		case V4L2_PIX_FMT_VYUY:
			component_indexes = new int[4]{ 1, 3, 2, 0 };
			break;
		default:
			component_indexes = new int[4]{ 0, 2, 1, 3 };
	}
#else
	component_indexes = new int[4]{ 0, 2, 1, 3 };
#endif
}

AbstractYuyvBufferDecoder::~AbstractYuyvBufferDecoder() {
	delete[] component_indexes;
}

SeparateYuyvBufferDecoder::SeparateYuyvBufferDecoder(CameraFeed *p_camera_feed) :
		AbstractYuyvBufferDecoder(p_camera_feed) {
	y_image_data.resize(width * height);
	cbcr_image_data.resize(width * height);
	y_image.instantiate();
	cbcr_image.instantiate();
}

void SeparateYuyvBufferDecoder::decode(StreamingBuffer p_buffer) {
	uint8_t *y_dst = (uint8_t *)y_image_data.ptrw();
	uint8_t *uv_dst = (uint8_t *)cbcr_image_data.ptrw();
	uint8_t *src = (uint8_t *)p_buffer.start;
	const int pitch = p_buffer.pitch != 0 ? p_buffer.pitch : width * 2;
	for (int y = 0; y < height; y++) {
		const uint8_t *row = src + ptrdiff_t(y) * pitch;
		for (int x = 0; x < width; x += 2, row += 4) {
			*y_dst++ = row[component_indexes[0]];
			*y_dst++ = row[component_indexes[1]];
			*uv_dst++ = row[component_indexes[2]];
			*uv_dst++ = row[component_indexes[3]];
		}
	}

#ifdef WINDOWS_ENABLED
	camera_feed->call_deferred("set_ycbcr_images",
			Image::create_from_data(width, height, false, Image::FORMAT_L8, y_image_data),
			Image::create_from_data(width / 2, height, false, Image::FORMAT_RG8, cbcr_image_data));
#else
	if (y_image.is_valid()) {
		y_image->set_data(width, height, false, Image::FORMAT_L8, y_image_data);
	} else {
		y_image.instantiate(width, height, false, Image::FORMAT_RGB8, y_image_data);
	}
	if (cbcr_image.is_valid()) {
		cbcr_image->set_data(width, height, false, Image::FORMAT_L8, cbcr_image_data);
	} else {
		cbcr_image.instantiate(width, height, false, Image::FORMAT_RGB8, cbcr_image_data);
	}

	camera_feed->set_ycbcr_images(y_image, cbcr_image);
#endif
}

#ifdef LINUXBSD_ENABLED
YuyvToGrayscaleBufferDecoder::YuyvToGrayscaleBufferDecoder(CameraFeed *p_camera_feed) :
		AbstractYuyvBufferDecoder(p_camera_feed) {
	image_data.resize(width * height);
}

void YuyvToGrayscaleBufferDecoder::decode(StreamingBuffer p_buffer) {
	uint8_t *dst = (uint8_t *)image_data.ptrw();
	uint8_t *src = (uint8_t *)p_buffer.start;
	uint8_t *y0_src = src + component_indexes[0];
	uint8_t *y1_src = src + component_indexes[1];

	for (int i = 0; i < width * height; i += 2) {
		*dst++ = *y0_src;
		*dst++ = *y1_src;

		y0_src += 4;
		y1_src += 4;
	}

	if (image.is_valid()) {
		image->set_data(width, height, false, Image::FORMAT_L8, image_data);
	} else {
		image.instantiate(width, height, false, Image::FORMAT_RGB8, image_data);
	}

	camera_feed->set_rgb_image(image);
}

YuyvToRgbBufferDecoder::YuyvToRgbBufferDecoder(CameraFeed *p_camera_feed) :
		AbstractYuyvBufferDecoder(p_camera_feed) {
	image_data.resize(width * height * 3);
}

void YuyvToRgbBufferDecoder::decode(StreamingBuffer p_buffer) {
	uint8_t *src = (uint8_t *)p_buffer.start;
	uint8_t *y0_src = src + component_indexes[0];
	uint8_t *y1_src = src + component_indexes[1];
	uint8_t *u_src = src + component_indexes[2];
	uint8_t *v_src = src + component_indexes[3];
	uint8_t *dst = (uint8_t *)image_data.ptrw();

	for (int i = 0; i < width * height; i += 2) {
		int u = *u_src;
		int v = *v_src;
		int u1 = (((u - 128) << 7) + (u - 128)) >> 6;
		int rg = (((u - 128) << 1) + (u - 128) + ((v - 128) << 2) + ((v - 128) << 1)) >> 3;
		int v1 = (((v - 128) << 1) + (v - 128)) >> 1;

		*dst++ = CLAMP(*y0_src + v1, 0, 255);
		*dst++ = CLAMP(*y0_src - rg, 0, 255);
		*dst++ = CLAMP(*y0_src + u1, 0, 255);

		*dst++ = CLAMP(*y1_src + v1, 0, 255);
		*dst++ = CLAMP(*y1_src - rg, 0, 255);
		*dst++ = CLAMP(*y1_src + u1, 0, 255);

		y0_src += 4;
		y1_src += 4;
		u_src += 4;
		v_src += 4;
	}

	if (image.is_valid()) {
		image->set_data(width, height, false, Image::FORMAT_RGB8, image_data);
	} else {
		image.instantiate(width, height, false, Image::FORMAT_RGB8, image_data);
	}

	camera_feed->set_rgb_image(image);
}
#endif // LINUXBSD_ENABLED

BgrBufferDecoder::BgrBufferDecoder(CameraFeed *p_feed, int p_bytes_per_pixel) :
		BufferDecoder(p_feed), bytes_per_pixel(p_bytes_per_pixel) {
	pixels.resize(width * height * 3);
}

void BgrBufferDecoder::decode(StreamingBuffer p_buffer) {
	const uint8_t *row = static_cast<const uint8_t *>(p_buffer.start);
	const ptrdiff_t pitch = p_buffer.pitch != 0 ? p_buffer.pitch : ptrdiff_t(width) * bytes_per_pixel;
	uint8_t *dst = pixels.ptrw();
	for (int y = 0; y < height; y++) {
		const uint8_t *src = row + y * pitch;
		for (int x = 0; x < width; x++, src += bytes_per_pixel) {
			*dst++ = src[2];
			*dst++ = src[1];
			*dst++ = src[0];
		}
	}

	Ref<Image> frame = Image::create_from_data(width, height, false, Image::FORMAT_RGB8, pixels);
	if (Thread::is_main_thread()) {
		camera_feed->set_rgb_image(frame);
	} else {
		camera_feed->call_deferred("set_rgb_image", frame);
	}
}

CopyBufferDecoder::CopyBufferDecoder(CameraFeed *p_camera_feed, bool p_is_rgba) :
		BufferDecoder(p_camera_feed) {
	is_rgba = p_is_rgba;
	image_data.resize(width * height * (is_rgba ? 4 : 2));
}

void CopyBufferDecoder::decode(StreamingBuffer p_buffer) {
	uint8_t *dst = (uint8_t *)image_data.ptrw();
	memcpy(dst, p_buffer.start, p_buffer.length);

	if (image.is_valid()) {
		image->set_data(width, height, false, is_rgba ? Image::FORMAT_RGBA8 : Image::FORMAT_LA8, image_data);
	} else {
		image.instantiate(width, height, false, is_rgba ? Image::FORMAT_RGBA8 : Image::FORMAT_LA8, image_data);
	}

	camera_feed->set_rgb_image(image);
}

JpegBufferDecoder::JpegBufferDecoder(CameraFeed *p_camera_feed) :
		BufferDecoder(p_camera_feed) {
}

void JpegBufferDecoder::decode(StreamingBuffer p_buffer) {
	image_data.resize(p_buffer.length);
	uint8_t *dst = (uint8_t *)image_data.ptrw();
	memcpy(dst, p_buffer.start, p_buffer.length);
#ifdef WINDOWS_ENABLED
	// A queued frame must retain its image until the main thread presents it.
	image.instantiate();
#endif
	if (image->load_jpg_from_buffer(image_data) == OK) {
#ifdef WINDOWS_ENABLED
		camera_feed->call_deferred("set_rgb_image", image);
#else
		camera_feed->set_rgb_image(image);
#endif
	}
}

SeparateYuv420BufferDecoder::SeparateYuv420BufferDecoder(CameraFeed *p_feed, Layout p_layout) :
		BufferDecoder(p_feed), layout(p_layout) {
	luma.instantiate(width, height, false, Image::FORMAT_L8);
	chroma.instantiate(width / 2 + width % 2, height / 2 + height % 2, false, Image::FORMAT_RG8);
}

void SeparateYuv420BufferDecoder::decode(StreamingBuffer p_buffer) {
	const int chroma_width = chroma->get_width();
	const int chroma_height = chroma->get_height();
	const int y_pitch = p_buffer.pitch != 0 ? p_buffer.pitch : width;
	ERR_FAIL_COND(width <= 0 || height <= 0 || chroma_height <= 0 || y_pitch < width);
	ERR_FAIL_COND(p_buffer.length / size_t(y_pitch) < size_t(height));
	const size_t y_bytes = size_t(y_pitch) * height;
	const size_t uv_row_bytes = size_t(chroma_width) * 2;
	const size_t uv_pitch = layout == NV12 && p_buffer.pitch != 0 ? size_t(y_pitch) : uv_row_bytes;
	ERR_FAIL_COND(uv_pitch < uv_row_bytes);
	ERR_FAIL_COND(y_bytes > p_buffer.length || (p_buffer.length - y_bytes) / chroma_height < uv_pitch);

	const uint8_t *src = static_cast<const uint8_t *>(p_buffer.start);
	uint8_t *dst = luma->ptrw();
	if (y_pitch == width) {
		memcpy(dst, src, y_bytes);
	} else {
		for (int row = 0; row < height; row++) {
			memcpy(dst + size_t(row) * width, src + size_t(row) * y_pitch, width);
		}
	}

	const uint8_t *uv = src + y_bytes;
	dst = chroma->ptrw();
	if (layout == I420) {
		// Tightly packed U and V planes. I420A's trailing alpha plane is ignored.
		const size_t plane_size = size_t(chroma_width) * chroma_height;
		for (size_t j = 0; j < plane_size; j++) {
			*dst++ = uv[j];
			*dst++ = uv[plane_size + j];
		}
	} else if (uv_pitch == uv_row_bytes) {
		memcpy(dst, uv, uv_row_bytes * chroma_height);
	} else {
		for (int row = 0; row < chroma_height; row++) {
			memcpy(dst + row * uv_row_bytes, uv + row * uv_pitch, uv_row_bytes);
		}
	}

#ifdef WINDOWS_ENABLED
	// The capture thread may decode again before the main thread presents this frame.
	camera_feed->call_deferred("set_ycbcr_images", luma->duplicate(), chroma->duplicate());
#else
	camera_feed->set_ycbcr_images(luma, chroma);
#endif
}
