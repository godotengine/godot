/**************************************************************************/
/*  test_rendering_device_async_download.cpp                              */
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

TEST_FORCE_LINK(test_rendering_device_async_download)

#ifdef RD_ENABLED

#include "core/object/callable_mp.h"
#include "core/templates/hash_map.h"
#include "core/variant/callable_bind.h"
#include "servers/rendering/rendering_device.h"
#include "tests/servers/rendering/mock_rendering_device.h"

#include <cmath>
#include <cstring>

namespace TestRenderingDeviceAsyncDownload {

// Minimal async-readback driver stub to exercise RenderingDevice's pending-download lifecycle headlessly.
class MockAsyncRDD : public TestRenderingDeviceMock::MockRenderingDeviceDriver {
public:
	struct MockBuffer {
		Vector<uint8_t> data;
		bool map_initiated = false;
		bool readable = false;
	};

	struct MockTexture {
		DataFormat format = DATA_FORMAT_MAX;
		DataFormat gpu_format = DATA_FORMAT_MAX;
		uint32_t width = 0;
		uint32_t height = 0;
		Vector<uint8_t> gpu_bytes;
	};

	HashMap<uint64_t, MockBuffer> buffers;
	HashMap<uint64_t, MockTexture> textures;
	Vector<uint64_t> initiated_buffers;
	Vector<uint64_t> freed_textures;
	int *live_buffers = nullptr;
	bool async_readback = true;
	bool block_combined_ds = true;

	void set_texture_gpu_bytes(TextureID p_tex, const Vector<uint8_t> &p_bytes) {
		MockTexture *t = textures.getptr(p_tex.id);
		REQUIRE(t != nullptr);
		t->gpu_bytes = p_bytes;
	}

	BufferID buffer_create(uint64_t p_size, BitField<BufferUsageBits> p_usage, MemoryAllocationType p_allocation_type, uint64_t p_frames_drawn) override {
		uint64_t id = next_id++;
		MockBuffer buf;
		buf.data.resize(MAX(p_size, (uint64_t)1));
		memset(buf.data.ptrw(), 0, buf.data.size());
		buffers.insert(id, buf);
		if (live_buffers) {
			(*live_buffers)++;
		}
		return BufferID(id);
	}
	bool buffer_set_texel_format(BufferID p_buffer, DataFormat p_format) override { return true; }
	void buffer_free(BufferID p_buffer) override {
		if (buffers.erase(p_buffer.id) && live_buffers) {
			(*live_buffers)--;
		}
	}
	uint64_t buffer_get_allocation_size(BufferID p_buffer) override {
		MockBuffer *b = buffers.getptr(p_buffer.id);
		return b ? b->data.size() : 0;
	}
	uint8_t *buffer_map(BufferID p_buffer) override {
		MockBuffer *b = buffers.getptr(p_buffer.id);
		return b ? b->data.ptrw() : nullptr;
	}
	void buffer_unmap(BufferID p_buffer) override {}
	uint8_t *buffer_persistent_map_advance(BufferID p_buffer, uint64_t p_frames_drawn) override { return buffer_map(p_buffer); }
	uint64_t buffer_get_dynamic_offsets(Span<BufferID> p_buffers) override { return 0; }
	uint64_t buffer_get_device_address(BufferID p_buffer) override { return 0; }

	void buffer_initiate_async_map(BufferID p_buffer) override {
		MockBuffer *b = buffers.getptr(p_buffer.id);
		if (b && !b->map_initiated) {
			b->map_initiated = true;
			initiated_buffers.push_back(p_buffer.id);
		}
	}
	bool buffer_is_readable(BufferID p_buffer) override {
		MockBuffer *b = buffers.getptr(p_buffer.id);
		return b && b->readable;
	}

	uint32_t texture_get_gpu_pixel_size(TextureID p_texture) override {
		MockTexture *t = textures.getptr(p_texture.id);
		if (t && t->gpu_format != DATA_FORMAT_MAX) {
			return get_image_format_pixel_size(t->gpu_format);
		}
		return 0;
	}
	DataFormat texture_get_gpu_format(TextureID p_texture) override {
		MockTexture *t = textures.getptr(p_texture.id);
		return t ? t->gpu_format : DATA_FORMAT_MAX;
	}
	void texture_readback_convert(DataFormat p_src_format, DataFormat p_dst_format,
			const uint8_t *p_src, uint32_t p_src_pitch,
			uint8_t *p_dst, uint32_t p_dst_pitch,
			uint32_t p_width, uint32_t p_height) override {
		REQUIRE(p_src_format == DATA_FORMAT_R32_SFLOAT);
		REQUIRE(p_dst_format == DATA_FORMAT_R8_UNORM);
		for (uint32_t y = 0; y < p_height; y++) {
			const float *src_row = reinterpret_cast<const float *>(p_src + y * p_src_pitch);
			uint8_t *dst_row = p_dst + y * p_dst_pitch;
			for (uint32_t x = 0; x < p_width; x++) {
				float clamped = CLAMP(src_row[x], 0.0f, 1.0f);
				dst_row[x] = (uint8_t)Math::round(clamped * 255.0f);
			}
		}
	}

	TextureID texture_create(const TextureFormat &p_format, const TextureView &p_view) override {
		uint64_t id = next_id++;
		MockTexture tex;
		tex.format = p_format.format;
		tex.width = p_format.width;
		tex.height = p_format.height;
		if (p_format.format == DATA_FORMAT_R8_UNORM && (p_format.usage_bits & TEXTURE_USAGE_STORAGE_BIT)) {
			tex.gpu_format = DATA_FORMAT_R32_SFLOAT;
		}
		textures.insert(id, tex);
		return TextureID(id);
	}
	void texture_free(TextureID p_texture) override {
		textures.erase(p_texture.id);
		freed_textures.push_back(p_texture.id);
	}

	void command_copy_texture_to_buffer(CommandBufferID p_cmd_buffer, TextureID p_src_texture, TextureLayout p_src_texture_layout, BufferID p_dst_buffer, VectorView<BufferTextureCopyRegion> p_regions) override {
		MockTexture *tex = textures.getptr(p_src_texture.id);
		MockBuffer *buf = buffers.getptr(p_dst_buffer.id);
		REQUIRE(tex != nullptr);
		REQUIRE(buf != nullptr);
		const uint32_t bpp = get_image_format_pixel_size(tex->gpu_format != DATA_FORMAT_MAX ? tex->gpu_format : tex->format);
		for (uint32_t i = 0; i < p_regions.size(); i++) {
			const BufferTextureCopyRegion &r = p_regions[i];
			const uint32_t row_bytes = (uint32_t)r.texture_region_size.x * bpp;
			for (uint32_t y = 0; y < (uint32_t)r.texture_region_size.y; y++) {
				const uint32_t src_off = ((uint32_t)r.texture_offset.y + y) * tex->width * bpp + (uint32_t)r.texture_offset.x * bpp;
				const uint64_t dst_off = r.buffer_offset + (uint64_t)y * r.row_pitch;
				REQUIRE(src_off + row_bytes <= (uint32_t)tex->gpu_bytes.size());
				REQUIRE(dst_off + row_bytes <= (uint64_t)buf->data.size());
				memcpy(buf->data.ptrw() + dst_off, tex->gpu_bytes.ptr() + src_off, row_bytes);
			}
		}
	}

	uint64_t api_trait_get(ApiTrait p_trait) override {
		if (p_trait == API_TRAIT_TEXTURE_TRANSFER_ALIGNMENT || p_trait == API_TRAIT_TEXTURE_DATA_ROW_PITCH_STEP) {
			return 256;
		}
		return RenderingDeviceDriver::api_trait_get(p_trait);
	}
	String get_api_name() const override { return "MockAsyncWebGPU"; }
	DriverWorkarounds get_driver_workarounds() const override {
		DriverWorkarounds w;
		w.async_texture_readback = async_readback;
		return w;
	}
	// Mirrors the WebGPU driver: depth24plus and combined depth/stencil formats have no complete readback.
	bool texture_supports_full_readback(TextureID p_texture) override {
		const MockTexture *t = textures.getptr(p_texture.id);
		if (!block_combined_ds || !t) {
			return true;
		}
		return t->format != DATA_FORMAT_X8_D24_UNORM_PACK32 && t->format != DATA_FORMAT_D16_UNORM_S8_UINT &&
				t->format != DATA_FORMAT_D24_UNORM_S8_UINT && t->format != DATA_FORMAT_D32_SFLOAT_S8_UINT;
	}
};

class MockAsyncContext : public TestRenderingDeviceMock::MockRenderingContextDriver {
public:
	MockAsyncRDD *async_driver = nullptr;
	int live_buffers = 0;
	bool async_readback = true;
	bool block_combined_ds = true;

	RenderingDeviceDriver *driver_create() override {
		async_driver = memnew(MockAsyncRDD);
		async_driver->live_buffers = &live_buffers;
		async_driver->async_readback = async_readback;
		async_driver->block_combined_ds = block_combined_ds;
		driver = async_driver;
		return async_driver;
	}
	void driver_free(RenderingDeviceDriver *p_driver) override {
		if (p_driver == async_driver) {
			async_driver = nullptr;
		}
		MockRenderingContextDriver::driver_free(p_driver);
	}
};

class DownloadRecorder : public Object {
	GDCLASS(DownloadRecorder, Object);

public:
	Vector<String> order;
	HashMap<String, PackedByteArray> payloads;

	void on_download(const PackedByteArray &p_data, const String &p_tag) {
		order.push_back(p_tag);
		payloads.insert(p_tag, p_data);
	}
};

struct ScopedRDTest {
	RenderingDevice *rd = nullptr;
	DownloadRecorder *rec = nullptr;

	void destroy_rd() {
		if (rd) {
			memdelete(rd);
			rd = nullptr;
		}
	}

	~ScopedRDTest() {
		destroy_rd();
		if (rec) {
			memdelete(rec);
			rec = nullptr;
		}
	}
};

TEST_CASE("[RenderingDevice] Async downloads preserve FIFO order, survive source free, and reject combined depth-stencil") {
	MockAsyncContext ctx;
	ScopedRDTest scoped;
	scoped.rd = memnew(RenderingDevice);
	scoped.rec = memnew(DownloadRecorder);
	RenderingDevice *rd = scoped.rd;
	DownloadRecorder *rec = scoped.rec;
	REQUIRE(rd->initialize(&ctx, DisplayServerEnums::INVALID_WINDOW_ID) == OK);
	MockAsyncRDD *drv = ctx.async_driver;
	REQUIRE(drv != nullptr);

	// Texture 1: R8_UNORM promoted to R32_SFLOAT on GPU (needs format conversion on delivery).
	RD::TextureFormat tf1;
	tf1.format = RD::DATA_FORMAT_R8_UNORM;
	tf1.width = 2;
	tf1.height = 2;
	tf1.usage_bits = RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_FROM_BIT;
	RID tex1 = rd->texture_create(tf1, RD::TextureView());
	REQUIRE(tex1.is_valid());
	const float f32_pixels[4] = { 0.0f, 0.25f, 0.5f, 1.0f };
	Vector<uint8_t> tex1_gpu;
	tex1_gpu.resize(sizeof(f32_pixels));
	memcpy(tex1_gpu.ptrw(), f32_pixels, sizeof(f32_pixels));
	drv->set_texture_gpu_bytes(RDD::TextureID(drv->textures.begin()->key), tex1_gpu);

	// Texture 2: plain RGBA8_UNORM.
	RD::TextureFormat tf2;
	tf2.format = RD::DATA_FORMAT_R8G8B8A8_UNORM;
	tf2.width = 2;
	tf2.height = 1;
	tf2.usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_CAN_COPY_FROM_BIT;
	RID tex2 = rd->texture_create(tf2, RD::TextureView());
	REQUIRE(tex2.is_valid());
	Vector<uint8_t> tex2_gpu = { 10, 20, 30, 40, 50, 60, 70, 80 };
	uint64_t tex2_drv_id = 0;
	for (const KeyValue<uint64_t, MockAsyncRDD::MockTexture> &E : drv->textures) {
		if (E.value.format == RD::DATA_FORMAT_R8G8B8A8_UNORM) {
			tex2_drv_id = E.key;
		}
	}
	REQUIRE(tex2_drv_id != 0);
	drv->set_texture_gpu_bytes(RDD::TextureID(tex2_drv_id), tex2_gpu);

	// Combined depth-stencil and depth24plus must be explicitly rejected on readback.
	RD::TextureFormat tf3;
	tf3.format = RD::DATA_FORMAT_D32_SFLOAT_S8_UINT;
	tf3.width = 2;
	tf3.height = 2;
	tf3.usage_bits = RD::TEXTURE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | RD::TEXTURE_USAGE_CAN_COPY_FROM_BIT;
	RID tex3 = rd->texture_create(tf3, RD::TextureView());
	REQUIRE(tex3.is_valid());

	RD::TextureFormat tf4 = tf3;
	tf4.format = RD::DATA_FORMAT_X8_D24_UNORM_PACK32;
	RID tex4 = rd->texture_create(tf4, RD::TextureView());
	REQUIRE(tex4.is_valid());

	Callable cb_ds = callable_mp(rec, &DownloadRecorder::on_download).bind("ds");
	ERR_PRINT_OFF;
	CHECK(rd->texture_get_data_async(tex3, 0, cb_ds) == ERR_UNAVAILABLE);
	CHECK(rd->texture_get_data_async(tex4, 0, cb_ds) == ERR_UNAVAILABLE);
	ERR_PRINT_ON;

	// Queue both valid downloads, then free tex1 BEFORE submitting or delivering.
	REQUIRE(rd->texture_get_data_async(tex1, 0, callable_mp(rec, &DownloadRecorder::on_download).bind("tex1")) == OK);
	REQUIRE(rd->texture_get_data_async(tex2, 0, callable_mp(rec, &DownloadRecorder::on_download).bind("tex2")) == OK);
	rd->free_rid(tex1);

	// Frame 1: swap_buffers initiates maps, then tries delivery while maps are still pending (one-request lag).
	rd->swap_buffers(false);
	REQUIRE(drv->initiated_buffers.size() == 2);
	const uint64_t staging1 = drv->initiated_buffers[0];
	const uint64_t staging2 = drv->initiated_buffers[1];
	CHECK(rec->order.is_empty());

	// Even if staging2 finishes first, FIFO ordering keeps it queued behind staging1.
	drv->buffers[staging2].readable = true;
	rd->swap_buffers(false);
	CHECK(rec->order.is_empty());

	// Once staging1 is readable, both deliver in FIFO order with intact bytes even though tex1 was freed.
	drv->buffers[staging1].readable = true;
	rd->swap_buffers(false);
	REQUIRE(rec->order.size() == 2);
	CHECK(rec->order[0] == "tex1");
	CHECK(rec->order[1] == "tex2");

	const PackedByteArray &p1 = rec->payloads["tex1"];
	REQUIRE(p1.size() == 4);
	CHECK(p1[0] == 0);
	CHECK(p1[1] == 64);
	CHECK(p1[2] == 128);
	CHECK(p1[3] == 255);

	const PackedByteArray &p2 = rec->payloads["tex2"];
	REQUIRE(p2.size() == 8);
	for (int i = 0; i < 8; i++) {
		CHECK(p2[i] == tex2_gpu[i]);
	}
	CHECK_FALSE(drv->buffers.has(staging1));
	CHECK_FALSE(drv->buffers.has(staging2));

	// Teardown with an undelivered pending download drops it cleanly and frees its staging buffer.
	REQUIRE(rd->texture_get_data_async(tex2, 0, callable_mp(rec, &DownloadRecorder::on_download).bind("unreached")) == OK);
	rd->swap_buffers(false);
	CHECK(rec->order.size() == 2);

	rd->free_rid(tex2);
	rd->free_rid(tex3);
	rd->free_rid(tex4);
	scoped.destroy_rd();
	CHECK(ctx.live_buffers == 0);
	CHECK(rec->order.size() == 2);
}

TEST_CASE("[RenderingDevice] Combined depth-stencil readback is rejected even when async_texture_readback is false") {
	MockAsyncContext ctx;
	ctx.async_readback = false;
	ctx.block_combined_ds = true;
	ScopedRDTest scoped;
	scoped.rd = memnew(RenderingDevice);
	scoped.rec = memnew(DownloadRecorder);
	RenderingDevice *rd = scoped.rd;
	DownloadRecorder *rec = scoped.rec;
	REQUIRE(rd->initialize(&ctx, DisplayServerEnums::INVALID_WINDOW_ID) == OK);

	RD::TextureFormat tf_ds;
	tf_ds.format = RD::DATA_FORMAT_D32_SFLOAT_S8_UINT;
	tf_ds.width = 2;
	tf_ds.height = 2;
	tf_ds.usage_bits = RD::TEXTURE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | RD::TEXTURE_USAGE_CAN_COPY_FROM_BIT;
	RID tex_ds = rd->texture_create(tf_ds, RD::TextureView());
	REQUIRE(tex_ds.is_valid());

	RD::TextureFormat tf_d24 = tf_ds;
	tf_d24.format = RD::DATA_FORMAT_X8_D24_UNORM_PACK32;
	RID tex_d24 = rd->texture_create(tf_d24, RD::TextureView());
	REQUIRE(tex_d24.is_valid());

	Callable cb = callable_mp(rec, &DownloadRecorder::on_download).bind("ds");
	ERR_PRINT_OFF;
	CHECK(rd->texture_get_data(tex_ds, 0).is_empty());
	CHECK(rd->texture_get_data(tex_d24, 0).is_empty());
	CHECK(rd->texture_get_data_async(tex_ds, 0, cb) == ERR_UNAVAILABLE);
	CHECK(rd->texture_get_data_async(tex_d24, 0, cb) == ERR_UNAVAILABLE);
	ERR_PRINT_ON;

	rd->free_rid(tex_ds);
	rd->free_rid(tex_d24);
	scoped.destroy_rd();
	CHECK(ctx.live_buffers == 0);
}

} // namespace TestRenderingDeviceAsyncDownload

#endif // RD_ENABLED
