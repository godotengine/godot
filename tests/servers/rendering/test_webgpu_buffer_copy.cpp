/**************************************************************************/
/*  test_webgpu_buffer_copy.cpp                                           */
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

TEST_FORCE_LINK(test_webgpu_buffer_copy)

#if defined(WEBGPU_ENABLED) && !defined(WEB_ENABLED)

#include "core/config/project_settings.h"
#include "drivers/webgpu/rendering_context_driver_webgpu.h"
#include "drivers/webgpu/rendering_device_driver_webgpu.h"

namespace TestWebGPUBufferCopy {

struct CopyBuffers {
	RenderingDeviceDriverWebGPU &driver;
	RDD::BufferID source;
	RDD::BufferID destination;
	RDD::BufferID readback;

	~CopyBuffers() {
		for (RDD::BufferID buffer : { source, destination, readback }) {
			if (buffer) {
				driver.buffer_free(buffer);
			}
		}
	}
};

static Error check_copies(RenderingContextDriverWebGPU &p_context, RenderingDeviceDriverWebGPU &p_driver, bool p_shadow) {
	uint8_t original[16];
	uint8_t upload[16];
	for (uint8_t i = 0; i < 16; i++) {
		original[i] = i + 1;
		upload[i] = i + 65;
	}

	CopyBuffers buffers{ p_driver, {}, {}, {} };
	buffers.source = p_driver.buffer_create_with_data(16, RDD::BUFFER_USAGE_TRANSFER_FROM_BIT, RDD::MEMORY_ALLOCATION_TYPE_GPU, original, 16);
	buffers.destination = p_driver.buffer_create(15, RDD::BUFFER_USAGE_TRANSFER_FROM_BIT | RDD::BUFFER_USAGE_DYNAMIC_PERSISTENT_BIT, RDD::MEMORY_ALLOCATION_TYPE_GPU, 0);
	buffers.readback = p_driver.buffer_create(40, RDD::BUFFER_USAGE_TRANSFER_TO_BIT, RDD::MEMORY_ALLOCATION_TYPE_CPU, 0);
	ERR_FAIL_COND_V(!buffers.source || !buffers.destination || !buffers.readback, ERR_CANT_CREATE);

	if (p_shadow) {
		uint8_t *shadow = p_driver.buffer_map(buffers.source);
		ERR_FAIL_NULL_V(shadow, FAILED);
		memcpy(shadow, upload, sizeof(upload));
	}
	// Persistent destinations have a CPU shadow after their first update.
	ERR_FAIL_NULL_V(p_driver.buffer_persistent_map_advance(buffers.destination, 1), FAILED);
	const uint64_t allocation = p_driver.buffer_get_allocation_size(buffers.destination);
	const uint64_t stride = allocation / 2;

	WGCommandBuffer cmd;
	cmd.encoder = wgpuDeviceCreateCommandEncoder(p_context.get_device(), nullptr);
	ERR_FAIL_NULL_V(cmd.encoder, ERR_CANT_CREATE);
	const RDD::CommandBufferID command(&cmd);
	const RDD::BufferCopyRegion regions[] = {
		{ 0, 12, 3 }, // Ends at the first slice's logical boundary.
		{ 4, stride + 12, 3 }, // Ends at the second slice's logical boundary.
		{ 8, stride + 8, 3 }, // Rounding would overwrite a neighboring byte.
		{ 8, allocation - 4, 8 }, // Destination allocation overflow.
	};
	ERR_PRINT_OFF
	p_driver.command_copy_buffer(command, buffers.source, buffers.destination, VectorView<RDD::BufferCopyRegion>(regions, 4));
	if (!p_shadow) {
		p_driver.command_copy_buffer(command, buffers.source, buffers.destination, RDD::BufferCopyRegion{ 12, 0, 8 });
	}
	ERR_PRINT_ON
	if (p_shadow) {
		p_driver.buffer_unmap(buffers.source);
	}

	const auto native = [&](RDD::BufferID p_id) {
		return (WGPUBuffer)p_driver.get_resource_native_handle(RDD::DRIVER_RESOURCE_BUFFER, p_id);
	};
	// Read directly from the GPU. Reading the source through command_copy_buffer would upload its shadow again.
	wgpuCommandEncoderCopyBufferToBuffer(cmd.encoder, native(buffers.destination), 0, native(buffers.readback), 0, 16);
	wgpuCommandEncoderCopyBufferToBuffer(cmd.encoder, native(buffers.destination), stride, native(buffers.readback), 16, 16);
	wgpuCommandEncoderCopyBufferToBuffer(cmd.encoder, native(buffers.source), 8, native(buffers.readback), 32, 8);
	WGPUCommandBuffer finished = wgpuCommandEncoderFinish(cmd.encoder, nullptr);
	wgpuCommandEncoderRelease(cmd.encoder);
	ERR_FAIL_NULL_V(finished, FAILED);
	wgpuQueueSubmit(p_context.get_queue(), 1, &finished);
	wgpuCommandBufferRelease(finished);

	const uint8_t *result = p_driver.buffer_map(buffers.readback);
	ERR_FAIL_NULL_V(result, FAILED);
	const uint8_t *source = p_shadow ? upload : original;
	const uint8_t zeros[12] = {};
	for (int slice = 0; slice < 2; slice++) {
		ERR_FAIL_COND_V_MSG(memcmp(result + slice * 16, zeros, 12) != 0, FAILED, "A rejected copy modified the destination.");
		ERR_FAIL_COND_V_MSG(memcmp(result + slice * 16 + 12, source + slice * 4, 3) != 0, FAILED, "A boundary copy lost valid bytes.");
	}
	ERR_FAIL_COND_V_MSG(memcmp(result + 32, original + 8, 8) != 0, FAILED, "A rejected copy uploaded its source shadow.");
	return OK;
}

static int test_buffer_copy() {
	ProjectSettings::get_singleton()->set_setting("rendering/rendering_device/webgpu/native_backend", "auto");
	ProjectSettings::get_singleton()->set_setting("rendering/rendering_device/pipeline_cache/enable", false);
	RenderingContextDriverWebGPU context;
	ERR_FAIL_COND_V(context.initialize() != OK, 1);
	RenderingDeviceDriverWebGPU driver(&context);
	ERR_FAIL_COND_V(driver.initialize(0, 2) != OK, 1);
	wgpuDevicePushErrorScope(context.get_device(), WGPUErrorFilter_Validation);
	const Error direct_result = check_copies(context, driver, false);
	const Error shadow_result = check_copies(context, driver, true);
	bool valid = false;
	WGPUPopErrorScopeCallbackInfo callback = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
	callback.mode = WGPUCallbackMode_WaitAnyOnly;
	callback.userdata1 = &valid;
	callback.callback = [](WGPUPopErrorScopeStatus p_status, WGPUErrorType p_error, WGPUStringView p_message, void *p_valid, void *) {
		*static_cast<bool *>(p_valid) = p_status == WGPUPopErrorScopeStatus_Success && p_error == WGPUErrorType_NoError;
		if (p_message.length && p_message.data) {
			ERR_PRINT(String::utf8(p_message.data, p_message.length == WGPU_STRLEN ? -1 : p_message.length));
		}
	};
	WGPUFutureWaitInfo wait = { wgpuDevicePopErrorScope(context.get_device(), callback), false };
	ERR_FAIL_COND_V(wgpuInstanceWaitAny(context.get_instance(), 1, &wait, UINT64_MAX) != WGPUWaitStatus_Success, 1);
	ERR_FAIL_COND_V(!valid || direct_result != OK || shadow_result != OK, 1);
	print_line("WebGPU buffer copies passed for GPU and shadow-backed sources.");
	return 0;
}

REGISTER_TEST_COMMAND("webgpu-buffer-copy", &test_buffer_copy);

} // namespace TestWebGPUBufferCopy

#endif // WEBGPU_ENABLED && !WEB_ENABLED
