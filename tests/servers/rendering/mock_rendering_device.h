/**************************************************************************/
/*  mock_rendering_device.h                                               */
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

#ifdef RD_ENABLED

#include "servers/rendering/rendering_context_driver.h"
#include "servers/rendering/rendering_device_driver.h"
#include "servers/rendering/rendering_shader_container.h"

namespace TestRenderingDeviceMock {

class MockShaderContainerFormat : public RenderingShaderContainerFormat {
public:
	Ref<RenderingShaderContainer> create_container() const override { return Ref<RenderingShaderContainer>(); }
	ShaderLanguageVersion get_shader_language_version() const override { return SHADER_LANGUAGE_VULKAN_VERSION_1_0; }
	ShaderSpirvVersion get_shader_spirv_version(ShaderStage p_stage) const override { return SHADER_SPIRV_VERSION_1_0; }
};

// Minimal headless RenderingDeviceDriver stub for unit tests that exercise RenderingDevice without a GPU.
class MockRenderingDeviceDriver : public RenderingDeviceDriver {
public:
	uint64_t next_id = 1;
	bool pending_pipelines = false;
	bool gpu_queue_full = false;

	Capabilities caps;
	MultiviewCapabilities mv_caps;
	FragmentShadingRateCapabilities fsr_caps;
	FragmentDensityMapCapabilities fdm_caps;
	MockShaderContainerFormat shader_format;

	Error initialize(uint32_t p_device_index, uint32_t p_frame_count) override { return OK; }

	bool has_pending_pipelines() override { return pending_pipelines; }
	bool is_gpu_queue_full() override { return gpu_queue_full; }

	BufferID buffer_create(uint64_t p_size, BitField<BufferUsageBits> p_usage, MemoryAllocationType p_allocation_type, uint64_t p_frames_drawn) override { return BufferID(next_id++); }
	bool buffer_set_texel_format(BufferID p_buffer, DataFormat p_format) override { return true; }
	void buffer_free(BufferID p_buffer) override {}
	uint64_t buffer_get_allocation_size(BufferID p_buffer) override { return 0; }
	uint8_t *buffer_map(BufferID p_buffer) override { return nullptr; }
	void buffer_unmap(BufferID p_buffer) override {}
	uint8_t *buffer_persistent_map_advance(BufferID p_buffer, uint64_t p_frames_drawn) override { return buffer_map(p_buffer); }
	uint64_t buffer_get_dynamic_offsets(Span<BufferID> p_buffers) override { return 0; }
	uint64_t buffer_get_device_address(BufferID p_buffer) override { return 0; }

	TextureID texture_create(const TextureFormat &p_format, const TextureView &p_view) override { return TextureID(next_id++); }
	TextureSamples texture_get_nearest_supported_samples(const TextureFormat &p_format) override { return p_format.samples; }
	TextureID texture_create_from_extension(uint64_t, TextureType, DataFormat, uint32_t, bool, uint32_t) override { return TextureID(); }
	TextureID texture_create_shared(TextureID, const TextureView &) override { return TextureID(); }
	TextureID texture_create_shared_from_slice(TextureID, const TextureView &, TextureSliceType, uint32_t, uint32_t, uint32_t, uint32_t) override { return TextureID(); }
	void texture_free(TextureID p_texture) override {}
	uint64_t texture_get_allocation_size(TextureID p_texture) override { return 0; }
	void texture_get_copyable_layout(TextureID p_texture, const TextureSubresource &p_subresource, TextureCopyableLayout *r_layout) override {
		if (r_layout) {
			r_layout->row_pitch = 256;
			r_layout->size = 256;
		}
	}
	Vector<uint8_t> texture_get_data(TextureID p_texture, uint32_t p_layer) override { return Vector<uint8_t>(); }
	BitField<TextureUsageBits> texture_get_usages_supported_by_format(DataFormat p_format, bool p_cpu_readable) override {
		return BitField<TextureUsageBits>(TEXTURE_USAGE_SAMPLING_BIT | TEXTURE_USAGE_STORAGE_BIT |
				TEXTURE_USAGE_CAN_COPY_FROM_BIT | TEXTURE_USAGE_CAN_COPY_TO_BIT | TEXTURE_USAGE_CAN_UPDATE_BIT |
				TEXTURE_USAGE_COLOR_ATTACHMENT_BIT | TEXTURE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
	}
	bool texture_can_make_shared_with_format(TextureID, DataFormat, bool &) override { return false; }

	void command_copy_texture_to_buffer(CommandBufferID, TextureID, TextureLayout, BufferID, VectorView<BufferTextureCopyRegion>) override {}

	SamplerID sampler_create(const SamplerState &) override { return SamplerID(next_id++); }
	void sampler_free(SamplerID) override {}
	bool sampler_is_format_supported_for_filter(DataFormat, SamplerFilter) override { return true; }
	VertexFormatID vertex_format_create(Span<VertexAttribute>, const VertexAttributeBindingsMap &) override { return VertexFormatID(next_id++); }
	void vertex_format_free(VertexFormatID) override {}
	void command_pipeline_barrier(CommandBufferID, BitField<PipelineStageBits>, BitField<PipelineStageBits>, VectorView<MemoryAccessBarrier>, VectorView<BufferBarrier>, VectorView<TextureBarrier>, VectorView<AccelerationStructureBarrier>) override {}
	FenceID fence_create() override { return FenceID(next_id++); }
	Error fence_wait(FenceID) override { return OK; }
	void fence_free(FenceID) override {}
	SemaphoreID semaphore_create() override { return SemaphoreID(next_id++); }
	void semaphore_free(SemaphoreID) override {}
	CommandQueueFamilyID command_queue_family_get(BitField<CommandQueueFamilyBits>, RenderingContextDriver::SurfaceID = 0) override { return CommandQueueFamilyID(1); }
	CommandQueueID command_queue_create(CommandQueueFamilyID, bool = false) override { return CommandQueueID(next_id++); }
	Error command_queue_execute_and_present(CommandQueueID, VectorView<SemaphoreID>, VectorView<CommandBufferID>, VectorView<SemaphoreID>, FenceID, VectorView<SwapChainID>) override { return OK; }
	void command_queue_free(CommandQueueID) override {}
	CommandPoolID command_pool_create(CommandQueueFamilyID, CommandBufferType) override { return CommandPoolID(next_id++); }
	bool command_pool_reset(CommandPoolID) override { return true; }
	void command_pool_free(CommandPoolID) override {}
	CommandBufferID command_buffer_create(CommandPoolID) override { return CommandBufferID(next_id++); }
	bool command_buffer_begin(CommandBufferID) override { return true; }
	bool command_buffer_begin_secondary(CommandBufferID, RenderPassID, uint32_t, FramebufferID) override { return true; }
	void command_buffer_end(CommandBufferID) override {}
	void command_buffer_execute_secondary(CommandBufferID, VectorView<CommandBufferID>) override {}
	SwapChainID swap_chain_create(RenderingContextDriver::SurfaceID) override { return SwapChainID(next_id++); }
	Error swap_chain_resize(CommandQueueID, SwapChainID, uint32_t) override { return OK; }
	FramebufferID swap_chain_acquire_framebuffer(CommandQueueID, SwapChainID, bool &) override { return FramebufferID(); }
	RenderPassID swap_chain_get_render_pass(SwapChainID) override { return RenderPassID(); }
	DataFormat swap_chain_get_format(SwapChainID) override { return DATA_FORMAT_R8G8B8A8_UNORM; }
	ColorSpace swap_chain_get_color_space(SwapChainID) override { return COLOR_SPACE_REC709_NONLINEAR_SRGB; }
	bool swap_chain_get_hdr_output_supported(SwapChainID) override { return false; }
	void swap_chain_free(SwapChainID) override {}
	FramebufferID framebuffer_create(RenderPassID, VectorView<TextureID>, uint32_t, uint32_t) override { return FramebufferID(next_id++); }
	void framebuffer_free(FramebufferID) override {}
	ShaderID shader_create_from_container(const Ref<RenderingShaderContainer> &, const Vector<ImmutableSampler> &) override { return ShaderID(next_id++); }
	void shader_free(ShaderID) override {}
	void shader_destroy_modules(ShaderID) override {}
	UniformSetID uniform_set_create(VectorView<BoundUniform>, ShaderID, uint32_t, int) override { return UniformSetID(next_id++); }
	void uniform_set_free(UniformSetID) override {}
	uint32_t uniform_sets_get_dynamic_offsets(VectorView<UniformSetID>, ShaderID, uint32_t, uint32_t) const override { return 0; }
	void command_uniform_set_prepare_for_use(CommandBufferID, UniformSetID, ShaderID, uint32_t) override {}
	void command_clear_buffer(CommandBufferID, BufferID, uint64_t, uint64_t) override {}
	void command_copy_buffer(CommandBufferID, BufferID, BufferID, VectorView<BufferCopyRegion>) override {}
	void command_copy_texture(CommandBufferID, TextureID, TextureLayout, TextureID, TextureLayout, VectorView<TextureCopyRegion>) override {}
	void command_resolve_texture(CommandBufferID, TextureID, TextureLayout, uint32_t, uint32_t, TextureID, TextureLayout, uint32_t, uint32_t) override {}
	void command_clear_color_texture(CommandBufferID, TextureID, TextureLayout, const Color &, const TextureSubresourceRange &) override {}
	void command_clear_depth_stencil_texture(CommandBufferID, TextureID, TextureLayout, float, uint8_t, const TextureSubresourceRange &) override {}
	void command_copy_buffer_to_texture(CommandBufferID, BufferID, TextureID, TextureLayout, VectorView<BufferTextureCopyRegion>) override {}
	void pipeline_free(PipelineID) override {}
	void command_bind_push_constants(CommandBufferID, ShaderID, uint32_t, VectorView<uint32_t>) override {}
	bool pipeline_cache_create(const Vector<uint8_t> &) override { return false; }
	void pipeline_cache_free() override {}
	size_t pipeline_cache_query_size() override { return 0; }
	Vector<uint8_t> pipeline_cache_serialize() override { return Vector<uint8_t>(); }
	RenderPassID render_pass_create(VectorView<Attachment>, VectorView<Subpass>, VectorView<SubpassDependency>, uint32_t, AttachmentReference) override { return RenderPassID(next_id++); }
	void render_pass_free(RenderPassID) override {}
	void command_begin_render_pass(CommandBufferID, RenderPassID, FramebufferID, CommandBufferType, const Rect2i &, VectorView<RenderPassClearValue>) override {}
	void command_end_render_pass(CommandBufferID) override {}
	void command_next_render_subpass(CommandBufferID, CommandBufferType) override {}
	void command_render_set_viewport(CommandBufferID, VectorView<Rect2i>) override {}
	void command_render_set_scissor(CommandBufferID, VectorView<Rect2i>) override {}
	void command_render_clear_attachments(CommandBufferID, VectorView<AttachmentClear>, VectorView<Rect2i>) override {}
	void command_bind_render_pipeline(CommandBufferID, PipelineID) override {}
	void command_bind_render_uniform_sets(CommandBufferID, VectorView<UniformSetID>, ShaderID, uint32_t, uint32_t, uint32_t) override {}
	void command_render_draw(CommandBufferID, uint32_t, uint32_t, uint32_t, uint32_t) override {}
	void command_render_draw_indexed(CommandBufferID, uint32_t, uint32_t, uint32_t, int32_t, uint32_t) override {}
	void command_render_draw_indexed_indirect(CommandBufferID, BufferID, uint64_t, uint32_t, uint32_t) override {}
	void command_render_draw_indexed_indirect_count(CommandBufferID, BufferID, uint64_t, BufferID, uint64_t, uint32_t, uint32_t) override {}
	void command_render_draw_indirect(CommandBufferID, BufferID, uint64_t, uint32_t, uint32_t) override {}
	void command_render_draw_indirect_count(CommandBufferID, BufferID, uint64_t, BufferID, uint64_t, uint32_t, uint32_t) override {}
	void command_render_bind_vertex_buffers(CommandBufferID, uint32_t, const BufferID *, const uint64_t *, uint64_t) override {}
	void command_render_bind_index_buffer(CommandBufferID, BufferID, IndexBufferFormat, uint64_t) override {}
	void command_render_set_blend_constants(CommandBufferID, const Color &) override {}
	void command_render_set_line_width(CommandBufferID, float) override {}
	PipelineID render_pipeline_create(ShaderID, VertexFormatID, RenderPrimitive, PipelineRasterizationState, PipelineMultisampleState, PipelineDepthStencilState, PipelineColorBlendState, VectorView<int32_t>, BitField<PipelineDynamicStateFlags>, RenderPassID, uint32_t, VectorView<PipelineSpecializationConstant>) override { return PipelineID(next_id++); }
	void command_bind_compute_pipeline(CommandBufferID, PipelineID) override {}
	void command_bind_compute_uniform_sets(CommandBufferID, VectorView<UniformSetID>, ShaderID, uint32_t, uint32_t, uint32_t) override {}
	void command_compute_dispatch(CommandBufferID, uint32_t, uint32_t, uint32_t) override {}
	void command_compute_dispatch_indirect(CommandBufferID, BufferID, uint64_t) override {}
	PipelineID compute_pipeline_create(ShaderID, VectorView<PipelineSpecializationConstant>) override { return PipelineID(next_id++); }
	AccelerationStructureID blas_create(VectorView<AccelerationStructureGeometry>, BitField<AccelerationStructureFlagBits>) override { return AccelerationStructureID(); }
	AccelerationStructureID tlas_create(uint32_t, BitField<AccelerationStructureFlagBits>) override { return AccelerationStructureID(); }
	void acceleration_structure_instance_write(uint8_t *, const AccelerationStructureInstance &) override {}
	void acceleration_structure_free(AccelerationStructureID) override {}
	uint32_t acceleration_structure_get_scratch_size_bytes(AccelerationStructureID) override { return 0; }
	RaytracingPipelineID raytracing_pipeline_create(VectorView<PipelineShader>, VectorView<uint32_t>, VectorView<uint32_t>, VectorView<HitGroup>, uint32_t, ShaderID) override { return RaytracingPipelineID(); }
	void raytracing_pipeline_free(RaytracingPipelineID) override {}
	bool raytracing_pipeline_get_shader_group_handles(RaytracingPipelineID, uint32_t, VectorView<uint32_t>, uint8_t *, uint32_t) override { return false; }
	void command_build_blas(CommandBufferID, AccelerationStructureID, BufferID) override {}
	void command_build_tlas(CommandBufferID, AccelerationStructureID, BufferID, BufferID, uint32_t, uint32_t) override {}
	void command_bind_raytracing_pipeline(CommandBufferID, RaytracingPipelineID) override {}
	void command_bind_raytracing_uniform_set(CommandBufferID, UniformSetID, ShaderID, uint32_t) override {}
	void command_trace_rays(CommandBufferID, const ShaderBindingTable &, const ShaderBindingTable &, const ShaderBindingTable &, uint32_t, uint32_t, uint32_t) override {}
	QueryPoolID timestamp_query_pool_create(uint32_t) override { return QueryPoolID(next_id++); }
	void timestamp_query_pool_free(QueryPoolID) override {}
	void timestamp_query_pool_get_results(QueryPoolID, uint32_t, uint64_t *) override {}
	uint64_t timestamp_query_result_to_time(uint64_t) override { return 0; }
	void command_timestamp_query_pool_reset(CommandBufferID, QueryPoolID, uint32_t) override {}
	void command_timestamp_write(CommandBufferID, QueryPoolID, uint32_t) override {}
	void command_begin_label(CommandBufferID, const char *, const Color &) override {}
	void command_end_label(CommandBufferID) override {}
	void command_insert_breadcrumb(CommandBufferID, uint32_t) override {}
	void begin_segment(uint32_t, uint32_t) override {}
	void end_segment() override {}
	void set_object_name(ObjectType, ID, const String &) override {}
	uint64_t get_resource_native_handle(DriverResource, ID) override { return 0; }
	uint64_t get_total_memory_used() override { return 0; }
	uint64_t get_lazily_memory_used() override { return 0; }
	uint64_t limit_get(Limit p_limit) override { return 4096; }
	bool has_feature(Features) override { return false; }
	const MultiviewCapabilities &get_multiview_capabilities() override { return mv_caps; }
	const FragmentShadingRateCapabilities &get_fragment_shading_rate_capabilities() override { return fsr_caps; }
	const FragmentDensityMapCapabilities &get_fragment_density_map_capabilities() override { return fdm_caps; }
	String get_api_name() const override { return "MockRD"; }
	String get_api_version() const override { return "1.0"; }
	String get_pipeline_cache_uuid() const override { return "mock-uuid"; }
	const Capabilities &get_capabilities() const override { return caps; }
	const RenderingShaderContainerFormat &get_shader_container_format() const override { return shader_format; }
};

class MockRenderingContextDriver : public RenderingContextDriver {
public:
	Device device;
	MockRenderingDeviceDriver *driver = nullptr;

	MockRenderingContextDriver() {
		device.name = "MockDevice";
		device.type = DEVICE_TYPE_OTHER;
	}

	Error initialize() override { return OK; }
	const Device &device_get(uint32_t) const override { return device; }
	uint32_t device_get_count() const override { return 1; }
	bool device_supports_present(uint32_t, SurfaceID) const override { return false; }
	RenderingDeviceDriver *driver_create() override {
		driver = memnew(MockRenderingDeviceDriver);
		return driver;
	}
	void driver_free(RenderingDeviceDriver *p_driver) override {
		if (p_driver == driver) {
			driver = nullptr;
		}
		memdelete(p_driver);
	}
	SurfaceID surface_create(const void *) override { return 0; }
	void surface_set_size(SurfaceID, uint32_t, uint32_t) override {}
	void surface_set_vsync_mode(SurfaceID, DisplayServerEnums::VSyncMode) override {}
	DisplayServerEnums::VSyncMode surface_get_vsync_mode(SurfaceID) const override { return DisplayServerEnums::VSYNC_DISABLED; }
	void surface_set_hdr_output_enabled(SurfaceID, bool) override {}
	bool surface_get_hdr_output_enabled(SurfaceID) const override { return false; }
	void surface_set_hdr_output_reference_luminance(SurfaceID, float) override {}
	float surface_get_hdr_output_reference_luminance(SurfaceID) const override { return 0.0f; }
	void surface_set_hdr_output_max_luminance(SurfaceID, float) override {}
	float surface_get_hdr_output_max_luminance(SurfaceID) const override { return 0.0f; }
	void surface_set_hdr_output_linear_luminance_scale(SurfaceID, float) override {}
	float surface_get_hdr_output_linear_luminance_scale(SurfaceID) const override { return 1.0f; }
	float surface_get_hdr_output_max_value(SurfaceID) const override { return 1.0f; }
	uint32_t surface_get_width(SurfaceID) const override { return 0; }
	uint32_t surface_get_height(SurfaceID) const override { return 0; }
	void surface_set_needs_resize(SurfaceID, bool) override {}
	bool surface_get_needs_resize(SurfaceID) const override { return false; }
	void surface_destroy(SurfaceID) override {}
	bool is_debug_utils_enabled() const override { return false; }
};

} // namespace TestRenderingDeviceMock

#endif // RD_ENABLED
