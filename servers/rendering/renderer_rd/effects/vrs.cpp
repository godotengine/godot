/**************************************************************************/
/*  vrs.cpp                                                               */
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

#include "vrs.h"

#include "servers/rendering/renderer_rd/renderer_compositor_rd.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"
#include "servers/rendering/renderer_rd/storage_rd/texture_storage.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

#ifndef XR_DISABLED
#include "servers/xr/xr_interface.h"
#include "servers/xr/xr_server.h"
#endif // XR_DISABLED

using namespace RendererRD;

VRS::VRS() {
	{
		Vector<String> vrs_modes;
		vrs_modes.push_back("\n"); // VRS_DEFAULT
		vrs_modes.push_back("\n#define USE_MULTIVIEW\n"); // VRS_MULTIVIEW
		vrs_modes.push_back("\n#define SPLIT_RG\n"); // VRS_RG
		vrs_modes.push_back("\n#define SPLIT_RG\n#define USE_MULTIVIEW\n"); // VRS_RG_MULTIVIEW

		vrs_shader.shader.initialize(vrs_modes);

		if (!RendererCompositorRD::get_singleton()->is_xr_enabled()) {
			vrs_shader.shader.set_variant_enabled(VRS_MULTIVIEW, false);
		}

		vrs_shader.shader_version = vrs_shader.shader.version_create();

		//use additive

		for (int i = 0; i < VRS_MAX; i++) {
			if (vrs_shader.shader.is_variant_enabled(i)) {
				vrs_shader.pipelines[i].setup(vrs_shader.shader.version_get_shader(vrs_shader.shader_version, i), RD::RENDER_PRIMITIVE_TRIANGLES, RD::PipelineRasterizationState(), RD::PipelineMultisampleState(), RD::PipelineDepthStencilState(), RD::PipelineColorBlendState::create_disabled(), 0);
			} else {
				vrs_shader.pipelines[i].clear();
			}
		}
	}
}

VRS::~VRS() {
	vrs_shader.shader.version_free(vrs_shader.shader_version);
}

void VRS::copy_vrs(RID p_source_rd_texture, RID p_dest_framebuffer, bool p_multiview) {
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(uniform_set_cache);
	MaterialStorage *material_storage = MaterialStorage::get_singleton();
	ERR_FAIL_NULL(material_storage);
	ERR_FAIL_COND(p_source_rd_texture.is_null());
	ERR_FAIL_COND(p_dest_framebuffer.is_null());

	// setup our uniforms
	RID default_sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);

	RD::Uniform u_source_rd_texture(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ default_sampler, p_source_rd_texture }));

	int mode = 0;
	VRSPushConstant push_constant = {};
	bool uses_rg_format = RD::get_singleton()->vrs_get_format() == RD::DATA_FORMAT_R8G8_UNORM;
	if (uses_rg_format) {
		mode = p_multiview ? VRS_RG_MULTIVIEW : VRS_RG;
	} else {
		mode = p_multiview ? VRS_MULTIVIEW : VRS_DEFAULT;

		// Default to 4x4 as it's not possible to query the max fragment size from RenderingDevice. This can be improved to use the largest size
		// available if this code is moved over to RenderingDevice at some point.
		push_constant.max_texel_factor = 2.0;
	}

	RID shader = vrs_shader.shader.version_get_shader(vrs_shader.shader_version, mode);
	ERR_FAIL_COND(shader.is_null());

	RD::DrawListID draw_list = RD::get_singleton()->draw_list_begin(p_dest_framebuffer, RD::DRAW_IGNORE_ALL);
	RD::get_singleton()->draw_list_bind_render_pipeline(draw_list, vrs_shader.pipelines[mode].get_render_pipeline(RD::INVALID_ID, RD::get_singleton()->framebuffer_get_format(p_dest_framebuffer)));
	RD::get_singleton()->draw_list_bind_uniform_set(draw_list, uniform_set_cache->get_cache(shader, 0, u_source_rd_texture), 0);
	RD::get_singleton()->draw_list_set_push_constant(draw_list, &push_constant, sizeof(VRSPushConstant));
	RD::get_singleton()->draw_list_draw(draw_list, false, 1u, 3u);
	RD::get_singleton()->draw_list_end();
}

Size2i VRS::get_vrs_texture_size(const Size2i p_base_size) const {
	Size2i vrs_texel_size = RD::get_singleton()->vrs_get_texel_size();
	return Size2i((p_base_size.x + vrs_texel_size.x - 1) / vrs_texel_size.x, (p_base_size.y + vrs_texel_size.y - 1) / vrs_texel_size.y);
}

RID VRS::get_vrs_fb(RID p_vrs_texture, uint32_t p_view_count) {
	Vector<RID> textures;
	textures.push_back(p_vrs_texture);

	Vector<RD::FramebufferPass> passes;
	RD::FramebufferPass pass;
	pass.color_attachments.push_back(0);
	passes.push_back(pass);

	// We use get_cache_multipass instead of get_cache_multiview because the default behavior is for
	// our vrs_texture to be used as the VRS attachment. In this particular case we're writing to it
	// so it needs to be set as our color attachment

	return FramebufferCacheRD::get_singleton()->get_cache_multipass(textures, passes, p_view_count);
}

void VRS::update_vrs_texture(RID p_vrs_texture, Ref<RenderSceneBuffersRD> p_render_buffers) {
	TextureStorage *texture_storage = TextureStorage::get_singleton();
	ERR_FAIL_NULL(texture_storage);
	RID render_target = p_render_buffers->get_render_target();
	ERR_FAIL_COND(render_target.is_null());
	RSE::ViewportVRSMode vrs_mode = texture_storage->render_target_get_vrs_mode(render_target);
	RSE::ViewportVRSUpdateMode vrs_update_mode = texture_storage->render_target_get_vrs_update_mode(render_target);

	if (vrs_mode == RSE::VIEWPORT_VRS_DISABLED || vrs_update_mode == RSE::VIEWPORT_VRS_UPDATE_DISABLED) {
		return;
	}

	RD::get_singleton()->draw_command_begin_label("VRS Setup");

	if (vrs_mode == RSE::VIEWPORT_VRS_TEXTURE) {
		RID vrs_texture = texture_storage->render_target_get_vrs_texture(render_target);
		if (vrs_texture.is_valid()) {
			RID rd_texture = texture_storage->texture_get_rd_texture(vrs_texture);
			int layers = texture_storage->texture_get_layers(vrs_texture);
			if (rd_texture.is_valid()) {
				RID vrs_fb = get_vrs_fb(p_vrs_texture, p_render_buffers->get_view_count());

				// Copy into our density buffer
				copy_vrs(rd_texture, vrs_fb, layers > 1);

				if (vrs_update_mode == RSE::VIEWPORT_VRS_UPDATE_ONCE) {
					texture_storage->render_target_set_vrs_update_mode(render_target, RSE::VIEWPORT_VRS_UPDATE_DISABLED);
				}

				// Once we successfully copy we can set this to true until our VRS texture gets cleared or our mode changes.
				p_render_buffers->set_has_valid_vrs_image(true);
			}
		}
#ifndef XR_DISABLED
	} else if (vrs_mode == RSE::VIEWPORT_VRS_XR) {
		Ref<XRInterface> interface = XRServer::get_singleton()->get_primary_interface();
		if (interface.is_valid()) {
			XRInterface::VRSTextureFormat texture_format = interface->get_vrs_texture_format();
			if (texture_format == XRInterface::XR_VRS_TEXTURE_FORMAT_UNIFIED) {
				RID vrs_texture = interface->get_vrs_texture();
				if (vrs_texture.is_valid()) {
					RID rd_texture = texture_storage->texture_get_rd_texture(vrs_texture);
					int layers = texture_storage->texture_get_layers(vrs_texture);

					if (rd_texture.is_valid()) {
						RID vrs_fb = get_vrs_fb(p_vrs_texture, p_render_buffers->get_view_count());

						// Copy into our density buffer
						copy_vrs(rd_texture, vrs_fb, layers > 1);

						// Once we successfully copy we can set this to true until our VRS texture gets cleared or our mode changes.
						p_render_buffers->set_has_valid_vrs_image(true);
					}
				}
			} else if (texture_format == XRInterface::XR_VRS_TEXTURE_FORMAT_FRAGMENT_DENSITY_MAP || texture_format == XRInterface::XR_VRS_TEXTURE_FORMAT_RASTERIZATION_RATE_MAP) {
				// The VRS image we get from our XRInterface is used directly, so our vrs image in our render buffers stays invalid.
				p_render_buffers->set_has_valid_vrs_image(false);
			} else {
				// Unsupported, we don't seem to have an implementation if our source data is `XR_VRS_TEXTURE_FORMAT_FRAGMENT_SHADING_RATE`.
				// Right now there aren't runtimes that provide this.
				WARN_PRINT_ONCE("Unsupported VRS texture format returned by XRInterface");
				p_render_buffers->set_has_valid_vrs_image(false);
			}
		}
#endif // XR_DISABLED

		RD::get_singleton()->draw_command_end_label();
	}
}
