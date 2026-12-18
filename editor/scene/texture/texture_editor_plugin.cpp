/**************************************************************************/
/*  texture_editor_plugin.cpp                                             */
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

#include "texture_editor_plugin.h"

#include "core/io/file_access.h"
#include "core/io/resource_loader.h"
#include "core/object/callable_mp.h"
#include "editor/editor_string_names.h"
#include "editor/scene/texture/color_channel_selector.h"
#include "editor/themes/editor_scale.h"
#include "scene/gui/aspect_ratio_container.h"
#include "scene/gui/button.h"
#include "scene/gui/color_rect.h"
#include "scene/gui/label.h"
#include "scene/gui/spin_box.h"
#include "scene/gui/texture_rect.h"
#include "scene/resources/animated_texture.h"
#include "scene/resources/atlas_texture.h"
#include "scene/resources/compressed_texture.h"
#include "scene/resources/dpi_texture.h"
#include "scene/resources/gradient_texture.h"
#include "scene/resources/image_texture.h"
#include "scene/resources/material.h"
#include "scene/resources/portable_compressed_texture.h"
#include "scene/resources/streamed_texture.h"
#include "scene/resources/texture_rd.h"
#include "servers/rendering/rendering_device.h"

constexpr const char *texture_2d_shader_code = R"(
shader_type canvas_item;
render_mode blend_mix;

instance uniform vec4 u_channel_factors = vec4(1.0);
instance uniform float lod = 0.0;

vec4 filter_preview_colors(vec4 input_color, vec4 factors) {
	// Filter RGB.
	vec4 output_color = input_color * vec4(factors.rgb, input_color.a);

	// Remove transparency when alpha is not enabled.
	output_color.a = mix(1.0, output_color.a, factors.a);

	// Switch to opaque grayscale when visualizing only one channel.
	float csum = factors.r + factors.g + factors.b + factors.a;
	float single = clamp(2.0 - csum, 0.0, 1.0);
	for (int i = 0; i < 4; i++) {
		float c = input_color[i];
		output_color = mix(output_color, vec4(c, c, c, 1.0), factors[i] * single);
	}

	return output_color;
}

void fragment() {
	COLOR = filter_preview_colors(textureLod(TEXTURE, UV, lod), u_channel_factors);
}
)";

void TexturePreview::init_shaders() {
	texture_material.instantiate();

	Ref<Shader> texture_shader;
	texture_shader.instantiate();
	texture_shader->set_code(texture_2d_shader_code);

	texture_material->set_shader(texture_shader);
}

void TexturePreview::finish_shaders() {
	texture_material.unref();
}

TextureRect *TexturePreview::get_texture_display() {
	return texture_display;
}

void TexturePreview::_notification(int p_what) {
	switch (p_what) {
		case NOTIFICATION_THEME_CHANGED: {
			if (!is_inside_tree()) {
				// TODO: This is a workaround because `NOTIFICATION_THEME_CHANGED`
				// is getting called for some reason when the `TexturePreview` is
				// getting destroyed, which causes `get_theme_font()` to return `nullptr`.
				// See https://github.com/godotengine/godot/issues/50743.
				break;
			}

			if (filename_label) {
				Ref<Font> filename_label_font = get_theme_font(SNAME("main"), EditorStringName(EditorFonts));
				filename_label->add_theme_font_override(SceneStringName(font), filename_label_font);
				filename_label->add_theme_font_size_override(SceneStringName(font_size), 18 * EDSCALE);
				filename_label->add_theme_constant_override("outline_size", 8 * EDSCALE);
			}

			if (metadata_label) {
				Ref<Font> metadata_label_font = get_theme_font(SNAME("expression"), EditorStringName(EditorFonts));
				metadata_label->add_theme_font_override(SceneStringName(font), metadata_label_font);
			}

			if (metadata_toggle) {
				metadata_toggle->set_button_icon(get_editor_theme_icon(SNAME("Info")));
			}

			bg_rect->set_color(get_theme_color(SNAME("dark_color_2"), EditorStringName(Editor)));
			checkerboard->set_texture(get_editor_theme_icon(SNAME("Checkerboard")));
			theme_cache.outline_color = get_theme_color(SNAME("extra_border_color_1"), EditorStringName(Editor));
		} break;
	}
}

void TexturePreview::_draw_outline() {
	const float outline_width = Math::round(EDSCALE);
	const Rect2 outline_rect = Rect2(Vector2(), outline_overlay->get_size()).grow(outline_width * 0.5);
	outline_overlay->draw_rect(outline_rect, theme_cache.outline_color, false, outline_width);
}

void TexturePreview::_update_texture_display_ratio() {
	if (texture_display->get_texture().is_valid()) {
		centering_container->set_ratio(texture_display->get_texture()->get_size().aspect());
	}
}

static Image::Format get_texture_2d_format(const Ref<Texture2D> &p_texture) {
#ifdef RD_ENABLED
	const Ref<Texture2DRD> rd_texture = p_texture;
	if (rd_texture.is_valid() && RD::get_singleton() && RD::get_singleton()->texture_is_valid(rd_texture->get_texture_rd_rid())) {
		return rd_texture->get_image()->get_format();
	}
#endif

	return p_texture->get_format();
}

static int get_texture_mipmaps_count(const Ref<Texture2D> &p_texture) {
	ERR_FAIL_COND_V(p_texture.is_null(), -1);

	// We are having to download the image only to get its mipmaps count. It would be nice if we didn't have to.
	Ref<Image> image;
	Ref<AtlasTexture> at = p_texture;
#ifdef RD_ENABLED
	Ref<Texture2DRD> rd_texture = p_texture;
#endif

	if (at.is_valid()) {
		// The AtlasTexture tries to obtain the region from the atlas as an image,
		// which will fail if it is a compressed format.
		Ref<Texture2D> atlas = at->get_atlas();
		if (atlas.is_valid()) {
			image = atlas->get_image();
		}
	} else {
#ifdef RD_ENABLED
		if (rd_texture.is_valid()) {
			if (RD::get_singleton() && RD::get_singleton()->texture_is_valid(rd_texture->get_texture_rd_rid())) {
				return -1;
			}
			image = p_texture->get_image();
		} else {
			image = p_texture->get_image();
		}
#else
		image = p_texture->get_image();
#endif
	}

	if (image.is_valid()) {
		return image->get_mipmap_count();
	}
	return -1;
}

void TexturePreview::_update_filename_label_text() {
	const Ref<Texture2D> texture = texture_display->get_texture();
	ERR_FAIL_COND(texture.is_null());

	filename_label->set_tooltip_text(texture->get_path());
	if (texture->get_path().is_empty()) {
		filename_label->set_auto_translate_mode(AUTO_TRANSLATE_MODE_ALWAYS);
		filename_label->set_text(TTRC("(Unsaved)"));
	} else {
		filename_label->set_auto_translate_mode(AUTO_TRANSLATE_MODE_DISABLED);
		filename_label->set_text(texture->get_path().get_file());
	}
}

void TexturePreview::_update_metadata_label_text() {
	const Ref<Texture2D> texture = texture_display->get_texture();
	ERR_FAIL_COND(texture.is_null());

	Image::Format format;
	int mipmaps;

	Ref<Image> image = texture->get_image();
	if (image.is_valid()) {
		format = image->get_format();
		mipmaps = image->get_mipmap_count();
	} else {
		format = get_texture_2d_format(texture.ptr());
		mipmaps = get_texture_mipmaps_count(texture);
	}

	const String format_name = format != Image::FORMAT_MAX ? Image::get_format_name(format) : texture->get_class();

	const Vector2i resolution = texture->get_size();

	// Determine export file size. Uses the imported resource path (e.g., .ctex) rather than the source file, as this reflects the size that ends up in the exported PCK.
	String export_size_text;
	const String res_path = texture->get_path();
	if (!res_path.is_empty() && !texture->is_built_in()) {
		const String imported_path = ResourceLoader::import_remap(res_path);
		if (!imported_path.is_empty() && FileAccess::exists(imported_path)) {
			const uint64_t export_size = FileAccess::get_size(imported_path);
			export_size_text = "\n" + vformat(TTR("Export Size: %s"), String::humanize_size(export_size));
		}
	}

	if (format != Image::FORMAT_MAX) {
		// Avoid signed integer overflow that could occur with huge texture sizes by casting everything to uint64_t.
		uint64_t memory = uint64_t(resolution.x) * uint64_t(resolution.y) * uint64_t(Image::get_format_pixel_size(format));
		// Handle VRAM-compressed formats.
		memory = Image::get_format_pixels_shifted(format, memory);

		float mipmaps_multiplier = 1.0;
		float mipmap_increase = 0.25;
		for (int i = 0; i < mipmaps; i++) {
			// Each mip adds 25% memory usage of the previous one.
			// With a complete mipmap chain, memory usage increases by ~33%.
			mipmaps_multiplier += mipmap_increase;
			mipmap_increase *= 0.25;
		}
		memory *= mipmaps_multiplier;

		if (mipmaps >= 1) {
			metadata_label->set_text(
					vformat(String::utf8("%d×%d %s\n") + TTR("%s Mipmaps") + "\n" + TTR("Memory: %s"),
							texture->get_width(),
							texture->get_height(),
							format_name,
							mipmaps,
							String::humanize_size(memory)) +
					export_size_text);
		} else {
			// "No Mipmaps" is easier to distinguish than "0 Mipmaps",
			// especially since 0, 6, and 8 look quite close with the default code font.
			metadata_label->set_text(
					vformat(String::utf8("%d×%d %s\n") + TTR("No Mipmaps") + "\n" + TTR("Memory: %s"),
							texture->get_width(),
							texture->get_height(),
							format_name,
							String::humanize_size(memory)) +
					export_size_text);
		}
	} else {
		metadata_label->set_text(
				vformat(String::utf8("%d×%d %s"),
						texture->get_width(),
						texture->get_height(),
						format_name) +
				export_size_text);
	}
}

void TexturePreview::_toggle_metadata_label() {
	metadata_label->set_visible(!metadata_label->is_visible());
	metadata_toggle->set_modulate(Color(1, 1, 1, metadata_label->is_visible() ? 0.8 : 0.4));
}

void TexturePreview::on_selected_channels_changed() {
	texture_display->set_instance_shader_parameter("u_channel_factors", channel_selector->get_selected_channel_factors());
}

void TexturePreview::on_selected_mipmap_changed(double p_value) {
	texture_display->set_instance_shader_parameter("lod", mipmap_spinbox->get_value());
}

TexturePreview::TexturePreview(Ref<Texture2D> p_texture, bool p_show_metadata) {
	const float outline_width = Math::round(EDSCALE);

	set_custom_minimum_size(Size2(0.0, 256 * EDSCALE) + Size2(outline_width, outline_width) * 2);

	bg_rect = memnew(ColorRect);
	add_child(bg_rect);

	margin_container = memnew(MarginContainer);
	margin_container->add_theme_constant_override("margin_right", outline_width);
	margin_container->add_theme_constant_override("margin_top", outline_width);
	margin_container->add_theme_constant_override("margin_left", outline_width);
	margin_container->add_theme_constant_override("margin_bottom", outline_width);
	add_child(margin_container);

	centering_container = memnew(AspectRatioContainer);
	margin_container->add_child(centering_container);

	checkerboard = memnew(TextureRect);
	checkerboard->set_expand_mode(TextureRect::EXPAND_IGNORE_SIZE);
	checkerboard->set_stretch_mode(TextureRect::STRETCH_TILE);
	checkerboard->set_texture_repeat(CanvasItem::TEXTURE_REPEAT_ENABLED);
	centering_container->add_child(checkerboard);

	texture_display = memnew(TextureRect);
	texture_display->set_texture_filter(TEXTURE_FILTER_NEAREST_WITH_MIPMAPS);
	texture_display->set_texture(p_texture);
	texture_display->set_expand_mode(TextureRect::EXPAND_IGNORE_SIZE);
	texture_display->set_material(texture_material);
	texture_display->set_instance_shader_parameter("u_channel_factors", Vector4(1, 1, 1, 1));
	centering_container->add_child(texture_display);

	// Creating a separate control so it is not affected by the filtering shader.
	outline_overlay = memnew(Control);
	outline_overlay->set_mouse_filter(MOUSE_FILTER_IGNORE);
	centering_container->add_child(outline_overlay);

	outline_overlay->connect(SceneStringName(draw), callable_mp(this, &TexturePreview::_draw_outline));

	if (p_texture.is_valid()) {
		_update_texture_display_ratio();
		p_texture->connect_changed(callable_mp(this, &TexturePreview::_update_texture_display_ratio));
	}

	// Null can be passed by `Camera3DPreview` (which immediately after sets a texture anyways).
	const Image::Format format = p_texture.is_valid() ? get_texture_2d_format(p_texture.ptr()) : Image::FORMAT_MAX;
	const uint32_t components_mask = format != Image::FORMAT_MAX ? Image::get_format_component_mask(format) : 0xf;

	// Setup Mipmap selector.
	const int mipmaps = get_texture_mipmaps_count(p_texture);
	if (mipmaps > 0) {
		mipmap_spinbox = memnew(SpinBox);
		mipmap_spinbox->set_tooltip_text(TTRC("Mipmap level index selector."));
		mipmap_spinbox->set_max(mipmaps);
		mipmap_spinbox->set_modulate(Color(1, 1, 1, 0.8));
		mipmap_spinbox->set_h_grow_direction(GROW_DIRECTION_BEGIN);
		mipmap_spinbox->set_h_size_flags(Control::SIZE_SHRINK_END);
		mipmap_spinbox->set_v_size_flags(Control::SIZE_SHRINK_BEGIN);
		mipmap_spinbox->set_anchors_preset(Control::PRESET_TOP_RIGHT);
		mipmap_spinbox->connect(SceneStringName(value_changed), callable_mp(this, &TexturePreview::on_selected_mipmap_changed));
		add_child(mipmap_spinbox);
	}

	// Add color channel selector at the bottom left if more than 1 channel is available.
	if (p_show_metadata && !Math::is_power_of_2(components_mask)) {
		channel_selector = memnew(ColorChannelSelector);
		channel_selector->connect("selected_channels_changed", callable_mp(this, &TexturePreview::on_selected_channels_changed));
		channel_selector->set_h_size_flags(Control::SIZE_SHRINK_BEGIN);
		channel_selector->set_v_size_flags(Control::SIZE_SHRINK_BEGIN);
		channel_selector->set_available_channels_mask(components_mask);
		add_child(channel_selector);
	}

	HBoxContainer *footer = memnew(HBoxContainer);
	footer->set_v_size_flags(SIZE_SHRINK_END);
	add_child(footer);

	VBoxContainer *info_container = memnew(VBoxContainer);
	info_container->set_h_size_flags(SIZE_EXPAND_FILL);
	info_container->set_v_size_flags(SIZE_SHRINK_END);
	info_container->add_theme_constant_override(SNAME("separation"), 0);
	footer->add_child(info_container);

	if (p_show_metadata) {
		metadata_label = memnew(Label);
		metadata_label->set_focus_mode(FOCUS_ACCESSIBILITY);

		if (p_texture.is_valid()) {
			_update_metadata_label_text();
			p_texture->connect_changed(callable_mp(this, &TexturePreview::_update_metadata_label_text));
		}

		// It's okay that these colors are static since the grid color is static too.
		metadata_label->add_theme_color_override(SceneStringName(font_color), Color(1, 1, 1));
		metadata_label->add_theme_color_override("font_shadow_color", Color(0, 0, 0));

		metadata_label->add_theme_font_size_override(SceneStringName(font_size), 14 * EDSCALE);
		metadata_label->add_theme_color_override("font_outline_color", Color(0, 0, 0));
		metadata_label->add_theme_constant_override("outline_size", 8 * EDSCALE);

		metadata_label->set_h_size_flags(Control::SIZE_SHRINK_END);
		metadata_label->set_horizontal_alignment(HorizontalAlignment::HORIZONTAL_ALIGNMENT_RIGHT);

		info_container->add_child(metadata_label);

		metadata_toggle = memnew(Button);
		metadata_toggle->set_flat(true);
		metadata_toggle->set_tooltip_text(TTRC("Toggle metadata overlay."));
		metadata_toggle->set_theme_type_variation("PreviewLightButton");
		metadata_toggle->set_modulate(Color(1, 1, 1, 0.8));
		metadata_toggle->set_v_size_flags(Control::SIZE_SHRINK_END);
		metadata_toggle->connect(SceneStringName(pressed), callable_mp(this, &TexturePreview::_toggle_metadata_label));
		footer->add_child(metadata_toggle);
		footer->move_child(metadata_toggle, 0);
	}

	if (p_texture.is_valid()) {
		filename_label = memnew(Label);
		filename_label->set_h_size_flags(SIZE_EXPAND_FILL);
		filename_label->set_mouse_filter(MOUSE_FILTER_PASS);
		filename_label->set_text_overrun_behavior(TextServer::OVERRUN_TRIM_ELLIPSIS_FORCE);
		filename_label->set_horizontal_alignment(HorizontalAlignment::HORIZONTAL_ALIGNMENT_RIGHT);

		// It's okay that these colors are static since the grid color is static too.
		filename_label->add_theme_color_override(SceneStringName(font_color), Color(1, 1, 1));
		filename_label->add_theme_color_override("font_shadow_color", Color(0, 0, 0));
		filename_label->add_theme_color_override("font_outline_color", Color(0, 0, 0));

		info_container->add_child(filename_label);

		_update_filename_label_text();
		p_texture->connect_changed(callable_mp(this, &TexturePreview::_update_filename_label_text));
	}
}

bool EditorInspectorPluginTexture::can_handle(Object *p_object) {
	if (Object::cast_to<GradientTexture1D>(p_object) || Object::cast_to<GradientTexture2D>(p_object)) {
		return false;
	}

	if (Object::cast_to<Image>(p_object) != nullptr ||
			Object::cast_to<ImageTexture>(p_object) != nullptr ||
			Object::cast_to<AtlasTexture>(p_object) != nullptr ||
			Object::cast_to<CompressedTexture2D>(p_object) != nullptr ||
			Object::cast_to<PortableCompressedTexture2D>(p_object) != nullptr ||
			Object::cast_to<AnimatedTexture>(p_object) != nullptr ||
			Object::cast_to<DPITexture>(p_object) != nullptr ||
			Object::cast_to<StreamedTexture2D>(p_object) != nullptr) {
		return true;
	}

#ifdef RD_ENABLED
	if (Object::cast_to<Texture2DRD>(p_object) != nullptr) {
		return true;
	}
#endif

	Ref<Texture2D> texture_2d(Object::cast_to<Texture2D>(p_object));
	if (texture_2d.is_valid()) {
		this_image = texture_2d->get_image();
		return this_image.is_valid();
	}
	return false;
}

void EditorInspectorPluginTexture::parse_begin(Object *p_object) {
	Ref<Texture> texture(Object::cast_to<Texture>(p_object));
	if (texture.is_valid()) {
		// Load the full-resolution image for streamed textures.
		const Ref<StreamedTexture2D> streamed_texture(texture);
		if (streamed_texture.is_valid()) {
			const Ref<Image> image = streamed_texture->get_image();
			if (image.is_valid()) {
				texture = ImageTexture::create_from_image(image);
			}
		}
	} else {
		// Not a texture, try to load as an image.
		Ref<Image> image(Object::cast_to<Image>(p_object));
		texture = ImageTexture::create_from_image(image);

		ERR_FAIL_COND_MSG(texture.is_null(), "Failed to create the texture from an invalid image.");
	}

	add_custom_control(memnew(TexturePreview(texture, true)));
}

TextureEditorPlugin::TextureEditorPlugin() {
	Ref<EditorInspectorPluginTexture> plugin;
	plugin.instantiate();
	add_inspector_plugin(plugin);
}
