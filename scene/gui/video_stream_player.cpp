/**************************************************************************/
/*  video_stream_player.cpp                                               */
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

#include "video_stream_player.h"

#include "core/config/engine.h"
#include "core/object/callable_mp.h"
#include "core/object/class_db.h"
#include "scene/main/scene_tree.h"
#include "servers/display/accessibility_server.h"

void VideoStreamPlayer::_notification(int p_notification) {
	switch (p_notification) {
		case NOTIFICATION_ACCESSIBILITY_UPDATE: {
			RID ae = get_accessibility_element();
			ERR_FAIL_COND(ae.is_null());

			AccessibilityServer::get_singleton()->update_set_role(ae, AccessibilityServerEnums::AccessibilityRole::ROLE_VIDEO);
		} break;

		case NOTIFICATION_ENTER_TREE: {
			if (video_texture.is_valid() && autoplay && !Engine::get_singleton()->is_editor_hint()) {
				play();
			}
		} break;

		case NOTIFICATION_EXIT_TREE: {
			stop();
		} break;

		case NOTIFICATION_DRAW: {
			if (video_texture.is_null() || video_texture->get_width() == 0) {
				return;
			}

			const Size2 size = expand ? get_size() : texture_size;
			draw_texture_rect(video_texture, Rect2(Point2(), size), false);
		} break;

		case NOTIFICATION_SUSPENDED:
		case NOTIFICATION_PAUSED: {
			if (is_playing() && !is_paused()) {
				paused_from_tree = true;
				video_texture->set_paused(true);
			}
		} break;

		case NOTIFICATION_UNSUSPENDED: {
			if (get_tree()->is_paused()) {
				break;
			}
			[[fallthrough]];
		}

		case NOTIFICATION_UNPAUSED: {
			if (paused_from_tree) {
				paused_from_tree = false;
				if (video_texture.is_valid()) {
					video_texture->set_paused(false);
				}
			}
		} break;
	}
}

void VideoStreamPlayer::texture_changed() {
	if (video_texture.is_null()) {
		texture_size = Size2();
	} else {
		texture_size = video_texture->get_size();
	}

	queue_redraw();

	if (!expand) {
		update_minimum_size();
	}
}

void VideoStreamPlayer::_on_video_texture_finished() {
	emit_signal(SNAME("finished"));
}

Size2 VideoStreamPlayer::get_minimum_size() const {
	return !expand ? texture_size : Size2();
}

void VideoStreamPlayer::set_expand(bool p_expand) {
	if (expand == p_expand) {
		return;
	}

	expand = p_expand;
	queue_redraw();
	update_minimum_size();
}

bool VideoStreamPlayer::has_expand() const {
	return expand;
}

Ref<VideoTexture> VideoStreamPlayer::get_video_texture() const {
	return video_texture;
}

void VideoStreamPlayer::set_stream(const Ref<VideoStream> &p_stream) {
	video_texture->set_stream(p_stream);
	texture_changed();
}

Ref<VideoStream> VideoStreamPlayer::get_stream() const {
	return video_texture.is_valid() ? video_texture->get_stream() : Ref<VideoStream>();
}

void VideoStreamPlayer::play() {
	if (video_texture.is_valid()) {
		video_texture->play();
	}
}

void VideoStreamPlayer::stop() {
	if (video_texture.is_valid()) {
		video_texture->stop();
	}
}

bool VideoStreamPlayer::is_playing() const {
	return video_texture.is_valid() && video_texture->is_playing();
}

void VideoStreamPlayer::set_loop(bool p_loop) {
	if (video_texture.is_valid()) {
		video_texture->set_loop(p_loop);
	}
}

bool VideoStreamPlayer::has_loop() const {
	return video_texture.is_valid() && video_texture->has_loop();
}

void VideoStreamPlayer::set_paused(bool p_paused) {
	if (paused_from_tree && p_paused) {
		paused_from_tree = false;
		return;
	}

	if (!p_paused && !can_process()) {
		paused_from_tree = true;
		return;
	}

	if (video_texture.is_valid()) {
		video_texture->set_paused(p_paused);
	}
}

bool VideoStreamPlayer::is_paused() const {
	return video_texture.is_valid() && video_texture->is_paused();
}

void VideoStreamPlayer::set_volume(float p_volume) {
	if (video_texture.is_valid()) {
		video_texture->set_volume(p_volume);
	}
}

float VideoStreamPlayer::get_volume() const {
	return video_texture.is_valid() ? video_texture->get_volume() : 1.0f;
}

void VideoStreamPlayer::set_volume_db(float p_db) {
	if (video_texture.is_valid()) {
		video_texture->set_volume_db(p_db);
	}
}

float VideoStreamPlayer::get_volume_db() const {
	return video_texture.is_valid() ? video_texture->get_volume_db() : 0.0f;
}

void VideoStreamPlayer::set_speed_scale(float p_speed_scale) {
	if (video_texture.is_valid()) {
		video_texture->set_speed_scale(p_speed_scale);
	}
}

float VideoStreamPlayer::get_speed_scale() const {
	return video_texture.is_valid() ? video_texture->get_speed_scale() : 1.0f;
}

String VideoStreamPlayer::get_stream_name() const {
	return video_texture.is_valid() ? video_texture->get_stream_name() : "<No Stream>";
}

double VideoStreamPlayer::get_stream_length() const {
	return video_texture.is_valid() ? video_texture->get_stream_length() : 0.0;
}

double VideoStreamPlayer::get_stream_position() const {
	return video_texture.is_valid() ? video_texture->get_stream_position() : 0.0;
}

void VideoStreamPlayer::set_stream_position(double p_position) {
	if (video_texture.is_valid()) {
		video_texture->set_stream_position(p_position);
	}
}

void VideoStreamPlayer::set_autoplay(bool p_enable) {
	autoplay = p_enable;
}

bool VideoStreamPlayer::has_autoplay() const {
	return autoplay;
}

void VideoStreamPlayer::set_audio_track(int p_track) {
	if (video_texture.is_valid()) {
		video_texture->set_audio_track(p_track);
	}
}

int VideoStreamPlayer::get_audio_track() const {
	return video_texture.is_valid() ? video_texture->get_audio_track() : 0;
}

void VideoStreamPlayer::set_buffering_msec(int p_msec) {
	if (video_texture.is_valid()) {
		video_texture->set_buffering_msec(p_msec);
	}
}

int VideoStreamPlayer::get_buffering_msec() const {
	return video_texture.is_valid() ? video_texture->get_buffering_msec() : 500;
}

void VideoStreamPlayer::set_bus(const StringName &p_bus) {
	if (video_texture.is_valid()) {
		video_texture->set_bus(p_bus);
	}
}

StringName VideoStreamPlayer::get_bus() const {
	return video_texture.is_valid() ? video_texture->get_bus() : SceneStringName(Master);
}

void VideoStreamPlayer::_bind_methods() {
	ClassDB::bind_method(D_METHOD("set_expand", "enable"), &VideoStreamPlayer::set_expand);
	ClassDB::bind_method(D_METHOD("has_expand"), &VideoStreamPlayer::has_expand);

	ClassDB::bind_method(D_METHOD("get_video_texture"), &VideoStreamPlayer::get_video_texture);

	ClassDB::bind_method(D_METHOD("set_stream", "stream"), &VideoStreamPlayer::set_stream);
	ClassDB::bind_method(D_METHOD("get_stream"), &VideoStreamPlayer::get_stream);

	ClassDB::bind_method(D_METHOD("play"), &VideoStreamPlayer::play);
	ClassDB::bind_method(D_METHOD("stop"), &VideoStreamPlayer::stop);
	ClassDB::bind_method(D_METHOD("is_playing"), &VideoStreamPlayer::is_playing);

	ClassDB::bind_method(D_METHOD("set_loop", "loop"), &VideoStreamPlayer::set_loop);
	ClassDB::bind_method(D_METHOD("has_loop"), &VideoStreamPlayer::has_loop);

	ClassDB::bind_method(D_METHOD("set_paused", "paused"), &VideoStreamPlayer::set_paused);
	ClassDB::bind_method(D_METHOD("is_paused"), &VideoStreamPlayer::is_paused);

	ClassDB::bind_method(D_METHOD("set_volume", "volume"), &VideoStreamPlayer::set_volume);
	ClassDB::bind_method(D_METHOD("get_volume"), &VideoStreamPlayer::get_volume);

	ClassDB::bind_method(D_METHOD("set_volume_db", "db"), &VideoStreamPlayer::set_volume_db);
	ClassDB::bind_method(D_METHOD("get_volume_db"), &VideoStreamPlayer::get_volume_db);

	ClassDB::bind_method(D_METHOD("set_speed_scale", "speed_scale"), &VideoStreamPlayer::set_speed_scale);
	ClassDB::bind_method(D_METHOD("get_speed_scale"), &VideoStreamPlayer::get_speed_scale);

	ClassDB::bind_method(D_METHOD("get_stream_name"), &VideoStreamPlayer::get_stream_name);
	ClassDB::bind_method(D_METHOD("get_stream_length"), &VideoStreamPlayer::get_stream_length);
	ClassDB::bind_method(D_METHOD("get_stream_position"), &VideoStreamPlayer::get_stream_position);
	ClassDB::bind_method(D_METHOD("set_stream_position", "position"), &VideoStreamPlayer::set_stream_position);

	ClassDB::bind_method(D_METHOD("set_autoplay", "enable"), &VideoStreamPlayer::set_autoplay);
	ClassDB::bind_method(D_METHOD("has_autoplay"), &VideoStreamPlayer::has_autoplay);

	ClassDB::bind_method(D_METHOD("set_audio_track", "track"), &VideoStreamPlayer::set_audio_track);
	ClassDB::bind_method(D_METHOD("get_audio_track"), &VideoStreamPlayer::get_audio_track);

	ClassDB::bind_method(D_METHOD("set_buffering_msec", "msec"), &VideoStreamPlayer::set_buffering_msec);
	ClassDB::bind_method(D_METHOD("get_buffering_msec"), &VideoStreamPlayer::get_buffering_msec);

	ClassDB::bind_method(D_METHOD("set_bus", "bus"), &VideoStreamPlayer::set_bus);
	ClassDB::bind_method(D_METHOD("get_bus"), &VideoStreamPlayer::get_bus);

	ADD_SIGNAL(MethodInfo("finished"));

	ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "stream", PROPERTY_HINT_RESOURCE_TYPE, VideoStream::get_class_static()), "set_stream", "get_stream");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "expand"), "set_expand", "has_expand");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "autoplay"), "set_autoplay", "has_autoplay");
	ADD_PROPERTY(PropertyInfo(Variant::INT, "audio_track", PROPERTY_HINT_RANGE, "0,128,1"), "set_audio_track", "get_audio_track");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "volume_db", PROPERTY_HINT_RANGE, "-80,24,0.01,suffix:dB"), "set_volume_db", "get_volume_db");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "volume", PROPERTY_HINT_RANGE, "0,15,0.01,exp", PROPERTY_USAGE_NONE), "set_volume", "get_volume");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "speed_scale", PROPERTY_HINT_RANGE, "0,4,0.001,or_greater"), "set_speed_scale", "get_speed_scale");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "paused"), "set_paused", "is_paused");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "loop"), "set_loop", "has_loop");
	ADD_PROPERTY(PropertyInfo(Variant::INT, "buffering_msec", PROPERTY_HINT_RANGE, "10,1000,suffix:ms"), "set_buffering_msec", "get_buffering_msec");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "stream_position", PROPERTY_HINT_RANGE, "0,1280000,0.1", PROPERTY_USAGE_NONE), "set_stream_position", "get_stream_position");
	ADD_PROPERTY(PropertyInfo(Variant::STRING_NAME, "bus", PROPERTY_HINT_AUDIO_BUS), "set_bus", "get_bus");
}

VideoStreamPlayer::VideoStreamPlayer() {
	video_texture.instantiate();
	video_texture->connect_changed(callable_mp(this, &VideoStreamPlayer::texture_changed));
	video_texture->connect(SNAME("finished"), callable_mp(this, &VideoStreamPlayer::_on_video_texture_finished));
}
