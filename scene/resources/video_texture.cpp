/**************************************************************************/
/*  video_texture.cpp                                                     */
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

#include "video_texture.h"

#include "core/config/engine.h"
#include "core/math/math_funcs.h"
#include "core/object/callable_mp.h"
#include "core/object/class_db.h"
#include "core/object/message_queue.h"
#include "core/os/os.h"
#include "scene/scene_string_names.h"
#include "servers/audio/audio_server.h"
#include "servers/rendering/rendering_server.h"

bool VideoTexture::mix(AudioFrame *p_buffer, int p_frames) {
	// Give the resampler a little time to accumulate data after pausing.
	if (p_frames <= resampler.get_num_of_ready_frames() || wait_resampler_limit <= wait_resampler) {
		wait_resampler = 0;
		return resampler.mix(p_buffer, p_frames);
	}

	wait_resampler++;
	return false;
}

int VideoTexture::_audio_mix_callback(void *p_udata, const float *p_data, int p_frames) {
	ERR_FAIL_NULL_V(p_udata, 0);
	ERR_FAIL_NULL_V(p_data, 0);

	VideoTexture *video_texture = static_cast<VideoTexture *>(p_udata);

	int todo = MIN(video_texture->resampler.get_writer_space(), p_frames);

	float *write_buffer = video_texture->resampler.get_write_buffer();
	int channels = video_texture->resampler.get_channel_count();

	for (int i = 0; i < todo * channels; i++) {
		write_buffer[i] = p_data[i];
	}

	video_texture->resampler.write(todo);
	return todo;
}

void VideoTexture::_mix_audios(void *p_self) {
	ERR_FAIL_NULL(p_self);
	static_cast<VideoTexture *>(p_self)->_mix_audio();
}

void VideoTexture::_mix_audio() {
	if (playback.is_null() || !playback->is_playing() || playback->is_paused()) {
		return;
	}

	AudioFrame *buffer = mix_buffer.ptrw();
	const int buffer_size = mix_buffer.size();

	if (!mix(buffer, buffer_size)) {
		return;
	}

	const AudioFrame volume_frame(volume, volume);
	const int channel_count = AudioServer::get_singleton()->get_channel_count();

	if (channel_count == 1) {
		AudioFrame *target = AudioServer::get_singleton()->thread_get_channel_mix_buffer(bus_index, 0);
		ERR_FAIL_NULL(target);

		for (int i = 0; i < buffer_size; i++) {
			target[i] += buffer[i] * volume_frame;
		}
	} else {
		AudioFrame *targets[4];

		for (int channel = 0; channel < channel_count; channel++) {
			targets[channel] = AudioServer::get_singleton()->thread_get_channel_mix_buffer(bus_index, channel);
			ERR_FAIL_NULL(targets[channel]);
		}

		for (int i = 0; i < buffer_size; i++) {
			const AudioFrame frame = buffer[i] * volume_frame;

			for (int channel = 0; channel < channel_count; channel++) {
				targets[channel][i] += frame;
			}
		}
	}
}

void VideoTexture::_finish_non_thread_safe_setup() {
	RenderingServer *rs = RenderingServer::get_singleton();
	ERR_FAIL_NULL(rs);

	if (!rs->is_connected("frame_pre_draw", callable_mp(this, &VideoTexture::_update_proxy))) {
		rs->connect("frame_pre_draw", callable_mp(this, &VideoTexture::_update_proxy));
	}
}

void VideoTexture::_set_processing(bool p_processing) {
	if (processing == p_processing) {
		return;
	}

	processing = p_processing;
	prev_ticks = 0;
}

void VideoTexture::_update() {
	if (playback.is_null() || !playback->is_playing() || playback->is_paused()) {
		return;
	}

	const uint64_t ticks = OS::get_singleton()->get_ticks_usec();
	double delta = 0.0;

	if (prev_ticks != 0) {
		delta = double(ticks - prev_ticks) / 1000000.0;
	}
	prev_ticks = ticks;

	if (first_frame) {
		delta = 0.0;
		first_frame = false;
	}

	bus_index = AudioServer::get_singleton()->thread_find_bus_index(bus);

	resampler.set_playback_speed(Engine::get_singleton()->get_effective_time_scale() * speed_scale);

	playback->update(delta * speed_scale);

	if (!playback->is_playing()) {
		resampler.flush();

		if (loop) {
			playback->play();
			playback->set_paused(paused);
			first_frame = true;
			prev_ticks = 0;
		} else {
			_set_processing(false);

			if (audio_callback_registered) {
				AudioServer::get_singleton()->set_mix_callback_state(_mix_audios, this, false);
			}

			emit_signal(SNAME("finished"));
		}
	}
}

void VideoTexture::_update_proxy() {
	if (!processing) {
		return;
	}

	_update();

	if (proxy.is_valid() && texture.is_valid() && texture->get_rid().is_valid()) {
		RenderingServer::get_singleton()->texture_proxy_update(proxy, texture->get_rid());
	}
}

void VideoTexture::texture_changed(const Ref<Texture2D> &p_texture) {
	// Ignore notifications from an old decoder texture.
	if (p_texture != texture) {
		return;
	}

	if (proxy.is_valid() && texture.is_valid() && texture->get_rid().is_valid()) {
		RenderingServer::get_singleton()->texture_proxy_update(proxy, texture->get_rid());
	}

	emit_changed();
}

void VideoTexture::set_stream(const Ref<VideoStream> &p_stream) {
	stop();

	if (stream.is_valid()) {
		stream->disconnect_changed(callable_mp(this, &VideoTexture::set_stream));
	}

	if (texture.is_valid()) {
		texture->disconnect_changed(callable_mp(this, &VideoTexture::texture_changed).bind(texture));
	}

	AudioServer::get_singleton()->lock();

	mix_buffer.resize(AudioServer::get_singleton()->thread_get_mix_buffer_size());

	stream = p_stream;

	if (stream.is_valid()) {
		stream->set_audio_track(audio_track);
		playback = stream->instantiate_playback();
	} else {
		playback.unref();
	}

	AudioServer::get_singleton()->unlock();

	if (stream.is_valid()) {
		stream->connect_changed(callable_mp(this, &VideoTexture::set_stream).bind(stream));
	}

	texture.unref();

	if (playback.is_valid()) {
		playback->set_paused(paused);
		texture = playback->get_texture();

		if (texture.is_valid()) {
			texture->connect_changed(callable_mp(this, &VideoTexture::texture_changed).bind(texture));
		}

		const int channels = playback->get_channels();

		AudioServer::get_singleton()->lock();

		if (channels > 0) {
			resampler.setup(channels, playback->get_mix_rate(), AudioServer::get_singleton()->get_mix_rate(), buffering_ms, 0);
		} else {
			resampler.clear();
		}

		AudioServer::get_singleton()->unlock();

		if (channels > 0) {
			playback->set_mix_callback(_audio_mix_callback, this);
		}
	} else {
		AudioServer::get_singleton()->lock();
		resampler.clear();
		AudioServer::get_singleton()->unlock();
	}

	first_frame = false;
	prev_ticks = 0;
	wait_resampler = 0;

	if (proxy.is_valid()) {
		RID texture_rid = texture.is_valid() ? texture->get_rid() : proxy_ph;
		RenderingServer::get_singleton()->texture_proxy_update(proxy, texture_rid);
	}

	emit_changed();
}

Ref<VideoStream> VideoTexture::get_stream() const {
	return stream;
}

void VideoTexture::play() {
	if (playback.is_null()) {
		return;
	}

	if (!audio_callback_registered) {
		AudioServer::get_singleton()->add_mix_callback(_mix_audios, this);
		audio_callback_registered = true;
	}

	playback->play();
	playback->set_paused(paused);

	AudioServer::get_singleton()->set_mix_callback_state(_mix_audios, this, !paused);

	first_frame = true;
	_set_processing(!paused);
}

void VideoTexture::stop() {
	if (playback.is_valid()) {
		playback->stop();
	}

	if (audio_callback_registered) {
		AudioServer::get_singleton()->set_mix_callback_state(_mix_audios, this, false);
		AudioServer::get_singleton()->remove_mix_callback(_mix_audios, this);
		audio_callback_registered = false;
	}

	_set_processing(false);
	first_frame = false;
	resampler.flush();
}

bool VideoTexture::is_playing() const {
	return playback.is_valid() && playback->is_playing();
}

void VideoTexture::set_paused(bool p_paused) {
	if (paused == p_paused) {
		return;
	}

	paused = p_paused;

	if (playback.is_valid()) {
		playback->set_paused(paused);
	}

	if (audio_callback_registered) {
		AudioServer::get_singleton()->set_mix_callback_state(_mix_audios, this, !paused && is_playing());
	}

	_set_processing(!paused && is_playing());
}

bool VideoTexture::is_paused() const {
	return paused;
}

void VideoTexture::set_loop(bool p_loop) {
	loop = p_loop;
}

bool VideoTexture::has_loop() const {
	return loop;
}

void VideoTexture::set_volume(float p_volume) {
	volume = p_volume;
}

float VideoTexture::get_volume() const {
	return volume;
}

void VideoTexture::set_volume_db(float p_db) {
	set_volume(p_db < -79.0f ? 0.0f : Math::db_to_linear(p_db));
}

float VideoTexture::get_volume_db() const {
	return volume == 0.0f ? -80.0f : Math::linear_to_db(volume);
}

void VideoTexture::set_speed_scale(float p_speed_scale) {
	ERR_FAIL_COND(p_speed_scale < 0.0f);
	speed_scale = p_speed_scale;
}

float VideoTexture::get_speed_scale() const {
	return speed_scale;
}

void VideoTexture::set_audio_track(int p_track) {
	audio_track = p_track;

	if (stream.is_valid()) {
		stream->set_audio_track(audio_track);
	}

	if (playback.is_valid()) {
		playback->set_audio_track(audio_track);
	}
}

int VideoTexture::get_audio_track() const {
	return audio_track;
}

void VideoTexture::set_buffering_msec(int p_msec) {
	buffering_ms = p_msec;

	// The current resampler must be reconfigured for the new buffer duration.
	if (playback.is_valid()) {
		const int channels = playback->get_channels();

		AudioServer::get_singleton()->lock();

		if (channels > 0) {
			resampler.setup(channels, playback->get_mix_rate(), AudioServer::get_singleton()->get_mix_rate(), buffering_ms, 0);
		} else {
			resampler.clear();
		}

		AudioServer::get_singleton()->unlock();
	}
}

int VideoTexture::get_buffering_msec() const {
	return buffering_ms;
}

void VideoTexture::set_bus(const StringName &p_bus) {
	AudioServer::get_singleton()->lock();
	bus = p_bus;
	AudioServer::get_singleton()->unlock();
}

StringName VideoTexture::get_bus() const {
	AudioServer *audio_server = AudioServer::get_singleton();

	for (int i = 0; i < audio_server->get_bus_count(); i++) {
		if (audio_server->get_bus_name(i) == bus) {
			return bus;
		}
	}

	return SceneStringName(Master);
}

String VideoTexture::get_stream_name() const {
	return stream.is_valid() ? stream->get_name() : "<No Stream>";
}

double VideoTexture::get_stream_length() const {
	return playback.is_valid() ? playback->get_length() : 0.0;
}

double VideoTexture::get_stream_position() const {
	return playback.is_valid() ? playback->get_playback_position() : 0.0;
}

void VideoTexture::set_stream_position(double p_position) {
	if (playback.is_valid()) {
		resampler.flush();
		playback->seek(p_position);
		first_frame = true;
		prev_ticks = 0;
	}
}

int VideoTexture::get_width() const {
	return texture.is_valid() ? texture->get_width() : 1;
}

int VideoTexture::get_height() const {
	return texture.is_valid() ? texture->get_height() : 1;
}

RID VideoTexture::get_rid() const {
	return proxy;
}

bool VideoTexture::has_alpha() const {
	return texture.is_valid() && texture->has_alpha();
}

Ref<Image> VideoTexture::get_image() const {
	return texture.is_valid() ? texture->get_image() : Ref<Image>();
}

bool VideoTexture::is_pixel_opaque(int p_x, int p_y) const {
	return texture.is_valid() ? texture->is_pixel_opaque(p_x, p_y) : true;
}

void VideoTexture::_bind_methods() {
	ClassDB::bind_method(D_METHOD("set_stream", "stream"), &VideoTexture::set_stream);
	ClassDB::bind_method(D_METHOD("get_stream"), &VideoTexture::get_stream);

	ClassDB::bind_method(D_METHOD("play"), &VideoTexture::play);
	ClassDB::bind_method(D_METHOD("stop"), &VideoTexture::stop);
	ClassDB::bind_method(D_METHOD("is_playing"), &VideoTexture::is_playing);

	ClassDB::bind_method(D_METHOD("set_paused", "paused"), &VideoTexture::set_paused);
	ClassDB::bind_method(D_METHOD("is_paused"), &VideoTexture::is_paused);

	ClassDB::bind_method(D_METHOD("set_loop", "loop"), &VideoTexture::set_loop);
	ClassDB::bind_method(D_METHOD("has_loop"), &VideoTexture::has_loop);

	ClassDB::bind_method(D_METHOD("set_volume", "volume"), &VideoTexture::set_volume);
	ClassDB::bind_method(D_METHOD("get_volume"), &VideoTexture::get_volume);
	ClassDB::bind_method(D_METHOD("set_volume_db", "db"), &VideoTexture::set_volume_db);
	ClassDB::bind_method(D_METHOD("get_volume_db"), &VideoTexture::get_volume_db);

	ClassDB::bind_method(D_METHOD("set_speed_scale", "speed_scale"), &VideoTexture::set_speed_scale);
	ClassDB::bind_method(D_METHOD("get_speed_scale"), &VideoTexture::get_speed_scale);

	ClassDB::bind_method(D_METHOD("set_audio_track", "track"), &VideoTexture::set_audio_track);
	ClassDB::bind_method(D_METHOD("get_audio_track"), &VideoTexture::get_audio_track);

	ClassDB::bind_method(D_METHOD("set_buffering_msec", "msec"), &VideoTexture::set_buffering_msec);
	ClassDB::bind_method(D_METHOD("get_buffering_msec"), &VideoTexture::get_buffering_msec);

	ClassDB::bind_method(D_METHOD("set_bus", "bus"), &VideoTexture::set_bus);
	ClassDB::bind_method(D_METHOD("get_bus"), &VideoTexture::get_bus);

	ClassDB::bind_method(D_METHOD("get_stream_name"), &VideoTexture::get_stream_name);
	ClassDB::bind_method(D_METHOD("get_stream_length"), &VideoTexture::get_stream_length);
	ClassDB::bind_method(D_METHOD("get_stream_position"), &VideoTexture::get_stream_position);
	ClassDB::bind_method(D_METHOD("set_stream_position", "position"), &VideoTexture::set_stream_position);

	ADD_SIGNAL(MethodInfo("finished"));

	ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "stream", PROPERTY_HINT_RESOURCE_TYPE, VideoStream::get_class_static()), "set_stream", "get_stream");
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

VideoTexture::VideoTexture() {
	RenderingServer *rs = RenderingServer::get_singleton();

	if (rs) {
		proxy_ph = rs->texture_2d_placeholder_create();
		proxy = rs->texture_proxy_create(proxy_ph);
		rs->texture_set_force_redraw_if_visible(proxy, true);

		// Connect after construction is complete.
		MessageQueue::get_main_singleton()->push_callable(callable_mp(this, &VideoTexture::_finish_non_thread_safe_setup));
	}
}

VideoTexture::~VideoTexture() {
	stop();

	if (stream.is_valid()) {
		stream->disconnect_changed(callable_mp(this, &VideoTexture::set_stream));
	}

	if (texture.is_valid()) {
		texture->disconnect_changed(callable_mp(this, &VideoTexture::texture_changed).bind(texture));
	}

	RenderingServer *rs = RenderingServer::get_singleton();

	if (rs) {
		Callable update_callable = callable_mp(this, &VideoTexture::_update_proxy);

		if (rs->is_connected("frame_pre_draw", update_callable)) {
			rs->disconnect("frame_pre_draw", update_callable);
		}

		if (proxy.is_valid()) {
			rs->free_rid(proxy);
		}

		if (proxy_ph.is_valid()) {
			rs->free_rid(proxy_ph);
		}
	}

	resampler.clear();
}
