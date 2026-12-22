/**************************************************************************/
/*  audio_server.h                                                        */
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

#include "core/templates/safe_list.h"
#include "core/variant/variant.h"
#include "servers/audio/audio_bus_layout.h"
#include "servers/audio/audio_effect.h"
#include "servers/audio/audio_filter_sw.h"
#include "servers/audio/audio_frame.h"
#include "servers/audio/audio_server_constants.h"
#include "servers/audio/audio_server_enums.h"
#include "servers/audio/audio_server_types.h" // IWYU pragma: keep. Included to have a dedicated file to move stuff over.

class AudioSample;
class AudioStream;
class AudioStreamPlayback;
class AudioSamplePlayback;
class AudioBusLayout;

class AudioServer : public Object {
	GDCLASS(AudioServer, Object);

	static AudioServer *singleton;

public:
	static AudioServer *get_singleton();

	typedef void (*AudioCallback)(void *p_userdata);

public:
	virtual void _driver_process(int p_frames, int32_t *p_buffer) = 0;

protected:
	static void _bind_methods();

public:
	_FORCE_INLINE_ int get_channel_count() const {
		switch (get_speaker_mode()) {
			case AuSE::SPEAKER_MODE_STEREO:
				return 1;
			case AuSE::SPEAKER_SURROUND_31:
				return 2;
			case AuSE::SPEAKER_SURROUND_51:
				return 3;
			case AuSE::SPEAKER_SURROUND_71:
				return 4;
		}
		ERR_FAIL_V(1);
	}

	// Do not use from outside audio thread.
	virtual bool thread_has_channel_mix_buffer(int p_bus, int p_buffer) const = 0;
	virtual AudioFrame *thread_get_channel_mix_buffer(int p_bus, int p_buffer) = 0;
	virtual int thread_get_mix_buffer_size() const = 0;
	virtual int thread_find_bus_index(const StringName &p_name) = 0;

#ifdef DEBUG_ENABLED
	virtual void set_debug_mute(bool p_mute) = 0;
	virtual bool get_debug_mute() const = 0;
#endif // DEBUG_ENABLED

	virtual void set_bus_count(int p_count) = 0;
	virtual int get_bus_count() const = 0;

	virtual void remove_bus(int p_index) = 0;
	virtual void add_bus(int p_at_pos = -1) = 0;

	virtual void move_bus(int p_bus, int p_to_pos) = 0;

	virtual void set_bus_name(int p_bus, const String &p_name) = 0;
	virtual String get_bus_name(int p_bus) const = 0;
	virtual int get_bus_index(const StringName &p_bus_name) const = 0;

	virtual int get_bus_channels(int p_bus) const = 0;

	virtual void set_bus_volume_db(int p_bus, float p_volume_db) = 0;
	virtual float get_bus_volume_db(int p_bus) const = 0;

	virtual void set_bus_volume_linear(int p_bus, float p_volume_linear) = 0;
	virtual float get_bus_volume_linear(int p_bus) const = 0;

	virtual void set_bus_send(int p_bus, const StringName &p_send) = 0;
	virtual StringName get_bus_send(int p_bus) const = 0;

	virtual void set_bus_solo(int p_bus, bool p_enable) = 0;
	virtual bool is_bus_solo(int p_bus) const = 0;

	virtual void set_bus_mute(int p_bus, bool p_enable) = 0;
	virtual bool is_bus_mute(int p_bus) const = 0;

	virtual void set_bus_bypass_effects(int p_bus, bool p_enable) = 0;
	virtual bool is_bus_bypassing_effects(int p_bus) const = 0;

	virtual void add_bus_effect(int p_bus, const Ref<AudioEffect> &p_effect, int p_at_pos = -1) = 0;
	virtual void remove_bus_effect(int p_bus, int p_effect) = 0;

	virtual int get_bus_effect_count(int p_bus) = 0;
	;
	virtual Ref<AudioEffect> get_bus_effect(int p_bus, int p_effect) = 0;
	virtual Ref<AudioEffectInstance> get_bus_effect_instance(int p_bus, int p_effect, int p_channel = 0) = 0;

	virtual void swap_bus_effects(int p_bus, int p_effect, int p_by_effect) = 0;

	virtual void set_bus_effect_enabled(int p_bus, int p_effect, bool p_enabled) = 0;
	virtual bool is_bus_effect_enabled(int p_bus, int p_effect) const = 0;

	virtual float get_bus_peak_volume_left_db(int p_bus, int p_channel) const = 0;
	virtual float get_bus_peak_volume_right_db(int p_bus, int p_channel) const = 0;

	// Editor only crab-function-hack.
	virtual bool is_bus_channel_active(int p_bus, int p_channel) const = 0;

	virtual void set_playback_speed_scale(float p_scale) = 0;
	virtual float get_playback_speed_scale() const = 0;

	// Convenience method.
	virtual void start_playback_stream(Ref<AudioStreamPlayback> p_playback, const StringName &p_bus, Vector<AudioFrame> p_volume_db_vector, float p_start_time = 0, float p_pitch_scale = 1, bool p_paused = false) = 0;
	// Expose all parameters.
	virtual void start_playback_stream(Ref<AudioStreamPlayback> p_playback, const HashMap<StringName, Vector<AudioFrame>> &p_bus_volumes, float p_start_time = 0, float p_pitch_scale = 1, float p_highshelf_gain = 0, float p_attenuation_cutoff_hz = 0, bool p_paused = false) = 0;
	virtual void stop_playback_stream(Ref<AudioStreamPlayback> p_playback) = 0;

	virtual void set_playback_bus_exclusive(Ref<AudioStreamPlayback> p_playback, const StringName &p_bus, Vector<AudioFrame> p_volumes) = 0;
	virtual void set_playback_bus_volumes_linear(Ref<AudioStreamPlayback> p_playback, const HashMap<StringName, Vector<AudioFrame>> &p_bus_volumes) = 0;
	virtual void set_playback_all_bus_volumes_linear(Ref<AudioStreamPlayback> p_playback, Vector<AudioFrame> p_volumes) = 0;
	virtual void set_playback_pitch_scale(Ref<AudioStreamPlayback> p_playback, float p_pitch_scale) = 0;
	virtual void set_playback_paused(Ref<AudioStreamPlayback> p_playback, bool p_paused) = 0;
	virtual void set_playback_highshelf_params(Ref<AudioStreamPlayback> p_playback, float p_gain, float p_attenuation_cutoff_hz) = 0;

	virtual bool is_playback_active(Ref<AudioStreamPlayback> p_playback) = 0;
	virtual float get_playback_position(Ref<AudioStreamPlayback> p_playback) = 0;
	virtual bool is_playback_paused(Ref<AudioStreamPlayback> p_playback) = 0;

	virtual uint64_t get_mix_count() const = 0;
	virtual uint64_t get_mixed_frames() const = 0;

	String get_driver_name() const;

	virtual void notify_listener_changed() = 0;

	virtual void process(double p_delta_time) = 0;
	virtual void physics_process(double p_delta_time) = 0;
	virtual void init() = 0;
	virtual void finish() = 0;
	virtual void load_default_bus_layout() = 0;

	/* MISC config */

	virtual void lock() = 0;
	virtual void unlock() = 0;

	virtual AuSE::SpeakerMode get_speaker_mode() const = 0;
	virtual float get_mix_rate() const = 0;
	virtual float get_input_mix_rate() const = 0;

	virtual float read_output_peak_db() const = 0;

	virtual double get_output_latency() const = 0;
	virtual double get_time_to_next_mix() const = 0;
	virtual double get_time_since_last_mix() const = 0;

	virtual void add_listener_changed_callback(AudioCallback p_callback, void *p_userdata) = 0;
	virtual void remove_listener_changed_callback(AudioCallback p_callback, void *p_userdata) = 0;

	virtual void add_update_callback(AudioCallback p_callback, void *p_userdata) = 0;
	virtual void remove_update_callback(AudioCallback p_callback, void *p_userdata) = 0;

	virtual void add_mix_callback(AudioCallback p_callback, void *p_userdata) = 0;
	virtual void remove_mix_callback(AudioCallback p_callback, void *p_userdata) = 0;
	virtual void set_mix_callback_state(AudioCallback p_callback, void *p_userdata, bool p_is_playing) = 0;

#ifndef DISABLE_DEPRECATED
	virtual void set_bus_layout(const Ref<AudioBusLayout> &p_bus_layout) = 0;
	virtual Ref<AudioBusLayout> generate_bus_layout() const = 0;
#endif // DISABLE_DEPRECATED

	// Stopgap, see AudioBusLayout::set_server_bus_layout().
	virtual void _set_server_bus_layout(const Ref<AudioBusLayout> &p_bus_layout) = 0;

	virtual PackedStringArray get_output_device_list() = 0;
	virtual String get_output_device() = 0;
	virtual void set_output_device(const String &p_name) = 0;

	virtual PackedStringArray get_input_device_list() = 0;
	virtual String get_input_device() = 0;
	virtual void set_input_device(const String &p_name) = 0;
	virtual Error set_input_device_active(bool p_is_active) = 0;
	virtual int get_input_frames_available() = 0;
	virtual int get_input_buffer_length_frames() = 0;
	virtual PackedVector2Array get_input_frames(int p_frames) = 0;

	virtual void set_enable_tagging_used_audio_streams(bool p_enable) = 0;

#ifdef TOOLS_ENABLED
	virtual void get_argument_options(const StringName &p_function, int p_idx, List<String> *r_options) const override = 0;
#endif

	virtual AuSE::PlaybackType get_default_playback_type() const = 0;

	virtual bool is_stream_registered_as_sample(const Ref<AudioStream> &p_stream) = 0;
	virtual void register_stream_as_sample(const Ref<AudioStream> &p_stream) = 0;
	virtual void unregister_stream_as_sample(const Ref<AudioStream> &p_stream) = 0;
	virtual void register_sample(const Ref<AudioSample> &p_sample) = 0;
	virtual void unregister_sample(const Ref<AudioSample> &p_sample) = 0;
	virtual void start_sample_playback(const Ref<AudioSamplePlayback> &p_playback, bool p_paused = false) = 0;
	virtual void stop_sample_playback(const Ref<AudioSamplePlayback> &p_playback) = 0;
	virtual void set_sample_playback_pause(const Ref<AudioSamplePlayback> &p_playback, bool p_paused) = 0;
	virtual bool is_sample_playback_active(const Ref<AudioSamplePlayback> &p_playback) = 0;
	virtual double get_sample_playback_position(const Ref<AudioSamplePlayback> &p_playback) = 0;
	virtual void update_sample_playback_pitch_scale(const Ref<AudioSamplePlayback> &p_playback, float p_pitch_scale = 0.0f) = 0;

public:
	AudioServer();
	~AudioServer() override;
};

VARIANT_ENUM_CAST_EXT(AuSE::SpeakerMode, AudioServer::SpeakerMode);
VARIANT_ENUM_CAST_EXT(AuSE::PlaybackType, AudioServer::PlaybackType);
