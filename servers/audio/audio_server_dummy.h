/**************************************************************************/
/*  audio_server_dummy.h                                                  */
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

#include "core/config/project_settings.h"
#include "core/debugger/engine_debugger.h"
#include "core/io/resource_loader.h"
#include "core/object/class_db.h"
#include "core/os/os.h"
#include "core/variant/typed_array.h"
#include "scene/resources/audio/audio_stream.h"
#include "scene/scene_string_names.h"
#include "servers/audio/audio_bus_layout.h"
#include "servers/audio/audio_driver.h"
#include "servers/audio/audio_frame.h"
#include "servers/audio/audio_server.h"
#include "servers/audio/effects/audio_effect_compressor.h"

class AudioServerDummy : public AudioServer {
	GDCLASS(AudioServerDummy, AudioServer);

	virtual void _driver_process(int p_frames, int32_t *p_buffer) override {}

	virtual bool thread_has_channel_mix_buffer(int p_bus, int p_buffer) const override { return false; }
	virtual AudioFrame *thread_get_channel_mix_buffer(int p_bus, int p_buffer) override { return nullptr; }
	virtual int thread_get_mix_buffer_size() const override { return 0; }
	virtual int thread_find_bus_index(const StringName &p_name) override { return 0; }

#ifdef DEBUG_ENABLED
	virtual void set_debug_mute(bool p_mute) override {}
	virtual bool get_debug_mute() const override { return false; }
#endif // DEBUG_ENABLED

	virtual void set_bus_count(int p_count) override {}
	virtual int get_bus_count() const override { return 0; }

	virtual void remove_bus(int p_index) override {}
	virtual void add_bus(int p_at_pos = -1) override {}

	virtual void move_bus(int p_bus, int p_to_pos) override {}

	virtual void set_bus_name(int p_bus, const String &p_name) override {}
	virtual String get_bus_name(int p_bus) const override { return String(); }
	virtual int get_bus_index(const StringName &p_bus_name) const override { return -1; }

	virtual int get_bus_channels(int p_bus) const override { return 0; }

	virtual void set_bus_volume_db(int p_bus, float p_volume_db) override {}
	virtual float get_bus_volume_db(int p_bus) const override { return 0.0; }

	virtual void set_bus_volume_linear(int p_bus, float p_volume_linear) override {}
	virtual float get_bus_volume_linear(int p_bus) const override { return 0.0; }

	virtual void set_bus_send(int p_bus, const StringName &p_send) override {}
	virtual StringName get_bus_send(int p_bus) const override { return StringName(); }

	virtual void set_bus_solo(int p_bus, bool p_enable) override {}
	virtual bool is_bus_solo(int p_bus) const override { return false; }

	virtual void set_bus_mute(int p_bus, bool p_enable) override {}
	virtual bool is_bus_mute(int p_bus) const override { return false; }

	virtual void set_bus_bypass_effects(int p_bus, bool p_enable) override {}
	virtual bool is_bus_bypassing_effects(int p_bus) const override { return false; }

	virtual void add_bus_effect(int p_bus, const Ref<AudioEffect> &p_effect, int p_at_pos = -1) override {}
	virtual void remove_bus_effect(int p_bus, int p_effect) override {}

	virtual int get_bus_effect_count(int p_bus) override { return 0; }
	virtual Ref<AudioEffect> get_bus_effect(int p_bus, int p_effect) override { return Ref<AudioEffect>(); }
	virtual Ref<AudioEffectInstance> get_bus_effect_instance(int p_bus, int p_effect, int p_channel = 0) override { return Ref<AudioEffectInstance>(); }

	virtual void swap_bus_effects(int p_bus, int p_effect, int p_by_effect) override {}

	virtual void set_bus_effect_enabled(int p_bus, int p_effect, bool p_enabled) override {}
	virtual bool is_bus_effect_enabled(int p_bus, int p_effect) const override { return false; }

	virtual float get_bus_peak_volume_left_db(int p_bus, int p_channel) const override { return 0.0; }
	virtual float get_bus_peak_volume_right_db(int p_bus, int p_channel) const override { return 0.0; }

	virtual bool is_bus_channel_active(int p_bus, int p_channel) const override { return false; }

	virtual void set_playback_speed_scale(float p_scale) override {}
	virtual float get_playback_speed_scale() const override { return 1.0; }

	// Convenience method.
	virtual void start_playback_stream(Ref<AudioStreamPlayback> p_playback, const StringName &p_bus, Vector<AudioFrame> p_volume_db_vector, float p_start_time = 0, float p_pitch_scale = 1, bool p_paused = false) override {}
	// Expose all parameters.
	virtual void start_playback_stream(Ref<AudioStreamPlayback> p_playback, const HashMap<StringName, Vector<AudioFrame>> &p_bus_volumes, float p_start_time = 0, float p_pitch_scale = 1, float p_highshelf_gain = 0, float p_attenuation_cutoff_hz = 0, bool p_paused = false) override {}
	virtual void stop_playback_stream(Ref<AudioStreamPlayback> p_playback) override {}

	virtual void set_playback_bus_exclusive(Ref<AudioStreamPlayback> p_playback, const StringName &p_bus, Vector<AudioFrame> p_volumes) override {}
	virtual void set_playback_bus_volumes_linear(Ref<AudioStreamPlayback> p_playback, const HashMap<StringName, Vector<AudioFrame>> &p_bus_volumes) override {}
	virtual void set_playback_all_bus_volumes_linear(Ref<AudioStreamPlayback> p_playback, Vector<AudioFrame> p_volumes) override {}
	virtual void set_playback_pitch_scale(Ref<AudioStreamPlayback> p_playback, float p_pitch_scale) override {}
	virtual void set_playback_paused(Ref<AudioStreamPlayback> p_playback, bool p_paused) override {}
	virtual void set_playback_highshelf_params(Ref<AudioStreamPlayback> p_playback, float p_gain, float p_attenuation_cutoff_hz) override {}

	virtual bool is_playback_active(Ref<AudioStreamPlayback> p_playback) override { return false; }
	virtual float get_playback_position(Ref<AudioStreamPlayback> p_playback) override { return 0.0; }
	virtual bool is_playback_paused(Ref<AudioStreamPlayback> p_playback) override { return false; }

	virtual uint64_t get_mix_count() const override { return 0; }
	virtual uint64_t get_mixed_frames() const override { return 0; }

	virtual void notify_listener_changed() override {}

	virtual void process(double p_delta_time) override {}
	virtual void physics_process(double p_delta_time) override {}
	virtual void init() override {}
	virtual void finish() override {
		// That the AudioServer needs to do an external cleanup for
		// AudioDriverManager to not have the AudioDrivers leak their
		// own Threads is beyond spaghetti but let's happy-slop this for now.
		for (int i = 0; i < AudioDriverManager::get_driver_count(); i++) {
			AudioDriverManager::get_driver(i)->finish();
		}
	}
	virtual void load_default_bus_layout() override {}

	/* MISC config */

	virtual void lock() override {}
	virtual void unlock() override {}

	virtual AuSE::SpeakerMode get_speaker_mode() const override { return AuSE::SpeakerMode::SPEAKER_MODE_STEREO; }
	virtual float get_mix_rate() const override { return 0.0; }
	virtual float get_input_mix_rate() const override { return 0.0; }

	virtual float read_output_peak_db() const override { return 0.0; }

	virtual double get_output_latency() const override { return 0.0; }
	virtual double get_time_to_next_mix() const override { return 0.0; }
	virtual double get_time_since_last_mix() const override { return 0.0; }

	virtual void add_listener_changed_callback(AudioCallback p_callback, void *p_userdata) override {}
	virtual void remove_listener_changed_callback(AudioCallback p_callback, void *p_userdata) override {}

	virtual void add_update_callback(AudioCallback p_callback, void *p_userdata) override {}
	virtual void remove_update_callback(AudioCallback p_callback, void *p_userdata) override {}

	virtual void add_mix_callback(AudioCallback p_callback, void *p_userdata) override {}
	virtual void remove_mix_callback(AudioCallback p_callback, void *p_userdata) override {}
	virtual void set_mix_callback_state(AudioCallback p_callback, void *p_userdata, bool p_is_playing) override {}

#ifndef DISABLE_DEPRECATED
	virtual void set_bus_layout(const Ref<AudioBusLayout> &p_bus_layout) override {}
	virtual Ref<AudioBusLayout> generate_bus_layout() const override { return Ref<AudioBusLayout>(); }
#endif // DISABLE_DEPRECATED

	// Stopgap, see AudioBusLayout::set_server_bus_layout().
	virtual void _set_server_bus_layout(const Ref<AudioBusLayout> &p_bus_layout) override {}

	virtual PackedStringArray get_output_device_list() override { return PackedStringArray(); }
	virtual String get_output_device() override { return ""; }
	virtual void set_output_device(const String &p_name) override {}

	virtual PackedStringArray get_input_device_list() override { return PackedStringArray(); }
	virtual String get_input_device() override { return ""; }
	virtual void set_input_device(const String &p_name) override {}
	virtual Error set_input_device_active(bool p_is_active) override { return Error::OK; }
	virtual int get_input_frames_available() override { return 0; }
	virtual int get_input_buffer_length_frames() override { return 0; }
	virtual PackedVector2Array get_input_frames(int p_frames) override { return PackedVector2Array(); }

	virtual void set_enable_tagging_used_audio_streams(bool p_enable) override {}

#ifdef TOOLS_ENABLED
	virtual void get_argument_options(const StringName &p_function, int p_idx, List<String> *r_options) const override {}
#endif

	virtual AuSE::PlaybackType get_default_playback_type() const override { return AuSE::PlaybackType::PLAYBACK_TYPE_STREAM; }

	virtual bool is_stream_registered_as_sample(const Ref<AudioStream> &p_stream) override { return false; }
	virtual void register_stream_as_sample(const Ref<AudioStream> &p_stream) override {}
	virtual void unregister_stream_as_sample(const Ref<AudioStream> &p_stream) override {}
	virtual void register_sample(const Ref<AudioSample> &p_sample) override {}
	virtual void unregister_sample(const Ref<AudioSample> &p_sample) override {}
	virtual void start_sample_playback(const Ref<AudioSamplePlayback> &p_playback, bool p_paused = false) override {}
	virtual void stop_sample_playback(const Ref<AudioSamplePlayback> &p_playback) override {}
	virtual void set_sample_playback_pause(const Ref<AudioSamplePlayback> &p_playback, bool p_paused) override {}
	virtual bool is_sample_playback_active(const Ref<AudioSamplePlayback> &p_playback) override { return false; }
	virtual double get_sample_playback_position(const Ref<AudioSamplePlayback> &p_playback) override { return 0.0; }
	virtual void update_sample_playback_pitch_scale(const Ref<AudioSamplePlayback> &p_playback, float p_pitch_scale = 0.0f) override {}
};
