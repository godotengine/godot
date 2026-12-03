/**************************************************************************/
/*  video_stream_webm.cpp                                                 */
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

#include "video_stream_webm.h"

#include "core/config/project_settings.h"
#include "core/io/file_access.h"
#include "core/object/class_db.h"
#include "core/os/os.h"
#include "servers/audio/audio_server.h"

#include <thirdparty/misc/yuv2rgb.h>

// Disable shadowed declaration warnings for libwebm's status.h.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4458)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wshadow"
#endif

// libsimplewebm
#include <decoder/OpusDecoder.h>
#ifdef VIDEO_STREAM_WEBM_ENABLE_DXVA
#include <decoder/hardware/VP9DXVADecoder.h>
#endif
#include <decoder/VPXDecoder.h>
#include <decoder/VorbisDecoder.h>
#include <webm/status.h>

// Restore shadowed declaration warnings.
#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

// libvpx
#include <vpx/vpx_image.h>

// This class is an alternative to webm::FileReader that uses Godot's FileAccess.
class GodotWebmReader : public webm::Reader {
public:
	GodotWebmReader(const String &p_file) {
		file = FileAccess::open(p_file, FileAccess::READ);

		ERR_FAIL_COND_MSG(file.is_null(), "Failed loading resource: '" + p_file + "'.");
	}
	~GodotWebmReader() {}

	virtual webm::Status Read(size_t num_to_read, uint8_t *buffer, uint64_t *num_actually_read) override {
		if (file.is_null()) {
			*num_actually_read = 0;
			return webm::Status(webm::Status::kEndOfFile);
		}

		uint64_t actual = file->get_buffer(buffer, (uint64_t)num_to_read);
		*num_actually_read = actual;

		if (actual == 0) {
			return webm::Status(webm::Status::kEndOfFile);
		}

		if (actual == num_to_read) {
			return webm::Status(webm::Status::kOkCompleted);
		} else {
			return webm::Status(webm::Status::kOkPartial);
		}
	}

	virtual webm::Status Skip(uint64_t num_to_skip, uint64_t *num_actually_skipped) override {
		if (file.is_null()) {
			*num_actually_skipped = 0;
			return webm::Status(webm::Status::kEndOfFile);
		}

		uint64_t previous_position = file->get_position();
		uint64_t length = file->get_length();
		if (previous_position >= length) {
			*num_actually_skipped = 0;
			return webm::Status(webm::Status::kEndOfFile);
		}

		uint64_t seek_position = previous_position + num_to_skip;
		if (seek_position > length) {
			seek_position = length;
		}
		file->seek(seek_position);

		uint64_t new_position = file->get_position();
		if (new_position < previous_position) {
			*num_actually_skipped = 0;
			return webm::Status(webm::Status::kEndOfFile);
		}

		uint64_t actual = new_position - previous_position;
		*num_actually_skipped = actual;

		if (actual == 0) {
			return webm::Status(webm::Status::kEndOfFile);
		}

		if (actual == num_to_skip) {
			return webm::Status(webm::Status::kOkCompleted);
		} else {
			return webm::Status(webm::Status::kOkPartial);
		}
	}

	virtual uint64_t Position() const override {
		if (file.is_null()) {
			return 0;
		}

		return file->get_position();
	}

private:
	Ref<FileAccess> file;
};

/**/

VideoStreamPlaybackWebm::VideoStreamPlaybackWebm() {
	texture.instantiate();
}
VideoStreamPlaybackWebm::~VideoStreamPlaybackWebm() {
	delete_pointers();
}

bool VideoStreamPlaybackWebm::set_file(const String &p_file) {
	file_name = p_file;

	is_fallback_to_software_decoding = false;

	webm_reader = memnew(GodotWebmReader(file_name));
	webm = memnew(WebMDemuxer(webm_reader, 0, audio_track));
	if (!webm->isOpen()) {
		delete_pointers();
		return false;
	}

	if (!create_video_decoder()) {
		delete_pointers();
		return false;
	}

	create_audio_decoder();

	frame_data.resize((webm->getWidth() * webm->getHeight()) << 2);
	Ref<Image> img = Image::create_empty(webm->getWidth(), webm->getHeight(), false, Image::FORMAT_RGBA8);
	texture->set_image(img);

	return true;
}

void VideoStreamPlaybackWebm::stop() {
	if (playing) {
		delete_pointers();

		set_file(file_name); // Should not fail here...

		video_frames_capacity = 0;
		video_frames_pos = 0;
		num_decoded_samples = 0;
		samples_offset = -1;
		video_frame_delay = 0.0;
		video_pos = 0.0;
	}
	time = 0.0;
	seeking = false;
	playing = false;
}
void VideoStreamPlaybackWebm::play() {
	if (playing) {
		return;
	}

	delay_compensation = ProjectSettings::get_singleton()->get("audio/video/video_delay_compensation_ms");
	delay_compensation /= 1000.0;

	playing = true;
}

bool VideoStreamPlaybackWebm::is_playing() const {
	return playing;
}

void VideoStreamPlaybackWebm::set_paused(bool p_paused) {
	paused = p_paused;
}
bool VideoStreamPlaybackWebm::is_paused() const {
	return paused;
}

double VideoStreamPlaybackWebm::get_length() const {
	if (webm) {
		return webm->getLength();
	}
	return 0.0f;
}

double VideoStreamPlaybackWebm::get_playback_position() const {
	return video_pos;
}
void VideoStreamPlaybackWebm::seek(double p_time) {
	if (!webm) {
		return;
	}
	if (p_time >= webm->getLength()) {
		return;
	}

	if (webm->seek(p_time) < 0.0) {
		return;
	}

	if (video_vpx) {
		video_vpx->reset();
	}
#ifdef VIDEO_STREAM_WEBM_ENABLE_DXVA
	if (video_vp9_dxva) {
		video_vp9_dxva->reset();
	}
#endif
	if (audio_opus) {
		audio_opus->reset();
	}
	if (audio_vorbis) {
		audio_vorbis->reset();
	}

	video_frames_pos = 0;
	num_decoded_samples = 0;
	samples_offset = -1;

	seeking = true;
	time = p_time;
	video_pos = p_time;
}

void VideoStreamPlaybackWebm::set_audio_track(int p_idx) {
	audio_track = p_idx;
}

Ref<Texture2D> VideoStreamPlaybackWebm::get_texture() const {
	return texture;
}

void VideoStreamPlaybackWebm::update(double p_delta) {
	if (!playing || paused) {
		return;
	}
#ifdef VIDEO_STREAM_WEBM_ENABLE_DXVA
	if (!video_vp9_dxva && !video_vpx) {
		return;
	}
#else
	if (!video_vpx) {
		return;
	}
#endif

	if (!seeking) {
		time += p_delta;

		if (time < video_pos) {
			return;
		}
	}

	bool audio_buffer_full = false;
	bool reached_eos = false;

	if (samples_offset > -1) {
		// Mix remaining samples.
		const int to_read = num_decoded_samples - samples_offset;
		const int mixed = mix_callback(mix_udata, pcm.ptr() + (samples_offset * webm->getChannels()), to_read);
		if (mixed != to_read) {
			samples_offset += mixed;
			audio_buffer_full = true;
		} else {
			samples_offset = -1;
		}
	}

	const bool has_audio = ((audio_opus || audio_vorbis) && mix_callback);
	while ((has_audio && !audio_buffer_full && !has_enough_video_frames()) || (!has_audio && video_frames_pos == 0)) {
		if (has_audio && !audio_buffer_full && audio_frame->isValid()) {
			bool get_pcmf_succeeded;
			if (audio_opus) {
				get_pcmf_succeeded = audio_opus->getPCMF(*audio_frame, pcm.ptr(), pcm.size(), num_decoded_samples);
			} else {
				get_pcmf_succeeded = audio_vorbis->getPCMF(*audio_frame, pcm.ptr(), pcm.size(), num_decoded_samples);
			}
			if (get_pcmf_succeeded && num_decoded_samples > 0) {
				if (!seeking) {
					const int mixed = mix_callback(mix_udata, pcm.ptr(), num_decoded_samples);

					if (mixed != num_decoded_samples) {
						samples_offset = mixed;
						audio_buffer_full = true;
					}
				}
			}
		}

		// Add a new video frame if necessary.
		if (video_frames_pos >= video_frames_capacity) {
			++video_frames_capacity;

			WebMFrame **video_frames_new = (WebMFrame **)memrealloc(video_frames, video_frames_capacity * sizeof(WebMFrame *));
			ERR_FAIL_COND_MSG(!video_frames_new, "Ran out of memory while decoding WebM.");
			video_frames = video_frames_new;

			video_frames[video_frames_capacity - 1] = memnew(WebMFrame);
		}

		WebMFrame *video_frame = video_frames[video_frames_pos];

		if (!webm->readFrame(video_frame, audio_frame)) {
			reached_eos = true;
			break;
		}

		if (video_frame->isValid()) {
			++video_frames_pos;
		}
	}

	bool video_frame_done = false;
	while (video_frames_pos > 0 && !video_frame_done) {
		WebMFrame *video_frame = video_frames[0];

		// It seems VPXDecoder::decode has to be executed even though we might skip this frame.
		bool decode_succeeded = false;
#ifdef VIDEO_STREAM_WEBM_ENABLE_DXVA
		if (video_vp9_dxva) {
			decode_succeeded = video_vp9_dxva->decode(*video_frame);
			if (!decode_succeeded && hardware_decoding_mode == HARDWARE_DECODING_AUTOMATIC) {
				is_fallback_to_software_decoding = true;
				update_hardware_decoding_mode();
				return;
			}
		} else {
			decode_succeeded = video_vpx->decode(*video_frame);
		}
#else
		decode_succeeded = video_vpx->decode(*video_frame);
#endif
		if (decode_succeeded) {
			if (should_process(*video_frame)) {
				WebMImage image;
				WebMImage::IMAGE_ERROR get_image_error;
#ifdef VIDEO_STREAM_WEBM_ENABLE_DXVA
				if (video_vp9_dxva) {
					get_image_error = video_vp9_dxva->getImage(image);
				} else {
					get_image_error = video_vpx->getImage(image);
				}
#else
				get_image_error = video_vpx->getImage(image);
#endif
				if (get_image_error == WebMImage::NO_IMAGE_ERROR && image.width == webm->getWidth() && image.height == webm->getHeight()) {
					bool converted = false;

					if (image.chromaShiftWidth == 0 && image.chromaShiftHeight == 0 && image.colorSpace == VPX_CS_SRGB) { // sRGB format.
						uint8_t *wp = frame_data.ptrw();
						const unsigned char *rRow = image.planes[2];
						const unsigned char *gRow = image.planes[0];
						const unsigned char *bRow = image.planes[1];
						const unsigned char *aRow = image.alpha;
						for (int y = 0; y < image.height; y++) {
							for (int x = 0; x < image.width; x++) {
								*wp++ = rRow[x];
								*wp++ = gRow[x];
								*wp++ = bRow[x];
								*wp++ = aRow ? aRow[x] : 255;
							}
							rRow += image.linesize[2];
							gRow += image.linesize[0];
							bRow += image.linesize[1];
							if (aRow) {
								aRow += image.alphaLinesize;
							}
						}
						converted = true;
					} else { // YUV format.
						if (image.chromaShiftWidth == 1 && image.chromaShiftHeight == 1) { // YUV 420 format.
							uint8_t *wp = frame_data.ptrw();
							yuv420_2_rgb8888(wp, image.planes[0], image.planes[1], image.planes[2], image.width, image.height, image.linesize[0], image.linesize[1], image.width << 2);
							converted = true;
						} else if (image.chromaShiftWidth == 1 && image.chromaShiftHeight == 0) { // YUV 422 format.
							uint8_t *wp = frame_data.ptrw();
							yuv422_2_rgb8888(wp, image.planes[0], image.planes[1], image.planes[2], image.width, image.height, image.linesize[0], image.linesize[1], image.width << 2);
							converted = true;
						} else if (image.chromaShiftWidth == 0 && image.chromaShiftHeight == 0) { // YUV 444 format.
							uint8_t *wp = frame_data.ptrw();
							yuv444_2_rgb8888(wp, image.planes[0], image.planes[1], image.planes[2], image.width, image.height, image.linesize[0], image.linesize[1], image.width << 2);
							converted = true;
						} else if (image.chromaShiftWidth == 2 && image.chromaShiftHeight == 0) { // YUV 411 format.
							// This format is rare and thus unsupported by yuv2rgb.h, so discard the frame.
						}

						if (converted && image.alpha) {
							uint8_t *wp = frame_data.ptrw();
							const unsigned char *aRow = image.alpha;
							for (int y = 0; y < image.height; y++) {
								for (int x = 0; x < image.width; x++) {
									wp += 3;
									*wp++ = aRow[x];
								}
								aRow += image.alphaLinesize;
							}
						}
					}

					if (converted) {
						Ref<Image> img;
						img.instantiate(image.width, image.height, false, Image::FORMAT_RGBA8, frame_data); // Zero-copy image creation.
						texture->update(img); // Zero-copy send to rendering server.

						video_frame_done = true;

						if (seeking) {
							seeking = false;
						}
					}
				}
			}
		}

		if (!seeking) {
			video_pos = video_frame->time;
		}

		--video_frames_pos;

		// Move the current video frame to the end, so that it can be reused.
		memmove(video_frames, video_frames + 1, video_frames_pos * sizeof(WebMFrame *));
		video_frames[video_frames_pos] = video_frame;
	}

	if (video_frames_pos == 0 && reached_eos) {
		stop();
	}
}

int VideoStreamPlaybackWebm::get_channels() const {
	if (audio_opus || audio_vorbis) {
		return webm->getChannels();
	}
	return 0;
}
int VideoStreamPlaybackWebm::get_mix_rate() const {
	if (audio_opus || audio_vorbis) {
		return webm->getSampleRate();
	}
	return 0;
}

void VideoStreamPlaybackWebm::set_hardware_decoding_mode(HardwareDecodingMode p_hardware_decoding_mode) {
	hardware_decoding_mode = p_hardware_decoding_mode;

	update_hardware_decoding_mode();
}

bool VideoStreamPlaybackWebm::create_video_decoder() {
#ifdef VIDEO_STREAM_WEBM_ENABLE_DXVA
	if (!is_fallback_to_software_decoding && hardware_decoding_mode != HARDWARE_DECODING_SOFTWARE_ONLY && webm->getVideoCodec() == WebMDemuxer::VIDEO_VP9 && (!webm->hasAlpha() || hardware_decoding_mode == HARDWARE_DECODING_HARDWARE_ONLY) && webm->getWidth() != 0 && webm->getHeight() != 0) {
		// DXVA hardware decoding
		video_vp9_dxva = memnew(VP9DXVADecoder(*webm));
		return video_vp9_dxva->isOpen();
	}
#endif

	if (hardware_decoding_mode != HARDWARE_DECODING_HARDWARE_ONLY) {
		// libvpx software decoding
		video_vpx = memnew(VPXDecoder(*webm, OS::get_singleton()->get_processor_count()));
		return video_vpx->isOpen();
	}

	return false;
}

void VideoStreamPlaybackWebm::create_audio_decoder() {
	switch (webm->getAudioCodec()) {
		case WebMDemuxer::AUDIO_OPUS: {
			audio_opus = memnew(OpusDecoder(*webm));
			if (audio_opus->isOpen()) {
				audio_frame = memnew(WebMFrame);
				pcm = TightLocalVector<float>();
				pcm.resize(sizeof(float) * audio_opus->getBufferSamples() * webm->getChannels());
			} else {
				memdelete(audio_opus);
				audio_opus = nullptr;
			}
		} break;
		case WebMDemuxer::AUDIO_VORBIS: {
			audio_vorbis = memnew(VorbisDecoder(*webm));
			if (audio_vorbis->isOpen()) {
				audio_frame = memnew(WebMFrame);
				pcm = TightLocalVector<float>();
				pcm.resize(sizeof(float) * audio_vorbis->getBufferSamples() * webm->getChannels());
			} else {
				memdelete(audio_vorbis);
				audio_vorbis = nullptr;
			}
		} break;
		case WebMDemuxer::NO_AUDIO:
		default: {
		} break;
	}
}

void VideoStreamPlaybackWebm::update_hardware_decoding_mode() {
	if (playing) {
		double time_before_stop = time;
		stop();
		play();
		seek(time_before_stop);
	}
}

inline bool VideoStreamPlaybackWebm::has_enough_video_frames() const {
	if (video_frames_pos > 0) {
		// FIXME: AudioServer output latency was fixed in af9bb0e, previously it used to
		// systematically return 0. Now that it gives a proper latency, it broke this
		// code where the delay compensation likely never really worked.
		//const double audio_delay = AudioServer::get_singleton()->get_output_latency();
		const double video_time = video_frames[video_frames_pos - 1]->time;
		return video_time >= time + /* audio_delay + */ (seeking ? 0.0 : delay_compensation);
	}
	return false;
}

bool VideoStreamPlaybackWebm::should_process(const WebMFrame &video_frame) {
	// FIXME: AudioServer output latency was fixed in af9bb0e, previously it used to
	// systematically return 0. Now that it gives a proper latency, it broke this
	// code where the delay compensation likely never really worked.
	//const double audio_delay = AudioServer::get_singleton()->get_output_latency();
	return video_frame.time >= time + /* audio_delay + */ (seeking ? 0.0 : delay_compensation);
}

void VideoStreamPlaybackWebm::delete_pointers() {
	pcm = TightLocalVector<float>();

	if (audio_frame) {
		memdelete(audio_frame);
		audio_frame = nullptr;
	}
	if (video_frames) {
		for (int64_t i = 0; i < video_frames_capacity; ++i) {
			memdelete(video_frames[i]);
		}
		memfree(video_frames);
		video_frames = nullptr;
	}

	if (video_vpx) {
		memdelete(video_vpx);
		video_vpx = nullptr;
	}
#ifdef VIDEO_STREAM_WEBM_ENABLE_DXVA
	if (video_vp9_dxva) {
		memdelete(video_vp9_dxva);
		video_vp9_dxva = nullptr;
	}
#endif
	if (audio_opus) {
		memdelete(audio_opus);
		audio_opus = nullptr;
	}
	if (audio_vorbis) {
		memdelete(audio_vorbis);
		audio_vorbis = nullptr;
	}
	if (webm) {
		memdelete(webm);
		webm = nullptr;
	}
	if (webm_reader) {
		memdelete(webm_reader);
		webm_reader = nullptr;
	}
}

/**/

void VideoStreamWebm::_bind_methods() {}

/**/

Ref<Resource> ResourceFormatLoaderWebm::load(const String &p_path, const String &p_original_path, Error *r_error, bool p_use_sub_threads, float *r_progress, CacheMode p_cache_mode) {
	Ref<FileAccess> f = FileAccess::open(p_path, FileAccess::READ);
	if (f.is_null()) {
		if (r_error) {
			*r_error = ERR_CANT_OPEN;
		}
		return nullptr;
	}

	Ref<VideoStreamWebm> stream;
	stream.instantiate();
	stream->set_file(p_path);

	Ref<VideoStreamWebm> webm_stream = Ref<VideoStreamWebm>(stream);

	if (r_error) {
		*r_error = OK;
	}

	f->close();
	return webm_stream;
}

void ResourceFormatLoaderWebm::get_recognized_extensions(List<String> *p_extensions) const {
	p_extensions->push_back("webm");
}

bool ResourceFormatLoaderWebm::handles_type(const String &p_type) const {
	return ClassDB::is_parent_class(p_type, "VideoStream");
}

String ResourceFormatLoaderWebm::get_resource_type(const String &p_path) const {
	if (p_path.has_extension("webm")) {
		return "VideoStreamWebm";
	}
	return "";
}
