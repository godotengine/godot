/**************************************************************************/
/*  resource_downloader_private.h                                         */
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

#include "core/io/resource_downloader.h"
#include "core/templates/a_hash_map.h"
#include "core/templates/hash_set.h"

class ResourceDownloaderPrivate {
	friend class ResourceDownloader;

	using RequestID = ResourceProvider::RequestID;
	using Request = ResourceProvider::Request;
	using Range = ResourceProvider::Range;
	using CacheMode = ResourceLoaderConstants::CacheMode;
	using Status = ResourceDownloader::Status;

	struct PendingRequest : public RefCounted {
		Request request;
		Ref<FileAccess> file;
		Status status = Status::INVALID;
		Error error = OK;
	};

	struct ExplicitDownload : public RefCounted {
		String source_path;
		Vector<Ref<PendingRequest>> awaited_requests;
		Error error = OK;
	};

	struct DeferredLoad : public RefCounted {
		String source_path;
		String type_hint;
		bool use_sub_threads = false;
		CacheMode cache_mode;

		Vector<Ref<PendingRequest>> awaited_requests;
		int deferral_count = 0;
		bool resuming = false;
		Error error = OK;
	};

	struct MD5 {
		uint64_t a = 0;
		uint64_t b = 0;

		static uint32_t hash(const MD5 &p_val) {
			uint32_t h = hash_murmur3_one_64(p_val.a);
			return hash_fmix32(hash_murmur3_one_64(p_val.b, h));
		}

		void copy_into(uint8_t *p_buffer) const {
			memcpy(&p_buffer[0], &a, 8);
			memcpy(&p_buffer[8], &b, 8);
		}

		String to_string() const {
			uint8_t buffer[16];
			copy_into(buffer);
			return String::md5(buffer);
		}

		bool operator==(const MD5 &p_val) const {
			return (a == p_val.a) && (b == p_val.b);
		}

		explicit MD5(const uint8_t *p_buffer) {
			if (p_buffer != nullptr) {
				a = *((uint64_t *)&p_buffer[0]);
				b = *((uint64_t *)&p_buffer[8]);
			}
		}
	};

	inline static RequestID next_request_id = 1;

	ResourceDownloader *interface = nullptr;
	Ref<ResourceProvider> provider = nullptr;

	AHashMap<MD5, RequestID, MD5> request_ids;
	AHashMap<RequestID, Ref<PendingRequest>> requests;
	AHashMap<String, Ref<DeferredLoad>> deferred_loads;
	AHashMap<String, Ref<ExplicitDownload>> explicit_downloads;

	mutable AHashMap<String, String> exported_path_cache;
	mutable AHashMap<String, Error> file_integrity_cache;

	static String _get_cache_path();
	static String _get_incomplete_cache_path(const String &p_md5_text);
	static String _get_incomplete_cache_path(const MD5 &p_md5);
	static String _get_completed_cache_path(const String &p_md5_text);
	static String _get_completed_cache_path(const MD5 &p_md5);
	static String _get_ranges_cache_path(const String &p_md5_text);
	static String _get_ranges_cache_path(const MD5 &p_md5);

	static String _normalize_path(const String &p_source_path);
	String _remap_path(const String &p_source_path) const;

	MD5 _get_hash_using_exported_path(const String &p_exported_path) const;
	MD5 _get_hash_using_source_path(const String &p_source_path) const;

	Ref<PendingRequest> _find_request(RequestID p_request_id) const;
	Ref<PendingRequest> _find_request(const MD5 &p_md5) const;
	Ref<DeferredLoad> _find_deferred_load(const String &p_source_path) const;
	Ref<ExplicitDownload> _find_explicit_download(const String &p_source_path) const;

	Error _create_request(const String &p_exported_path, const String &p_source_path, const String &p_resource_uid, Ref<PendingRequest> &r_pending_request);
	Error _remove_request(const Request &p_request);

	Error _download_closure_async(const String &p_source_path, Vector<Ref<PendingRequest>> &r_pending_requests);
	Error _download_requests_sync(const Vector<Ref<PendingRequest>> &p_pending_requests);

	void _fail_download(PendingRequest &p_pending_request, Error error);

	Error _update_explicit_download_status(const String &p_source_path, Status &r_status);
	Error _update_explicit_download_status(const Ref<ExplicitDownload> &p_explicit_download, Status &r_status);

	Error _write_chunk(PendingRequest &p_pending_request, int64_t p_position, const Vector<uint8_t> &p_bytes);

	Error _validate_file_integrity(const String &p_cache_path, int64_t p_expected_size, const String &p_expected_md5) const;
	Error _validate_file_integrity_uncached(const String &p_cache_path, int64_t p_expected_size, const String &p_expected_md5) const;

	Error _read_cached_ranges(const MD5 &p_md5, int64_t p_expected_size, Vector<Range> &r_missing_ranges);

	void _clear_requests();
	void _flush_explicit_downloads();
	void _flush_deferred_loads();
	void _flush_deferred_load(Ref<DeferredLoad> &p_deferred_load);

private:
	// Private methods used by friend classes.
	Error _download_file_sync(const String &p_exported_path);

	Error _begin_deferred_load(const String &p_source_path, const String &p_type_hint, bool p_use_sub_threads, CacheMode p_cache_mode, bool &r_deferred);
	Error _update_deferred_load_status(const String &p_source_path, Status &r_status);
	Error _update_deferred_load_status(const Ref<DeferredLoad> &p_deferred_load, Status &r_status);
	Error _try_finish_deferred_load(const String &p_source_path);

	Ref<FileAccess> _open_cached_file(const uint8_t *p_md5_buffer, int64_t p_expected_size, Error &r_error);

public:
	void set_provider(const Ref<ResourceProvider> &p_provider) { provider = p_provider; }
	Ref<ResourceProvider> get_provider() const { return provider; }

	Error download_closure_async(const String &p_source_path);
	Error download_closure_sync(const String &p_source_path);

	Error download_file_async(const String &p_source_path);
	Error download_file_sync(const String &p_source_path);

	Error write_chunk(RequestID p_request_id, int64_t p_position, const Vector<uint8_t> &p_bytes);
	Error fail_download(RequestID p_request_id, Error error);

	Ref<FileAccess> open_cached_file(const String &p_exported_path, Error &r_error);

	void process();

	ResourceDownloaderPrivate(ResourceDownloader *p_interface) : interface(p_interface) {}
};
