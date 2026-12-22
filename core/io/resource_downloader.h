/**************************************************************************/
/*  resource_downloader.h                                                 */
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

#include "core/io/file_access.h"
#include "core/io/resource_loader_constants.h"
#include "core/io/resource_provider.h"
#include "core/os/semaphore.h"
#include "core/os/thread.h"
#include "core/templates/command_queue_mt.h"

class ResourceDownloaderPrivate;

class ResourceDownloader : public Object {
	GDCLASS(ResourceDownloader, Object);

public:
	using RequestID = ResourceProvider::RequestID;
	using Request = ResourceProvider::Request;
	using Range = ResourceProvider::Range;
	using CacheMode = ResourceLoaderConstants::CacheMode;

	enum class Status {
		INVALID,
		DOWNLOADING,
		COMPLETED,
		FAILED
	};

private:
	friend class ResourceDownloaderPrivate;
	friend class ResourceLoader;
	friend class FileAccessPack;

	inline static ResourceDownloader *singleton = nullptr;

	mutable CommandQueueMT command_queue;
	Semaphore command_pending;
	mutable Thread thread;
	ResourceDownloaderPrivate *impl = nullptr;
	mutable SafeFlag thread_loop;
	SafeFlag process_pending;

	static void _bind_methods();

	static void _thread_main(void *p_userdata);
	void _try_start_thread() const;

	template <typename T>
	auto _do_sync(T &&p_callable) const {
#ifdef THREADS_ENABLED
		if (Thread::get_caller_id() != thread.get_id()) {
			_try_start_thread();
			using ResultType = decltype(p_callable());
			ResultType result;
			Semaphore command_done;
			auto command = [&] {
				result = p_callable();
				command_done.post();
			};
			using CommandType = decltype(command);
			command_queue.push(&command, &CommandType::operator());
			command_pending.post();
			command_done.wait();
			return result;
		}

		command_queue.flush_if_pending();
#endif
		return p_callable();
	}

	template <typename T, typename M, typename... Args>
	void _do_async(T *p_instance, M p_method, Args &&...p_args) {
#ifdef THREADS_ENABLED
		if (Thread::get_caller_id() != thread.get_id()) {
			_try_start_thread();
			command_queue.push(p_instance, p_method, std::forward<Args>(p_args)...);
			command_pending.post();
			return;
		}

		command_queue.flush_if_pending();
#endif
		(p_instance->*p_method)(std::forward<Args>(p_args)...);
	}

	void _process();

private:
	// Private methods used by friend classes.

	Error _download_file_sync(const String &p_exported_path);

	Error _begin_deferred_load(const String &p_source_path, const String &p_type_hint, bool p_use_sub_threads, CacheMode p_cache_mode, bool &r_deferred);
	Error _update_deferred_load_status(const String &p_source_path, Status &r_status);
	Error _try_finish_deferred_load(const String &p_source_path);

	Ref<FileAccess> _open_cached_file(const uint8_t *p_md5_buffer, int64_t p_expected_size, Error &r_error);

	void _notify_download_completed(const String &p_source_path);
	void _notify_download_failed(const String &p_source_path, Error p_error);

public:
	static ResourceDownloader *get_singleton() { return singleton; }

	void set_provider(const Ref<ResourceProvider> &p_provider);
	Ref<ResourceProvider> get_provider() const;

	Error download_closure_async(const String &p_source_path);
	Error download_closure_sync(const String &p_source_path);

	Error download_file_async(const String &p_source_path);
	Error download_file_sync(const String &p_source_path);

	Error write_chunk(RequestID p_request_id, int64_t p_position, const Vector<uint8_t> &p_bytes);
	Error fail_download(RequestID p_request_id, Error error);

	Ref<FileAccess> open_cached_file(const String &p_exported_path, Error &r_error);

	void process();

	ResourceDownloader();
	~ResourceDownloader();
};
