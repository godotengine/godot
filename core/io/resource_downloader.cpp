/**************************************************************************/
/*  resource_downloader.cpp                                               */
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

#include "resource_downloader.h"

#include "core/io/resource_downloader_private.h"
#include "core/object/callable_mp.h"
#include "core/object/class_db.h"
#include "core/object/script_language.h"

void ResourceDownloader::_bind_methods() {
	ClassDB::bind_method(D_METHOD("set_provider", "provider"), &ResourceDownloader::set_provider);
	ClassDB::bind_method(D_METHOD("get_provider"), &ResourceDownloader::get_provider);
	ClassDB::bind_method(D_METHOD("download_closure_async", "path"), &ResourceDownloader::download_closure_async);
	ClassDB::bind_method(D_METHOD("download_closure_sync", "path"), &ResourceDownloader::download_closure_sync);
	ClassDB::bind_method(D_METHOD("download_file_async", "path"), &ResourceDownloader::download_file_async);
	ClassDB::bind_method(D_METHOD("download_file_sync", "path"), &ResourceDownloader::download_file_sync);
	ClassDB::bind_method(D_METHOD("fail_download", "request_id", "error"), &ResourceDownloader::fail_download);
	ClassDB::bind_method(D_METHOD("write_chunk", "request_id", "position", "bytes"), &ResourceDownloader::write_chunk);

	ADD_SIGNAL(MethodInfo("download_completed", PropertyInfo(Variant::STRING, "path")));
	ADD_SIGNAL(MethodInfo("download_failed", PropertyInfo(Variant::STRING, "path"), PropertyInfo(Variant::INT, "error")));
}

void ResourceDownloader::_thread_main(void *p_userdata) {
	Thread::set_name("ResourceDownloader");

	ResourceDownloader *self = static_cast<ResourceDownloader *>(p_userdata);

	while (self->thread_loop.is_set()) {
		self->command_pending.wait();

		if (likely(self->thread_loop.is_set())) {
			self->command_queue.flush_all();
		}
	}
}

void ResourceDownloader::_try_start_thread() const {
	if (unlikely(thread_loop.set_if_clear())) {
		thread.start(&ResourceDownloader::_thread_main, (void *)this);
	}
}

void ResourceDownloader::_process() {
	process_pending.clear();
	impl->process();
}

Error ResourceDownloader::_download_file_sync(const String &p_exported_path) {
	return _do_sync([&]() {
		return impl->_download_file_sync(p_exported_path);
	});
}

Error ResourceDownloader::_begin_deferred_load(const String &p_source_path, const String &p_type_hint, bool p_use_sub_threads, CacheMode p_cache_mode, bool &r_deferred) {
	return _do_sync([&]() {
		return impl->_begin_deferred_load(p_source_path, p_type_hint, p_use_sub_threads, p_cache_mode, r_deferred);
	});
}

Error ResourceDownloader::_update_deferred_load_status(const String &p_source_path, Status &r_status) {
	return _do_sync([&]() {
		return impl->_update_deferred_load_status(p_source_path, r_status);
	});
}

Error ResourceDownloader::_try_finish_deferred_load(const String &p_source_path) {
	return _do_sync([&]() {
		return impl->_try_finish_deferred_load(p_source_path);
	});
}

Ref<FileAccess> ResourceDownloader::_open_cached_file(const uint8_t *p_md5_buffer, int64_t p_expected_size, Error &r_error) {
	return _do_sync([&]() {
		return impl->_open_cached_file(p_md5_buffer, p_expected_size, r_error);
	});
}

void ResourceDownloader::_notify_download_completed(const String &p_source_path) {
	if (!Thread::is_main_thread()) {
		callable_mp(this, &ResourceDownloader::_notify_download_completed).call_deferred(p_source_path);
	} else {
		emit_signal(SNAME("download_completed"), p_source_path);
	}
}

void ResourceDownloader::_notify_download_failed(const String &p_source_path, Error p_error) {
	if (!Thread::is_main_thread()) {
		callable_mp(this, &ResourceDownloader::_notify_download_failed).call_deferred(p_source_path);
	} else {
		emit_signal(SNAME("download_failed"), p_source_path, p_error);
	}
}

void ResourceDownloader::set_provider(const Ref<ResourceProvider> &p_provider) {
	_do_async(impl, &ResourceDownloaderPrivate::set_provider, p_provider);
}

Ref<ResourceProvider> ResourceDownloader::get_provider() const {
	return _do_sync([&]() {
		return impl->get_provider();
	});
}

Error ResourceDownloader::download_closure_async(const String &p_source_path) {
	return _do_sync([&]() {
		return impl->download_closure_async(p_source_path);
	});
}

Error ResourceDownloader::download_closure_sync(const String &p_source_path) {
	return _do_sync([&]() {
		return impl->download_closure_sync(p_source_path);
	});
}

Error ResourceDownloader::download_file_async(const String &p_source_path) {
	return _do_sync([&]() {
		return impl->download_file_async(p_source_path);
	});
}

Error ResourceDownloader::download_file_sync(const String &p_source_path) {
	return _do_sync([&]() {
		return impl->download_file_sync(p_source_path);
	});
}

Error ResourceDownloader::write_chunk(RequestID p_request_id, int64_t p_position, const Vector<uint8_t> &p_bytes) {
	return _do_sync([&]() {
		return impl->write_chunk(p_request_id, p_position, p_bytes);
	});
}

Error ResourceDownloader::fail_download(RequestID p_request_id, Error error) {
	return _do_sync([&]() {
		return impl->fail_download(p_request_id, error);
	});
}

Ref<FileAccess> ResourceDownloader::open_cached_file(const String &p_exported_path, Error &r_error) {
	return _do_sync([&]() {
		return impl->open_cached_file(p_exported_path, r_error);
	});
}

void ResourceDownloader::process() {
	if (process_pending.set_if_clear()) {
		_do_async(this, &ResourceDownloader::_process);
	}
}

ResourceDownloader::ResourceDownloader() {
	singleton = this;
	impl = memnew(ResourceDownloaderPrivate(this));
}

ResourceDownloader::~ResourceDownloader() {
	// TODO: This can cause flushing of commands in `unregister_core_types`, which is way too late if we're hoping to host script providers.

	if (thread_loop.clear_if_set()) {
		command_pending.post();
		thread.wait_to_finish();
	}

	memdelete(impl);
	singleton = nullptr;
}
