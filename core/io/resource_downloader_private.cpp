/**************************************************************************/
/*  resource_downloader_private.cpp                                       */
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

#include "resource_downloader_private.h"

#include "core/config/project_settings.h"
#include "core/io/file_access_pack.h"
#include "core/io/resource_loader.h"
#include "core/io/resource_uid.h"
#include "core/object/class_db.h"
#include "core/os/os.h"
#include "core/variant/typed_array.h"

String ResourceDownloaderPrivate::_get_cache_path() {
	return OS::get_singleton()->get_user_cache_dir().path_join("downloads");
}

String ResourceDownloaderPrivate::_get_incomplete_cache_path(const String &p_md5_text) {
	return _get_cache_path().path_join(p_md5_text + ".part");
}

String ResourceDownloaderPrivate::_get_incomplete_cache_path(const MD5 &p_md5) {
	return _get_incomplete_cache_path(p_md5.to_string());
}

String ResourceDownloaderPrivate::_get_completed_cache_path(const String &p_md5_text) {
	return _get_cache_path().path_join(p_md5_text);
}

String ResourceDownloaderPrivate::_get_completed_cache_path(const MD5 &p_md5) {
	return _get_completed_cache_path(p_md5.to_string());
}

String ResourceDownloaderPrivate::_get_ranges_cache_path(const String &p_md5_text) {
	return _get_cache_path().path_join(p_md5_text + ".missing");
}

String ResourceDownloaderPrivate::_get_ranges_cache_path(const MD5 &p_md5) {
	return _get_ranges_cache_path(p_md5.to_string());
}

String ResourceDownloaderPrivate::_normalize_path(const String &p_source_path) {
	// TODO: This is identical to `ResourceLoader::_validate_local_path`, so might make sense to share.

	ResourceUID::ID uid = ResourceUID::get_singleton()->text_to_id(p_source_path);
	if (uid != ResourceUID::INVALID_ID) {
		return ResourceUID::get_singleton()->get_id_path(uid);
	} else if (p_source_path.is_relative_path()) {
		return ("res://" + p_source_path).simplify_path();
	} else {
		return ProjectSettings::get_singleton()->localize_path(p_source_path);
	}
}

String ResourceDownloaderPrivate::_remap_path(const String &p_source_path) const {
	String source_path = _normalize_path(p_source_path);

	// TODO: Does this cache have to be cleared when we load new packs?
	AHashMap<String, String>::ConstIterator iter = exported_path_cache.find(source_path);
	if (iter == exported_path_cache.end()) {
		String exported_path = ResourceLoader::path_remap(source_path);
		exported_path = ResourceLoader::import_remap(exported_path);
		iter = exported_path_cache.insert_new(source_path, exported_path);
	}

	return iter->value;
}

ResourceDownloaderPrivate::MD5 ResourceDownloaderPrivate::_get_hash_using_exported_path(const String &p_exported_path) const {
	return MD5(PackedData::get_singleton()->get_file_hash_stored(p_exported_path));
}

ResourceDownloaderPrivate::MD5 ResourceDownloaderPrivate::_get_hash_using_source_path(const String &p_source_path) const {
	return _get_hash_using_exported_path(_remap_path(p_source_path));
}

Ref<ResourceDownloaderPrivate::PendingRequest> ResourceDownloaderPrivate::_find_request(RequestID p_request_id) const {
	const Ref<PendingRequest> *pending = requests.getptr(p_request_id);
	return pending ? *pending : Ref<PendingRequest>();
}

Ref<ResourceDownloaderPrivate::PendingRequest> ResourceDownloaderPrivate::_find_request(const MD5 &p_md5) const {
	const RequestID *request_id = request_ids.getptr(p_md5);
	return request_id ? _find_request(*request_id) : Ref<PendingRequest>();
}

Ref<ResourceDownloaderPrivate::DeferredLoad> ResourceDownloaderPrivate::_find_deferred_load(const String &p_source_path) const {
	const Ref<DeferredLoad> *deferred_load = deferred_loads.getptr(p_source_path);
	return deferred_load ? *deferred_load : Ref<DeferredLoad>();
}

Ref<ResourceDownloaderPrivate::ExplicitDownload> ResourceDownloaderPrivate::_find_explicit_download(const String &p_source_path) const {
	const Ref<ExplicitDownload> *explicit_download = explicit_downloads.getptr(p_source_path);
	return explicit_download ? *explicit_download : Ref<ExplicitDownload>();
}

Error ResourceDownloaderPrivate::_create_request(const String &p_exported_path, const String &p_source_path, const String &p_resource_uid, Ref<PendingRequest> &r_pending_request) {
	if (!PackedData::get_singleton()->is_downloadable(p_exported_path)) {
		return ERR_SKIP;
	}

	int64_t file_size = PackedData::get_singleton()->get_size_stored(p_exported_path);
	const uint8_t *md5_buffer = PackedData::get_singleton()->get_file_hash_stored(p_exported_path);

	Error error = OK;
	Ref<FileAccess> cached_file = _open_cached_file(md5_buffer, file_size, error);
	if (error == OK && cached_file.is_valid()) {
		return ERR_SKIP;
	}

	// TODO: It should be verbose-logged why we're not using the cached file, if it's corrupt.

	MD5 md5(md5_buffer);
	Ref<PendingRequest> pending_request = _find_request(md5);
	if (pending_request.is_valid()) {
		r_pending_request = pending_request;
		return ERR_ALREADY_EXISTS;
	}

	pending_request.instantiate();

	Request request;
	request.resource_uid = p_resource_uid;
	request.source_path = p_source_path;
	request.exported_path = p_exported_path;
	md5.copy_into(request.hash);
	request.size = file_size;
	request.id = next_request_id++;

	if (_read_cached_ranges(md5, file_size, request.missing_ranges) != OK) {
		request.missing_ranges.push_back({ 0, file_size });
	}

	pending_request->request = request;
	pending_request->status = Status::DOWNLOADING;

	request_ids[md5] = request.id;
	requests[request.id] = pending_request;

	r_pending_request = pending_request;

	return OK;
}

Error ResourceDownloaderPrivate::_remove_request(const Request &p_request) {
	bool success = request_ids.erase(MD5(p_request.hash));
	success &= requests.erase(p_request.id);
	ERR_FAIL_COND_V_MSG(!success, FAILED, vformat("Failed to remove download request of file '%s'. This should not happen. Consider reporting this.", p_request.exported_path));
	return OK;
}

Error ResourceDownloaderPrivate::_download_closure_async(const String &p_source_path, Vector<Ref<PendingRequest>> &r_pending_requests) {
	ERR_FAIL_COND_V(provider.is_null(), ERR_UNAVAILABLE);

	Vector<Ref<PendingRequest>> new_pending_requests;
	Vector<Ref<PendingRequest>> all_pending_requests;

	r_pending_requests.clear();

	if (!PackedData::get_singleton()->has_downloadable_files()) {
		return OK;
	}

	String source_path = _normalize_path(p_source_path);
	Vector<PackedData::PackedDependency> dependencies = PackedData::get_singleton()->get_dependency_closure(source_path);

	for (const PackedData::PackedDependency &dependency : dependencies) {
		if (!PackedData::get_singleton()->is_downloadable(dependency.exported_path)) {
			continue;
		}

		// TODO: Is the metadata validation overzealous? Can we guarantee that these will never be invalid somehow?

		int64_t size = PackedData::get_singleton()->get_size_stored(dependency.exported_path);
		if (unlikely(size < 0)) {
			return ERR_FILE_UNRECOGNIZED;
		}

		const uint8_t *hash = PackedData::get_singleton()->get_file_hash_stored(dependency.exported_path);
		if (unlikely(hash == nullptr)) {
			return ERR_FILE_UNRECOGNIZED;
		}

		Ref<PendingRequest> pending_request = _find_request(MD5(hash));
		if (pending_request.is_valid() && pending_request->status == Status::FAILED) {
			return pending_request->error;
		}
	}

	new_pending_requests.reserve_exact(dependencies.size());
	all_pending_requests.reserve_exact(dependencies.size());

	for (const PackedData::PackedDependency &dependency : dependencies) {
		Ref<PendingRequest> pending_request;
		Error error = _create_request(dependency.exported_path, dependency.source_path, dependency.uid, pending_request);
		if (error == ERR_SKIP) {
			continue;
		} else if (error != OK && error != ERR_ALREADY_EXISTS) {
			return error;
		}

		if (error != ERR_ALREADY_EXISTS) {
			new_pending_requests.push_back(pending_request);
		}

		all_pending_requests.push_back(pending_request);
	}

	r_pending_requests = std::move(all_pending_requests);

	if (!new_pending_requests.is_empty()) {
		Vector<Request> new_requests;
		new_requests.reserve_exact(dependencies.size());

		for (const Ref<PendingRequest> &pending : new_pending_requests) {
			new_requests.push_back(pending->request);
		}

		Ref<ResourceProvider> current_provider = provider; // Forces at least one reference.
		Error error = current_provider->download_async(new_requests);
		if (unlikely(error != OK)) {
			for (const Ref<PendingRequest> &pending : new_pending_requests) {
				// TODO: A caller can't really discern whether a non-OK return value will result in a `download_failed` signal or not, which isn't great.
				_fail_download(*pending.ptr(), error);
			}

			return error;
		}
	}

	return OK;
}

Error ResourceDownloaderPrivate::_download_requests_sync(const Vector<Ref<PendingRequest>> &p_pending_requests) {
	ERR_FAIL_COND_V(provider.is_null(), ERR_UNAVAILABLE);

	Vector<Request> eligible;
	eligible.reserve_exact(p_pending_requests.size());

	for (const Ref<PendingRequest> &pending : p_pending_requests) {
		if (unlikely(pending->status == Status::FAILED)) {
			return pending->error;
		} else if (pending->status == Status::DOWNLOADING) {
			eligible.push_back(pending->request);
		}
	}

	if (eligible.is_empty()) {
		return OK;
	}

	Ref<ResourceProvider> current_provider = provider; // Forces at least one reference.
	Error error = current_provider->download_sync(eligible);
	if (error == ERR_UNAVAILABLE) {
		return ERR_UNAVAILABLE;
	}

	bool downloaded = true;
	for (const Ref<PendingRequest> &pending : p_pending_requests) {
		if (unlikely(pending->status != Status::COMPLETED)) {
			downloaded = false;
			error = error == OK ? pending->error : error;
		}
	}

	if (unlikely(error != OK)) {
		return error;
	}

	if (unlikely(!downloaded)) {
		return FAILED;
	}

	return OK;
}

void ResourceDownloaderPrivate::_fail_download(PendingRequest &p_pending_request, Error error) {
	p_pending_request.status = Status::FAILED;
	p_pending_request.error = error;
	p_pending_request.file.unref();
}

Error ResourceDownloaderPrivate::_update_explicit_download_status(const String &p_source_path, Status &r_status) {
	r_status = Status::INVALID;

	Ref<ExplicitDownload> explicit_download = _find_explicit_download(p_source_path);
	if (unlikely(explicit_download.is_null())) {
		return ERR_DOES_NOT_EXIST;
	}

	return _update_explicit_download_status(explicit_download, r_status);
}

Error ResourceDownloaderPrivate::_update_explicit_download_status(const Ref<ExplicitDownload> &p_explicit_download, Status &r_status) {
	r_status = Status::COMPLETED;

	if (p_explicit_download->error != OK) {
		r_status = Status::FAILED;
		return p_explicit_download->error;
	}

	for (const Ref<PendingRequest> &pending : p_explicit_download->awaited_requests) {
		if (pending->status == Status::DOWNLOADING) {
			r_status = Status::DOWNLOADING;
		} else if (pending->status == Status::FAILED) {
			r_status = Status::FAILED;
			p_explicit_download->error = pending->error;
			return p_explicit_download->error;
		}
	}

	return OK;
}

Error ResourceDownloaderPrivate::_write_chunk(PendingRequest &p_pending_request, int64_t p_position, const Vector<uint8_t> &p_bytes) {
	// TODO: This method needs error messages for all its errors.
	// TODO: This method doesn't currently forward most of its errors to the caller. Should it?

	Error error = OK;

	// Steal the file handle temporarily, so we get a fresh start if there are any problems here.
	Ref<FileAccess> incomplete_file = std::move(p_pending_request.file);

	String md5_text = String::md5(p_pending_request.request.hash);
	String incomplete_cache_path = _get_incomplete_cache_path(md5_text);
	String ranges_path = _get_ranges_cache_path(md5_text);

	Vector<Range> &missing_ranges = p_pending_request.request.missing_ranges;

	if (incomplete_file.is_null()) {
		if (missing_ranges.size() == 1 && missing_ranges[0].get_length() == p_pending_request.request.size) {
			error = DirAccess::make_dir_recursive_absolute(incomplete_cache_path.get_base_dir());
			ERR_FAIL_COND_V(error != OK, ERR_FILE_CANT_OPEN);

			incomplete_file = FileAccess::open(incomplete_cache_path, FileAccess::WRITE_READ, &error);
			ERR_FAIL_COND_V(error != OK, ERR_FILE_CANT_OPEN);
		} else {
			incomplete_file = FileAccess::open(incomplete_cache_path, FileAccess::READ_WRITE, &error);
			ERR_FAIL_COND_V(error != OK, ERR_FILE_CANT_OPEN);
		}
	}

	incomplete_file->seek(p_position);
	ERR_FAIL_COND_V(incomplete_file->get_error() != OK, ERR_FILE_CANT_WRITE);

	bool success = incomplete_file->store_buffer(p_bytes);
	ERR_FAIL_COND_V(!success, ERR_FILE_CANT_WRITE);

	Range range(p_position, p_bytes.size());
	int64_t index = missing_ranges.span().bisect(range, true);

	if (index > 0) {
		Range prev = missing_ranges[index - 1];
		if (range.intersects(prev)) {
			missing_ranges.write[index - 1].end = range.begin;
			if (prev.end > range.end) {
				prev.begin = range.end;
				missing_ranges.insert(index, prev);
			}
		}
	}

	while (index < missing_ranges.size() && range.encloses(missing_ranges[index])) {
		missing_ranges.remove_at(index);
	}

	if (index < missing_ranges.size() && range.intersects(missing_ranges[index])) {
		missing_ranges.write[index].begin = range.end;
	}

	if (missing_ranges.is_empty()) {
		incomplete_file->close();

		DirAccess::remove_absolute(ranges_path);

		error = _validate_file_integrity_uncached(incomplete_cache_path, p_pending_request.request.size, md5_text);
		ERR_FAIL_COND_V_MSG(error != OK, error, vformat("Unable to complete download of '%s', checksum validation failed.", p_pending_request.request.exported_path));

		String completed_cache_path = _get_completed_cache_path(md5_text);
		error = DirAccess::make_dir_recursive_absolute(completed_cache_path.get_base_dir());
		ERR_FAIL_COND_V(error != OK, ERR_FILE_CANT_OPEN);

		error = DirAccess::rename_absolute(incomplete_cache_path, completed_cache_path);
		ERR_FAIL_COND_V(error != OK, ERR_FILE_CANT_WRITE);

		file_integrity_cache.erase(incomplete_cache_path);
		file_integrity_cache.erase(completed_cache_path);

		p_pending_request.status = Status::COMPLETED;
	} else {
		incomplete_file->flush();

		success = false;

		Ref<FileAccess> ranges_file = FileAccess::open(ranges_path, FileAccess::WRITE, &error);
		if (likely(error == OK)) {
			TypedArray<Dictionary> ranges;
			ranges.reserve(missing_ranges.size());
			for (const Range &missing_range : missing_ranges) {
				ranges.push_back((Dictionary)missing_range);
			}

			success = ranges_file->store_var(ranges);
		}

		if (unlikely(!success)) {
			WARN_PRINT(vformat("Failed to store missing ranges for '%s' while writing chunk. Future resuming will download more than necessary.", p_pending_request.request.exported_path));
		}
	}

	// Now restore the file handle, since we made it here without any errors.
	p_pending_request.file = std::move(incomplete_file);

	return OK;
}

Error ResourceDownloaderPrivate::_validate_file_integrity(const String &p_cache_path, int64_t p_expected_size, const String &p_expected_md5) const {
	AHashMap<String, Error>::ConstIterator iter = file_integrity_cache.find(p_cache_path);
	if (iter == file_integrity_cache.end()) {
		Error error = _validate_file_integrity_uncached(p_cache_path, p_expected_size, p_expected_md5);
		iter = file_integrity_cache.insert_new(p_cache_path, error);
	}

	return iter->value;
}

Error ResourceDownloaderPrivate::_validate_file_integrity_uncached(const String &p_cache_path, int64_t p_expected_size, const String &p_expected_md5) const {
	Error error = OK;
	Ref<FileAccess> file = FileAccess::open(p_cache_path, FileAccess::READ, &error);
	if (unlikely(error != OK)) {
		return error;
	}

	if ((int64_t)file->get_length() != p_expected_size) {
		return ERR_FILE_CORRUPT;
	}

	// TODO: Check how hot this path is. The extra file open from `get_md5` might warrant inlining it here.
	if (FileAccess::get_md5(p_cache_path) != p_expected_md5) {
		return ERR_FILE_CORRUPT;
	}

	return OK;
}

Error ResourceDownloaderPrivate::_read_cached_ranges(const MD5 &p_md5, int64_t p_expected_size, Vector<Range> &r_missing_ranges) {
	Error error = OK;

	String ranges_path = _get_ranges_cache_path(p_md5);
	Ref<FileAccess> ranges_file = FileAccess::open(ranges_path, FileAccess::READ | FileAccess::SKIP_PACK, &error);
	if (error != OK) {
		return error;
	}

	String incomplete_cache_path = _get_incomplete_cache_path(p_md5);
	if (!FileAccess::exists(incomplete_cache_path)) {
		ranges_file->close();
		RETURN_IF_ERROR(DirAccess::remove_absolute(ranges_path));
		return ERR_FILE_MISSING_DEPENDENCIES;
	}

	Variant missing_ranges_var = ranges_file->get_var();
	if (unlikely(missing_ranges_var.get_type() != Variant::ARRAY)) {
		return ERR_FILE_CORRUPT;
	}

	Array missing_ranges = missing_ranges_var;
	if (missing_ranges.is_empty() || missing_ranges.get_typed_builtin() != Variant::DICTIONARY) {
		return ERR_FILE_CORRUPT;
	}

	Vector<Range> result;
	result.reserve_exact(missing_ranges.size());

	for (int i = 0; i < missing_ranges.size(); i++) {
		Variant dict_var = missing_ranges[i];
		if (unlikely(dict_var.get_type() != Variant::DICTIONARY)) {
			return ERR_FILE_CORRUPT;
		}

		Dictionary dict = dict_var;
		if (unlikely(!dict.has("position") || !dict.has("length"))) {
			return ERR_FILE_CORRUPT;
		}

		Variant position_var = dict["position"];
		if (unlikely(position_var.get_type() != Variant::INT)) {
			return ERR_FILE_CORRUPT;
		}

		Variant length_var = dict["length"];
		if (unlikely(length_var.get_type() != Variant::INT)) {
			return ERR_FILE_CORRUPT;
		}

		int64_t position = position_var;
		int64_t length = length_var;
		if (unlikely(position < 0 || length < 1 || length > p_expected_size - position)) {
			return ERR_FILE_CORRUPT;
		}

		if (i > 0 && unlikely(position <= result[i - 1].end)) {
			return ERR_FILE_CORRUPT;
		}

		result.push_back(Range(position, length));
	}

	r_missing_ranges = std::move(result);

	return OK;
}

void ResourceDownloaderPrivate::_clear_requests() {
	for (uint32_t i = 0; i < requests.size();) {
		const KeyValue<RequestID, Ref<PendingRequest>> &kv = requests.get_by_index(i);
		Ref<PendingRequest> pending = kv.value;

		if (pending->status == Status::COMPLETED || pending->status == Status::FAILED) {
			_remove_request(pending->request);
		} else {
			i++;
		}
	}
}

void ResourceDownloaderPrivate::_flush_explicit_downloads() {
	LocalVector<Ref<ExplicitDownload>> eligible;

	for (const KeyValue<String, Ref<ExplicitDownload>> &kv : explicit_downloads) {
		Ref<ExplicitDownload> pending = kv.value;

		Status status = Status::INVALID;
		_update_explicit_download_status(pending, status);

		if (status == Status::COMPLETED || status == Status::FAILED) {
			eligible.push_back(pending);
		}
	}

	for (const Ref<ExplicitDownload> &explicit_download : eligible) {
		explicit_downloads.erase(explicit_download->source_path);

		if (explicit_download->error == OK) {
			interface->_notify_download_completed(explicit_download->source_path);
		} else {
			interface->_notify_download_failed(explicit_download->source_path, explicit_download->error);
		}
	}
}

void ResourceDownloaderPrivate::_flush_deferred_loads() {
	LocalVector<Ref<DeferredLoad>> eligible;

	for (const KeyValue<String, Ref<DeferredLoad>> &kv : deferred_loads) {
		Status status = Status::INVALID;
		Error error = _update_deferred_load_status(kv.value, status);
		if (error == OK && status == Status::COMPLETED) {
			eligible.push_back(kv.value);
		}
	}

	for (Ref<DeferredLoad> &deferred_load : eligible) {
		_flush_deferred_load(deferred_load);
	}
}

void ResourceDownloaderPrivate::_flush_deferred_load(Ref<DeferredLoad> &p_deferred_load) {
	p_deferred_load->resuming = true;

	while (p_deferred_load->deferral_count > 0) {
		Error error = ResourceLoader::load_threaded_request(p_deferred_load->source_path, p_deferred_load->type_hint, p_deferred_load->use_sub_threads, p_deferred_load->cache_mode);
		if (error == OK) {
			p_deferred_load->deferral_count--;
		} else {
			p_deferred_load->error = error;
			break;
		}
	}

	p_deferred_load->resuming = false;

	if (p_deferred_load->deferral_count == 0) {
		deferred_loads.erase(p_deferred_load->source_path);
	}
}

Error ResourceDownloaderPrivate::_download_file_sync(const String &p_exported_path) {
	Ref<PendingRequest> pending;
	Error create_error = _create_request(p_exported_path, String(), String(), pending);
	if (create_error == ERR_SKIP) {
		return OK;
	} else if (create_error != OK && create_error != ERR_ALREADY_EXISTS) {
		return create_error;
	}

	Error download_error = _download_requests_sync({ pending });

	if (create_error != ERR_ALREADY_EXISTS) {
		if (pending->status == Status::DOWNLOADING) {
			// Another download could be awaiting our newly created request at this point, so let them know it failed.
			_fail_download(*pending.ptr(), download_error);
		}

		_remove_request(pending->request);
	}

	return download_error;
}

Error ResourceDownloaderPrivate::_begin_deferred_load(const String &p_source_path, const String &p_type_hint, bool p_use_sub_threads, ResourceLoader::CacheMode p_cache_mode, bool &r_deferred) {
	r_deferred = false;

	Ref<DeferredLoad> deferred_load = _find_deferred_load(p_source_path);
	if (deferred_load.is_null()) {
		Vector<Ref<PendingRequest>> pending_requests;
		RETURN_IF_ERROR(_download_closure_async(p_source_path, pending_requests));

		if (pending_requests.is_empty()) {
			return OK;
		}

		deferred_load.instantiate();
		deferred_load->source_path = p_source_path;
		deferred_load->type_hint = p_type_hint;
		deferred_load->use_sub_threads = p_use_sub_threads;
		deferred_load->cache_mode = p_cache_mode;
		deferred_load->awaited_requests = pending_requests;

		deferred_loads.insert(p_source_path, deferred_load);
	}

	if (!deferred_load->resuming) {
		deferred_load->deferral_count++;
		r_deferred = true;
	}

	return OK;
}

Error ResourceDownloaderPrivate::_update_deferred_load_status(const String &p_source_path, Status &r_status) {
	r_status = Status::INVALID;

	Ref<DeferredLoad> deferred_load = _find_deferred_load(p_source_path);
	if (unlikely(deferred_load.is_null())) {
		return ERR_DOES_NOT_EXIST;
	}

	return _update_deferred_load_status(deferred_load, r_status);
}

Error ResourceDownloaderPrivate::_update_deferred_load_status(const Ref<DeferredLoad> &p_deferred_load, Status &r_status) {
	r_status = Status::COMPLETED;

	if (p_deferred_load->error != OK) {
		r_status = Status::FAILED;
		return p_deferred_load->error;
	}

	for (const Ref<PendingRequest> &pending : p_deferred_load->awaited_requests) {
		if (pending->status == Status::DOWNLOADING) {
			r_status = Status::DOWNLOADING;
		} else if (pending->status == Status::FAILED) {
			r_status = Status::FAILED;
			p_deferred_load->error = pending->error;
			return p_deferred_load->error;
		}
	}

	return OK;
}

Error ResourceDownloaderPrivate::_try_finish_deferred_load(const String &p_source_path) {
	Status status = Status::INVALID;

	Ref<DeferredLoad> deferred_load = _find_deferred_load(p_source_path);
	if (unlikely(deferred_load.is_null())) {
		return OK;
	}

	_update_deferred_load_status(deferred_load, status);

	if (status == Status::DOWNLOADING) {
		Error error = _download_requests_sync(deferred_load->awaited_requests);

		_update_deferred_load_status(deferred_load, status);

		if (status == Status::DOWNLOADING) {
			return error == ERR_UNAVAILABLE ? ERR_BUSY : error;
		}
	}

	if (status == Status::COMPLETED) {
		_flush_deferred_load(deferred_load);
		if (deferred_load->error == OK) {
			return OK;
		}
	}

	if (--deferred_load->deferral_count == 0) {
		deferred_loads.erase(p_source_path);
	}

	return deferred_load->error;
}

Ref<FileAccess> ResourceDownloaderPrivate::_open_cached_file(const uint8_t *p_md5_buffer, int64_t p_expected_size, Error &r_error) {
	r_error = FAILED;
	ERR_FAIL_NULL_V(p_md5_buffer, Ref<FileAccess>());

	String md5_text = String::md5(p_md5_buffer);
	String cache_path = _get_completed_cache_path(md5_text);

	r_error = _validate_file_integrity(cache_path, p_expected_size, md5_text);
	if (unlikely(r_error != OK)) {
		return Ref<FileAccess>();
	}

	return FileAccess::open(cache_path, FileAccess::READ | FileAccess::SKIP_PACK, &r_error);
}

Error ResourceDownloaderPrivate::download_closure_async(const String &p_source_path) {
	Ref<ExplicitDownload> explicit_download = _find_explicit_download(p_source_path);
	if (explicit_download.is_null()) {
		Vector<Ref<PendingRequest>> pending_requests;
		RETURN_IF_ERROR(_download_closure_async(p_source_path, pending_requests));

		explicit_download.instantiate();
		explicit_download->source_path = p_source_path;
		explicit_download->awaited_requests = pending_requests;

		explicit_downloads.insert(p_source_path, explicit_download);
	}

	return OK;
}

Error ResourceDownloaderPrivate::download_closure_sync(const String &p_source_path) {
	// TODO
	return ERR_UNAVAILABLE;
}

Error ResourceDownloaderPrivate::download_file_async(const String &p_source_path) {
	// TODO
	return ERR_UNAVAILABLE;
}

Error ResourceDownloaderPrivate::download_file_sync(const String &p_source_path) {
	// TODO
	return ERR_UNAVAILABLE;
}

Error ResourceDownloaderPrivate::write_chunk(RequestID p_request_id, int64_t p_position, const Vector<uint8_t> &p_bytes) {
	// TODO: This method needs error messages for all its errors.

	Ref<PendingRequest> pending = _find_request(p_request_id);
	ERR_FAIL_COND_V(pending.is_null(), ERR_DOES_NOT_EXIST);
	ERR_FAIL_COND_V(pending->status != Status::DOWNLOADING, ERR_UNAVAILABLE);
	ERR_FAIL_COND_V(p_position < 0 || p_position + p_bytes.size() > pending->request.size, ERR_INVALID_PARAMETER);

	if (p_bytes.is_empty() && pending->request.size > 0) {
		return OK;
	}

	Error error = _write_chunk(*pending.ptr(), p_position, p_bytes);
	if (unlikely(error != OK)) {
		_fail_download(*pending.ptr(), error);
		return error;
	}

	return OK;
}

Error ResourceDownloaderPrivate::fail_download(RequestID p_request_id, Error error) {
	ERR_FAIL_COND_V(error <= OK || error >= ERR_MAX, ERR_INVALID_PARAMETER);

	Ref<PendingRequest> pending = _find_request(p_request_id);
	ERR_FAIL_COND_V(pending.is_null(), ERR_DOES_NOT_EXIST);
	ERR_FAIL_COND_V(pending->status != Status::DOWNLOADING, ERR_UNAVAILABLE);

	_fail_download(*pending.ptr(), error);

	return OK;
}

Ref<FileAccess> ResourceDownloaderPrivate::open_cached_file(const String &p_exported_path, Error &r_error) {
	r_error = OK;

	int64_t file_size = PackedData::get_singleton()->get_size_stored(p_exported_path);
	if (unlikely(file_size < 0)) {
		r_error = ERR_INVALID_PARAMETER;
		return Ref<FileAccess>();
	}

	const uint8_t *md5_buffer = PackedData::get_singleton()->get_file_hash_stored(p_exported_path);
	if (unlikely(md5_buffer == nullptr)) {
		r_error = ERR_INVALID_PARAMETER;
		return Ref<FileAccess>();
	}

	return _open_cached_file(md5_buffer, file_size, r_error);
}

void ResourceDownloaderPrivate::process() {
	Ref<ResourceProvider> current_provider = provider; // Forces at least one reference.
	if (likely(current_provider.is_valid())) {
		current_provider->process();
	}

	_clear_requests();
	_flush_explicit_downloads();
	_flush_deferred_loads();
}
