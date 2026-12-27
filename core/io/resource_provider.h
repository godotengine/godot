/**************************************************************************/
/*  resource_provider.h                                                   */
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

#include "core/object/ref_counted.h"

class ResourceProvider : public RefCounted {
	GDCLASS(ResourceProvider, RefCounted);

public:
	using RequestID = uint64_t;

	struct Range {
		int64_t begin = 0;
		int64_t end = 0;

		int64_t get_position() const { return begin; }
		int64_t get_length() const { return end - begin; }

		bool intersects(const Range &p_other) const {
			return MAX(begin, p_other.begin) < MIN(end, p_other.end);
		}

		bool encloses(const Range &p_other) const {
			return begin <= p_other.begin && end >= p_other.end;
		}

		bool operator<(const Range &p_other) const {
			return begin < p_other.begin;
		}

		explicit operator Dictionary() const;

		Range(int64_t p_position, int64_t p_length) : begin(p_position), end(p_position + p_length) {}
	};

	struct Request {
		Vector<Range> missing_ranges;
		String resource_uid;
		String source_path;
		String exported_path;
		uint8_t hash[16] = {};
		int64_t size = 0;
		RequestID id = 0;

		explicit operator Dictionary() const;
	};

public:
	virtual Error download_async(const Vector<Request> &p_requests) = 0;
	virtual Error download_sync(const Vector<Request> &p_requests) { return ERR_UNAVAILABLE; }

	virtual void process() {}
};
