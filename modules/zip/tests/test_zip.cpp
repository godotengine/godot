/**************************************************************************/
/*  test_zip.cpp                                                          */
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

#include "test_zip.h"

namespace TestZip {

void check_file_size(const String &p_path, int p_expected_size) {
	Ref<FileAccess> f = FileAccess::open(p_path, FileAccess::READ);
	CHECK(f.is_valid());
	CHECK(f->get_length() == p_expected_size);
}

void write_zip(const String &p_path, const Vector<Pair<String, String>> &p_entries) {
	Ref<ZIPPacker> packer;
	packer.instantiate();
	REQUIRE(packer->open(p_path, ZIPPacker::APPEND_CREATE) == OK);
	for (const Pair<String, String> &entry : p_entries) {
		REQUIRE(packer->start_file(entry.first) == OK);
		REQUIRE(packer->write_file(entry.second.to_utf8_buffer()) == OK);
		REQUIRE(packer->close_file() == OK);
	}
	REQUIRE(packer->close() == OK);
}

} // namespace TestZip
