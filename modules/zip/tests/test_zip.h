/**************************************************************************/
/*  test_zip.h                                                            */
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

#include "../zip_packer.h"
#include "../zip_reader.h"

#include "core/templates/pair.h"
#include "tests/test_macros.h"
#include "tests/test_utils.h"

namespace TestZip {

void check_file_size(const String &p_path, int p_expected_size);
void write_zip(const String &p_path, const Vector<Pair<String, String>> &p_entries);

TEST_CASE("[ZIPPacker] default compression") {
	const String path = TestUtils::get_temp_path("compressed.zip");
	Ref<ZIPPacker> packer;
	packer.instantiate();
	Error open_result = packer->open(path, ZIPPacker::APPEND_CREATE);
	CHECK(open_result == OK);
	Error start_file_result = packer->start_file("demo.txt");
	CHECK(start_file_result == OK);
	String text = "hello world!";
	Error write_file_result = packer->write_file(text.to_utf8_buffer());
	CHECK(write_file_result == OK);
	Error close_file_result = packer->close_file();
	CHECK(close_file_result == OK);
	Error close_result = packer->close();
	CHECK(close_result == OK);
	check_file_size(path, 128);
}

TEST_CASE("[ZIPPacker] no compression") {
	const String path = TestUtils::get_temp_path("uncompressed.zip");
	Ref<ZIPPacker> packer;
	packer.instantiate();
	Error open_result = packer->open(path, ZIPPacker::APPEND_CREATE);
	CHECK(open_result == OK);
	packer->set_compression_level(ZIPPacker::COMPRESSION_NONE);
	Error start_file_result = packer->start_file("demo.txt");
	CHECK(start_file_result == OK);
	String text = "hello world!";
	Error write_file_result = packer->write_file(text.to_utf8_buffer());
	CHECK(write_file_result == OK);
	Error close_file_result = packer->close_file();
	CHECK(close_file_result == OK);
	Error close_result = packer->close();
	CHECK(close_result == OK);
	check_file_size(path, 126);
}

TEST_CASE("[ZIPReader] read files") {
	String test_data = String("modules/zip/tests/data/").path_join("test.zip");
	Ref<ZIPReader> reader;
	reader.instantiate();
	Error open_result = reader->open(test_data);
	CHECK(open_result == OK);

	const String hello_path = "hello.txt";
	const String world_path = "world.txt";
	PackedStringArray expected_files;
	expected_files.push_back(hello_path);
	expected_files.push_back(world_path);
	CHECK(reader->get_files() == expected_files);

	const String expected_hello_text = "hello world!";
	const String expected_world_text = "game over!";
	PackedByteArray hello_bytes = reader->read_file(hello_path, false);
	PackedByteArray world_bytes = reader->read_file(world_path, true);
	CHECK(hello_bytes == expected_hello_text.to_utf8_buffer());
	CHECK(world_bytes == expected_world_text.to_utf8_buffer());

	CHECK(reader->get_compression_level(hello_path, true) == 6);
	CHECK(reader->get_compression_level(world_path, false) == 9);
}

TEST_CASE("[ZIPReader] reopen with a different zip") {
	const String first_path = TestUtils::get_temp_path("reopen_first.zip");
	const String second_path = TestUtils::get_temp_path("reopen_second.zip");
	write_zip(first_path, { { "shared.txt", "first" }, { "only_first.txt", "extra" } });
	write_zip(second_path, { { "shared.txt", "second" } });

	Ref<ZIPReader> reader;
	reader.instantiate();
	REQUIRE(reader->open(first_path) == OK);
	CHECK(reader->read_file("shared.txt", true) == String("first").to_utf8_buffer());

	// Opening a second zip with the same reader must not reuse the first zip's entries.
	REQUIRE(reader->open(second_path) == OK);
	CHECK(reader->read_file("shared.txt", true) == String("second").to_utf8_buffer());
	CHECK_FALSE(reader->file_exists("only_first.txt", true));
	CHECK(reader->get_compression_level("only_first.txt", true) == -1);
	ERR_PRINT_OFF;
	CHECK(reader->read_file("only_first.txt", true).is_empty());
	ERR_PRINT_ON;
}

TEST_CASE("[ZIPReader] lookups of missing and differently-cased paths") {
	const String path = TestUtils::get_temp_path("lookups.zip");
	write_zip(path, { { "hello.txt", "hello world!" } });

	Ref<ZIPReader> reader;
	reader.instantiate();
	REQUIRE(reader->open(path) == OK);

	SUBCASE("Missing path is not found") {
		CHECK_FALSE(reader->file_exists("missing.txt", true));
		CHECK_FALSE(reader->file_exists("missing.txt", false));
		CHECK(reader->get_compression_level("missing.txt", true) == -1);
		CHECK(reader->get_compression_level("missing.txt", false) == -1);
		ERR_PRINT_OFF;
		CHECK(reader->read_file("missing.txt", true).is_empty());
		CHECK(reader->read_file("missing.txt", false).is_empty());
		ERR_PRINT_ON;
	}

	SUBCASE("Case-sensitive lookups need an exact match") {
		CHECK(reader->file_exists("hello.txt", true));
		CHECK_FALSE(reader->file_exists("HELLO.TXT", true));
		CHECK(reader->get_compression_level("HELLO.TXT", true) == -1);
		ERR_PRINT_OFF;
		CHECK(reader->read_file("HELLO.TXT", true).is_empty());
		ERR_PRINT_ON;
	}

	SUBCASE("Case-insensitive lookups ignore case") {
		CHECK(reader->file_exists("HELLO.TXT", false));
		CHECK(reader->get_compression_level("HELLO.TXT", false) != -1);
		CHECK(reader->read_file("HELLO.TXT", false) == String("hello world!").to_utf8_buffer());
	}
}

TEST_CASE("[ZIPReader] duplicate paths resolve to the first entry") {
	const String path = TestUtils::get_temp_path("duplicates.zip");
	write_zip(path, { { "dup.txt", "first" }, { "dup.txt", "second" } });

	Ref<ZIPReader> reader;
	reader.instantiate();
	REQUIRE(reader->open(path) == OK);
	CHECK(reader->get_files().size() == 2);
	CHECK(reader->read_file("dup.txt", true) == String("first").to_utf8_buffer());
	CHECK(reader->read_file("dup.txt", false) == String("first").to_utf8_buffer());
}

TEST_CASE("[ZIPReader] empty zip") {
	const String path = TestUtils::get_temp_path("empty.zip");
	write_zip(path, {});

	Ref<ZIPReader> reader;
	reader.instantiate();
	REQUIRE(reader->open(path) == OK);
	CHECK(reader->get_files().is_empty());
	CHECK_FALSE(reader->file_exists("anything.txt", true));
	CHECK_FALSE(reader->file_exists("anything.txt", false));
}

} // namespace TestZip
