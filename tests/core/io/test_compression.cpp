/**************************************************************************/
/*  test_compression.cpp                                                  */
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

#include "tests/test_macros.h"

TEST_FORCE_LINK(test_compression)

#include "core/io/compression.h"

#include <zlib.h>

namespace TestCompression {

const String hello = "Hello World!!!";

// 'A' * 8192 + 'B' * 8192 + 'C' * 8192 + 'D' * 8192 + 'E' * 17 (32785 bytes).
static const uint8_t brotli_multi_chunk[] = {
	0x1b, 0x10, 0x80, 0xf8, 0x05, 0x6e, 0xc0, 0xf6, 0x46, 0x95, 0x12, 0x8f, 0x15, 0x00, 0x08, 0xcc,
	0xbd, 0x00, 0xe0, 0xdc, 0x0b, 0x00, 0xcd, 0xbd, 0x00, 0xc8, 0xdc, 0x0b, 0x80, 0xe1, 0x01
};

TEST_CASE("[Compression] Brotli decompress_dynamic") {
	constexpr int64_t expected_size = 32785;

	SUBCASE("Truncated stream returns Z_DATA_ERROR without hanging") {
		// 19 bytes: emits 8192 bytes leaving avail_out == 8192 before NEEDS_MORE_INPUT.
		// 30 bytes: missing only the final byte.
		const size_t trunc_lens[] = { 1, 19, sizeof(brotli_multi_chunk) - 1 };
		for (size_t trunc_len : trunc_lens) {
			Vector<uint8_t> dst;
			ERR_PRINT_OFF;
			int ret = Compression::decompress_dynamic(&dst, -1, brotli_multi_chunk, trunc_len, Compression::MODE_BROTLI);
			ERR_PRINT_ON;
			CHECK(ret == Z_DATA_ERROR);
		}
	}

	SUBCASE("Valid multi-chunk stream crossing 16KB boundaries") {
		Vector<uint8_t> dst;
		int ret = Compression::decompress_dynamic(&dst, -1, brotli_multi_chunk, sizeof(brotli_multi_chunk), Compression::MODE_BROTLI);
		CHECK(ret == Z_OK);

		Vector<uint8_t> expected;
		expected.resize(expected_size);
		uint8_t *w = expected.ptrw();
		memset(w, 'A', 8192);
		memset(w + 8192, 'B', 8192);
		memset(w + 16384, 'C', 8192);
		memset(w + 24576, 'D', 8192);
		memset(w + 32768, 'E', 17);

		REQUIRE(dst.size() == expected.size());
		CHECK(memcmp(dst.ptr(), expected.ptr(), expected.size()) == 0);
	}

	SUBCASE("Output exceeding p_max_dst_size returns Z_BUF_ERROR") {
		Vector<uint8_t> dst;
		ERR_PRINT_OFF;
		int ret = Compression::decompress_dynamic(&dst, expected_size - 1, brotli_multi_chunk, sizeof(brotli_multi_chunk), Compression::MODE_BROTLI);
		ERR_PRINT_ON;
		CHECK(ret == Z_BUF_ERROR);
	}
}

} // namespace TestCompression
