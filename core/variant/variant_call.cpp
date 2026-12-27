/**************************************************************************/
/*  variant_call.cpp                                                      */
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

#include "core/debugger/engine_debugger.h"
#include "core/io/compression.h"
#include "core/io/marshalls.h"
#include "core/object/gdtype.h"
#include "core/object/method_bind_common.h"
#include "core/os/os.h"
#include "core/templates/a_hash_map.h"
#include "core/templates/local_vector.h"
#include "core/variant/variant.h"
#include "core/variant/variant_internal.h"

#include <type_traits>

template <typename M>
using VcClass = typename BinderTraits<M, !std::is_member_function_pointer_v<M>>::Class;

template <auto Method>
static void vc_ptrcall(void *p_base, const void **p_args, void *r_ret, int p_argcount) {
	call_with_ptr_args(reinterpret_cast<VcClass<decltype(Method)> *>(p_base), Method, p_args, r_ret);
}

template <typename From, auto Method>
static void vc_convert_ptrcall(void *p_base, const void **p_args, void *r_ret, int p_argcount) {
	VcClass<decltype(Method)> converted(*reinterpret_cast<From *>(p_base));
	call_with_ptr_args(&converted, Method, p_args, r_ret);
}

template <auto Method>
static void vc_static_ptrcall(void *p_base, const void **p_args, void *r_ret, int p_argcount) {
	call_with_ptr_args(BINDER_NO_INSTANCE, Method, p_args, r_ret);
}

template <typename T, typename R, void (*Method)(Variant *, const Variant **, int, Variant &, Callable::CallError &)>
static void vc_vararg_ptrcall(void *p_base, const void **p_args, void *r_ret, int p_argcount) {
	LocalVector<Variant> variants;
	LocalVector<const Variant *> variant_ptrs;
	variants.resize(p_argcount);
	variant_ptrs.resize(p_argcount);
	for (int i = 0; i < p_argcount; i++) {
		variants[i] = PtrToArg<Variant>::convert(p_args[i]);
		variant_ptrs[i] = &variants[i];
	}

	Variant base = PtrToArg<T>::convert(p_base);
	Variant ret;
	Callable::CallError error;
	Method(&base, variant_ptrs.ptr(), p_argcount, ret, error);
	if constexpr (!std::is_void_v<R>) {
		PtrToArg<R>::encode(ret, r_ret);
	}
}

#define VARCALL_ARRAY_GETTER_SETTER(m_packed_type, m_type) \
	static m_type func_##m_packed_type##_get(m_packed_type *p_instance, int64_t p_index) { \
		ERR_FAIL_INDEX_V(p_index, p_instance->size(), m_type()); \
		return p_instance->get(p_index); \
	} \
	static void func_##m_packed_type##_set(m_packed_type *p_instance, int64_t p_index, const m_type &p_value) { \
		ERR_FAIL_INDEX(p_index, p_instance->size()); \
		p_instance->set(p_index, p_value); \
	}

struct _VariantCall {
	VARCALL_ARRAY_GETTER_SETTER(PackedByteArray, uint8_t)
	VARCALL_ARRAY_GETTER_SETTER(PackedColorArray, Color)
	VARCALL_ARRAY_GETTER_SETTER(PackedFloat32Array, float)
	VARCALL_ARRAY_GETTER_SETTER(PackedFloat64Array, double)
	VARCALL_ARRAY_GETTER_SETTER(PackedInt32Array, int32_t)
	VARCALL_ARRAY_GETTER_SETTER(PackedInt64Array, int64_t)
	VARCALL_ARRAY_GETTER_SETTER(PackedStringArray, String)
	VARCALL_ARRAY_GETTER_SETTER(PackedVector2Array, Vector2)
	VARCALL_ARRAY_GETTER_SETTER(PackedVector3Array, Vector3)
	VARCALL_ARRAY_GETTER_SETTER(PackedVector4Array, Vector4)
	VARCALL_ARRAY_GETTER_SETTER(Array, Variant)

	static String func_PackedByteArray_get_string_from_ascii(PackedByteArray *p_instance) {
		String s;
		if (p_instance->size() > 0) {
			const uint8_t *r = p_instance->ptr();
			CharString cs;
			cs.resize_uninitialized(p_instance->size() + 1);
			memcpy(cs.ptrw(), r, p_instance->size());
			cs[(int)p_instance->size()] = 0;

			s = cs.get_data();
		}
		return s;
	}

	static void func_PackedByteArray_bswap16(PackedByteArray *p_instance, int64_t p_offset, int64_t p_count) {
		size_t sz = p_instance->size();
		if (sz == 0 || p_count == 0) {
			return;
		}
		ERR_FAIL_COND(p_offset < 0 || p_offset > int64_t(sz) - 2);
		if (p_count < 0) {
			p_count = floor((sz - p_offset) / 2);
		}
		ERR_FAIL_COND(p_count > floor((sz - p_offset) / 2));

		uint16_t *w = (uint16_t *)(p_instance->ptrw() + p_offset);
		for (int64_t i = 0; i < p_count; i++) {
			w[i] = BSWAP16(w[i]);
		}
	}

	static void func_PackedByteArray_bswap32(PackedByteArray *p_instance, int64_t p_offset, int64_t p_count) {
		size_t sz = p_instance->size();
		if (sz == 0 || p_count == 0) {
			return;
		}
		ERR_FAIL_COND(p_offset < 0 || p_offset > int64_t(sz) - 4);
		if (p_count < 0) {
			p_count = floor((sz - p_offset) / 4);
		}
		ERR_FAIL_COND(p_count > floor((sz - p_offset) / 4));

		uint32_t *w = (uint32_t *)(p_instance->ptrw() + p_offset);
		for (int64_t i = 0; i < p_count; i++) {
			w[i] = BSWAP32(w[i]);
		}
	}

	static void func_PackedByteArray_bswap64(PackedByteArray *p_instance, int64_t p_offset, int64_t p_count) {
		size_t sz = p_instance->size();
		if (sz == 0 || p_count == 0) {
			return;
		}
		ERR_FAIL_COND(p_offset < 0 || p_offset > int64_t(sz) - 8);
		if (p_count < 0) {
			p_count = floor((sz - p_offset) / 8);
		}
		ERR_FAIL_COND(p_count > floor((sz - p_offset) / 8));

		uint64_t *w = (uint64_t *)(p_instance->ptrw() + p_offset);
		for (int64_t i = 0; i < p_count; i++) {
			w[i] = BSWAP64(w[i]);
		}
	}

	static String func_PackedByteArray_get_string_from_utf8(PackedByteArray *p_instance) {
		String s;
		if (p_instance->size() > 0) {
			const uint8_t *r = p_instance->ptr();
			s.append_utf8((const char *)r, p_instance->size());
		}
		return s;
	}

	static String func_PackedByteArray_get_string_from_utf16(PackedByteArray *p_instance) {
		String s;
		if (p_instance->size() > 0) {
			const uint8_t *r = p_instance->ptr();
			s.append_utf16((const char16_t *)r, Math::floor((double)p_instance->size() / (double)sizeof(char16_t)));
		}
		return s;
	}

	static String func_PackedByteArray_get_string_from_utf32(PackedByteArray *p_instance) {
		String s;
		if (p_instance->size() > 0) {
			const uint8_t *r = p_instance->ptr();
			s.append_utf32(Span((const char32_t *)r, Math::floor((double)p_instance->size() / (double)sizeof(char32_t))));
		}
		return s;
	}

	static String func_PackedByteArray_get_string_from_wchar(PackedByteArray *p_instance) {
		String s;
		if (p_instance->size() > 0) {
			const uint8_t *r = p_instance->ptr();
#ifdef WINDOWS_ENABLED
			s.append_utf16((const char16_t *)r, Math::floor((double)p_instance->size() / (double)sizeof(char16_t)));
#else
			s.append_utf32(Span((const char32_t *)r, Math::floor((double)p_instance->size() / (double)sizeof(char32_t))));
#endif
		}
		return s;
	}

	static String func_PackedByteArray_get_string_from_multibyte_char(PackedByteArray *p_instance, const String &p_encoding) {
		String s;
		if (p_instance->size() > 0) {
			s = OS::get_singleton()->multibyte_to_string(p_encoding, *p_instance);
		}
		return s;
	}

	static PackedByteArray func_PackedByteArray_compress(PackedByteArray *p_instance, int p_mode) {
		PackedByteArray compressed;

		if (p_instance->size() > 0) {
			Compression::Mode mode = (Compression::Mode)(p_mode);
			compressed.resize(Compression::get_max_compressed_buffer_size(p_instance->size(), mode));
			int64_t result = Compression::compress(compressed.ptrw(), p_instance->ptr(), p_instance->size(), mode);

			result = result >= 0 ? result : 0;
			compressed.resize(result);
		}

		return compressed;
	}

	static PackedByteArray func_PackedByteArray_decompress(PackedByteArray *p_instance, int64_t p_buffer_size, int p_mode) {
		PackedByteArray decompressed;
		Compression::Mode mode = (Compression::Mode)(p_mode);

		int64_t buffer_size = p_buffer_size;

		if (buffer_size <= 0) {
			ERR_FAIL_V_MSG(decompressed, "Decompression buffer size must be greater than zero.");
		}
		if (p_instance->size() == 0) {
			ERR_FAIL_V_MSG(decompressed, "Compressed buffer size must be greater than zero.");
		}

		decompressed.resize(buffer_size);
		int64_t result = Compression::decompress(decompressed.ptrw(), buffer_size, p_instance->ptr(), p_instance->size(), mode);

		result = result >= 0 ? result : 0;
		decompressed.resize(result);

		return decompressed;
	}

	static PackedByteArray func_PackedByteArray_decompress_dynamic(PackedByteArray *p_instance, int64_t p_buffer_size, int p_mode) {
		PackedByteArray decompressed;
		int64_t max_output_size = p_buffer_size;
		Compression::Mode mode = (Compression::Mode)(p_mode);

		int result = Compression::decompress_dynamic(&decompressed, max_output_size, p_instance->ptr(), p_instance->size(), mode);

		if (result == OK) {
			return decompressed;
		} else {
			decompressed.clear();
			ERR_FAIL_V_MSG(decompressed, "Decompression failed.");
		}
	}

	static String func_PackedByteArray_hex_encode(PackedByteArray *p_instance) {
		if (p_instance->size() == 0) {
			return String();
		}
		const uint8_t *r = p_instance->ptr();
		String s = String::hex_encode_buffer(&r[0], p_instance->size());
		return s;
	}

	static int64_t func_PackedByteArray_decode_u8(PackedByteArray *p_instance, int64_t p_offset) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND_V(p_offset < 0 || p_offset > int64_t(size) - 1, 0);
		const uint8_t *r = p_instance->ptr();
		return r[p_offset];
	}
	static int64_t func_PackedByteArray_decode_s8(PackedByteArray *p_instance, int64_t p_offset) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND_V(p_offset < 0 || p_offset > int64_t(size) - 1, 0);
		const uint8_t *r = p_instance->ptr();
		return *((const int8_t *)&r[p_offset]);
	}
	static int64_t func_PackedByteArray_decode_u16(PackedByteArray *p_instance, int64_t p_offset) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND_V(p_offset < 0 || p_offset > (int64_t(size) - 2), 0);
		const uint8_t *r = p_instance->ptr();
		return decode_uint16(&r[p_offset]);
	}
	static int64_t func_PackedByteArray_decode_s16(PackedByteArray *p_instance, int64_t p_offset) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND_V(p_offset < 0 || p_offset > (int64_t(size) - 2), 0);
		const uint8_t *r = p_instance->ptr();
		return (int16_t)decode_uint16(&r[p_offset]);
	}
	static int64_t func_PackedByteArray_decode_u32(PackedByteArray *p_instance, int64_t p_offset) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND_V(p_offset < 0 || p_offset > (int64_t(size) - 4), 0);
		const uint8_t *r = p_instance->ptr();
		return decode_uint32(&r[p_offset]);
	}
	static int64_t func_PackedByteArray_decode_s32(PackedByteArray *p_instance, int64_t p_offset) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND_V(p_offset < 0 || p_offset > (int64_t(size) - 4), 0);
		const uint8_t *r = p_instance->ptr();
		return (int32_t)decode_uint32(&r[p_offset]);
	}
	static int64_t func_PackedByteArray_decode_u64(PackedByteArray *p_instance, int64_t p_offset) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND_V(p_offset < 0 || p_offset > (int64_t(size) - 8), 0);
		const uint8_t *r = p_instance->ptr();
		return (int64_t)decode_uint64(&r[p_offset]);
	}
	static int64_t func_PackedByteArray_decode_s64(PackedByteArray *p_instance, int64_t p_offset) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND_V(p_offset < 0 || p_offset > (int64_t(size) - 8), 0);
		const uint8_t *r = p_instance->ptr();
		return (int64_t)decode_uint64(&r[p_offset]);
	}
	static double func_PackedByteArray_decode_half(PackedByteArray *p_instance, int64_t p_offset) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND_V(p_offset < 0 || p_offset > (int64_t(size) - 2), 0);
		const uint8_t *r = p_instance->ptr();
		return Math::half_to_float(decode_uint16(&r[p_offset]));
	}
	static double func_PackedByteArray_decode_float(PackedByteArray *p_instance, int64_t p_offset) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND_V(p_offset < 0 || p_offset > (int64_t(size) - 4), 0);
		const uint8_t *r = p_instance->ptr();
		return decode_float(&r[p_offset]);
	}

	static double func_PackedByteArray_decode_double(PackedByteArray *p_instance, int64_t p_offset) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND_V(p_offset < 0 || p_offset > (int64_t(size) - 8), 0);
		const uint8_t *r = p_instance->ptr();
		return decode_double(&r[p_offset]);
	}

	static bool func_PackedByteArray_has_encoded_var(PackedByteArray *p_instance, int64_t p_offset, bool p_allow_objects) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND_V(p_offset < 0, false);
		const uint8_t *r = p_instance->ptr();
		Variant ret;
		Error err = decode_variant(ret, r + p_offset, size - p_offset, nullptr, p_allow_objects);
		return err == OK;
	}

	static Variant func_PackedByteArray_decode_var(PackedByteArray *p_instance, int64_t p_offset, bool p_allow_objects) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND_V(p_offset < 0, Variant());
		const uint8_t *r = p_instance->ptr();
		Variant ret;
		Error err = decode_variant(ret, r + p_offset, size - p_offset, nullptr, p_allow_objects);
		if (err != OK) {
			ret = Variant();
		}
		return ret;
	}

	static int64_t func_PackedByteArray_decode_var_size(PackedByteArray *p_instance, int64_t p_offset, bool p_allow_objects) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND_V(p_offset < 0, 0);
		const uint8_t *r = p_instance->ptr();
		Variant ret;
		int r_size;
		Error err = decode_variant(ret, r + p_offset, size - p_offset, &r_size, p_allow_objects);
		if (err == OK) {
			return r_size;
		}
		return 0;
	}

	static PackedInt32Array func_PackedByteArray_decode_s32_array(PackedByteArray *p_instance) {
		uint64_t size = p_instance->size();
		PackedInt32Array dest;
		if (size == 0) {
			return dest;
		}
		ERR_FAIL_COND_V_MSG(size % sizeof(int32_t), dest, "PackedByteArray size must be a multiple of 4 (size of 32-bit integer) to convert to PackedInt32Array.");
		const uint8_t *r = p_instance->ptr();
		dest.resize(size / sizeof(int32_t));
		ERR_FAIL_COND_V(dest.is_empty(), dest); // Avoid UB in case resize failed.
		memcpy(dest.ptrw(), r, dest.size() * sizeof(int32_t));
		return dest;
	}

	static PackedInt64Array func_PackedByteArray_decode_s64_array(PackedByteArray *p_instance) {
		uint64_t size = p_instance->size();
		PackedInt64Array dest;
		if (size == 0) {
			return dest;
		}
		ERR_FAIL_COND_V_MSG(size % sizeof(int64_t), dest, "PackedByteArray size must be a multiple of 8 (size of 64-bit integer) to convert to PackedInt64Array.");
		const uint8_t *r = p_instance->ptr();
		dest.resize(size / sizeof(int64_t));
		ERR_FAIL_COND_V(dest.is_empty(), dest); // Avoid UB in case resize failed.
		memcpy(dest.ptrw(), r, dest.size() * sizeof(int64_t));
		return dest;
	}

	static PackedFloat32Array func_PackedByteArray_decode_float_array(PackedByteArray *p_instance) {
		uint64_t size = p_instance->size();
		PackedFloat32Array dest;
		if (size == 0) {
			return dest;
		}
		ERR_FAIL_COND_V_MSG(size % sizeof(float), dest, "PackedByteArray size must be a multiple of 4 (size of 32-bit float) to convert to PackedFloat32Array.");
		const uint8_t *r = p_instance->ptr();
		dest.resize(size / sizeof(float));
		ERR_FAIL_COND_V(dest.is_empty(), dest); // Avoid UB in case resize failed.
		memcpy(dest.ptrw(), r, dest.size() * sizeof(float));
		return dest;
	}

	static PackedFloat64Array func_PackedByteArray_decode_double_array(PackedByteArray *p_instance) {
		uint64_t size = p_instance->size();
		PackedFloat64Array dest;
		if (size == 0) {
			return dest;
		}
		ERR_FAIL_COND_V_MSG(size % sizeof(double), dest, "PackedByteArray size must be a multiple of 8 (size of 64-bit double) to convert to PackedFloat64Array.");
		const uint8_t *r = p_instance->ptr();
		dest.resize(size / sizeof(double));
		ERR_FAIL_COND_V(dest.is_empty(), dest); // Avoid UB in case resize failed.
		memcpy(dest.ptrw(), r, dest.size() * sizeof(double));
		return dest;
	}

	static PackedVector2Array func_PackedByteArray_decode_vector2_array(PackedByteArray *p_instance) {
		uint64_t size = p_instance->size();
		PackedVector2Array dest;
		if (size == 0) {
			return dest;
		}
		ERR_FAIL_COND_V_MSG(size % sizeof(Vector2), dest, "PackedByteArray size must be a multiple of " + itos(sizeof(Vector2)) + " (size of Vector2) to convert to PackedVector2Array.");
		const uint8_t *r = p_instance->ptr();
		dest.resize(size / sizeof(Vector2));
		ERR_FAIL_COND_V(dest.is_empty(), dest); // Avoid UB in case resize failed.
		memcpy(dest.ptrw(), r, dest.size() * sizeof(Vector2));
		return dest;
	}

	static PackedVector3Array func_PackedByteArray_decode_vector3_array(PackedByteArray *p_instance) {
		uint64_t size = p_instance->size();
		PackedVector3Array dest;
		if (size == 0) {
			return dest;
		}
		ERR_FAIL_COND_V_MSG(size % sizeof(Vector3), dest, "PackedByteArray size must be a multiple of " + itos(sizeof(Vector3)) + " (size of Vector3) to convert to PackedVector3Array.");
		const uint8_t *r = p_instance->ptr();
		dest.resize(size / sizeof(Vector3));
		ERR_FAIL_COND_V(dest.is_empty(), dest); // Avoid UB in case resize failed.
		memcpy(dest.ptrw(), r, dest.size() * sizeof(Vector3));
		return dest;
	}

	static PackedVector4Array func_PackedByteArray_decode_vector4_array(PackedByteArray *p_instance) {
		uint64_t size = p_instance->size();
		PackedVector4Array dest;
		if (size == 0) {
			return dest;
		}
		ERR_FAIL_COND_V_MSG(size % sizeof(Vector4), dest, "PackedByteArray size must be a multiple of " + itos(sizeof(Vector4)) + " (size of Vector4) to convert to PackedVector4Array.");
		const uint8_t *r = p_instance->ptr();
		dest.resize(size / sizeof(Vector4));
		ERR_FAIL_COND_V(dest.is_empty(), dest); // Avoid UB in case resize failed.
		memcpy(dest.ptrw(), r, dest.size() * sizeof(Vector4));
		return dest;
	}

	static PackedColorArray func_PackedByteArray_decode_color_array(PackedByteArray *p_instance) {
		uint64_t size = p_instance->size();
		PackedColorArray dest;
		if (size == 0) {
			return dest;
		}
		ERR_FAIL_COND_V_MSG(size % sizeof(Color), dest, "PackedByteArray size must be a multiple of " + itos(sizeof(Color)) + " (size of Color variant) to convert to PackedColorArray.");
		const uint8_t *r = p_instance->ptr();
		dest.resize(size / sizeof(Color));
		ERR_FAIL_COND_V(dest.is_empty(), dest); // Avoid UB in case resize failed.
		memcpy(dest.ptrw(), r, dest.size() * sizeof(Color));
		return dest;
	}

	static void func_PackedByteArray_encode_u8(PackedByteArray *p_instance, int64_t p_offset, int64_t p_value) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND(p_offset < 0 || p_offset > int64_t(size) - 1);
		uint8_t *w = p_instance->ptrw();
		*((uint8_t *)&w[p_offset]) = p_value;
	}
	static void func_PackedByteArray_encode_s8(PackedByteArray *p_instance, int64_t p_offset, int64_t p_value) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND(p_offset < 0 || p_offset > int64_t(size) - 1);
		uint8_t *w = p_instance->ptrw();
		*((int8_t *)&w[p_offset]) = p_value;
	}

	static void func_PackedByteArray_encode_u16(PackedByteArray *p_instance, int64_t p_offset, int64_t p_value) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND(p_offset < 0 || p_offset > int64_t(size) - 2);
		uint8_t *w = p_instance->ptrw();
		encode_uint16((uint16_t)p_value, &w[p_offset]);
	}
	static void func_PackedByteArray_encode_s16(PackedByteArray *p_instance, int64_t p_offset, int64_t p_value) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND(p_offset < 0 || p_offset > int64_t(size) - 2);
		uint8_t *w = p_instance->ptrw();
		encode_uint16((int16_t)p_value, &w[p_offset]);
	}

	static void func_PackedByteArray_encode_u32(PackedByteArray *p_instance, int64_t p_offset, int64_t p_value) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND(p_offset < 0 || p_offset > int64_t(size) - 4);
		uint8_t *w = p_instance->ptrw();
		encode_uint32((uint32_t)p_value, &w[p_offset]);
	}
	static void func_PackedByteArray_encode_s32(PackedByteArray *p_instance, int64_t p_offset, int64_t p_value) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND(p_offset < 0 || p_offset > int64_t(size) - 4);
		uint8_t *w = p_instance->ptrw();
		encode_uint32((int32_t)p_value, &w[p_offset]);
	}

	static void func_PackedByteArray_encode_u64(PackedByteArray *p_instance, int64_t p_offset, int64_t p_value) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND(p_offset < 0 || p_offset > int64_t(size) - 8);
		uint8_t *w = p_instance->ptrw();
		encode_uint64((uint64_t)p_value, &w[p_offset]);
	}
	static void func_PackedByteArray_encode_s64(PackedByteArray *p_instance, int64_t p_offset, int64_t p_value) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND(p_offset < 0 || p_offset > int64_t(size) - 8);
		uint8_t *w = p_instance->ptrw();
		encode_uint64((int64_t)p_value, &w[p_offset]);
	}

	static void func_PackedByteArray_encode_half(PackedByteArray *p_instance, int64_t p_offset, double p_value) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND(p_offset < 0 || p_offset > int64_t(size) - 2);
		uint8_t *w = p_instance->ptrw();
		encode_uint16(Math::make_half_float(p_value), &w[p_offset]);
	}
	static void func_PackedByteArray_encode_float(PackedByteArray *p_instance, int64_t p_offset, double p_value) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND(p_offset < 0 || p_offset > int64_t(size) - 4);
		uint8_t *w = p_instance->ptrw();
		encode_float(p_value, &w[p_offset]);
	}
	static void func_PackedByteArray_encode_double(PackedByteArray *p_instance, int64_t p_offset, double p_value) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND(p_offset < 0 || p_offset > int64_t(size) - 8);
		uint8_t *w = p_instance->ptrw();
		encode_double(p_value, &w[p_offset]);
	}
	static int64_t func_PackedByteArray_encode_var(PackedByteArray *p_instance, int64_t p_offset, const Variant &p_value, bool p_allow_objects) {
		uint64_t size = p_instance->size();
		ERR_FAIL_COND_V(p_offset < 0, -1);
		uint8_t *w = p_instance->ptrw();
		int len;
		Error err = encode_variant(p_value, nullptr, len, p_allow_objects);
		if (err != OK) {
			return -1;
		}
		if (uint64_t(p_offset + len) > size) {
			return -1; // did not fit
		}
		encode_variant(p_value, w + p_offset, len, p_allow_objects);

		return len;
	}

	static PackedByteArray func_PackedStringArray_to_byte_array(PackedStringArray *p_instance) {
		PackedByteArray ret;
		uint64_t size = p_instance->size();
		const String *r = p_instance->ptr();

		for (uint64_t i = 0; i < size; i++) {
			ret.append_array(r[i].to_utf8_buffer());
			ret.append(0);
		}
		return ret;
	}

	static void func_Callable_call(Variant *p_variant, const Variant **p_args, int p_argcount, Variant &r_ret, Callable::CallError &r_error) {
		Callable *callable = &VariantInternalAccessor<Callable>::get(p_variant);
		callable->callp(p_args, p_argcount, r_ret, r_error);
	}

	static void func_Callable_call_deferred(Variant *p_variant, const Variant **p_args, int p_argcount, Variant &r_ret, Callable::CallError &r_error) {
		Callable *callable = &VariantInternalAccessor<Callable>::get(p_variant);
		callable->call_deferredp(p_args, p_argcount);
	}

	static void func_Callable_rpc(Variant *p_variant, const Variant **p_args, int p_argcount, Variant &r_ret, Callable::CallError &r_error) {
		Callable *callable = &VariantInternalAccessor<Callable>::get(p_variant);
		callable->rpcp(0, p_args, p_argcount, r_error);
	}

	static void func_Callable_rpc_id(Variant *p_variant, const Variant **p_args, int p_argcount, Variant &r_ret, Callable::CallError &r_error) {
		if (p_argcount == 0) {
			r_error.error = Callable::CallError::CALL_ERROR_TOO_FEW_ARGUMENTS;
			r_error.expected = 1;
		} else if (p_args[0]->get_type() != Variant::INT) {
			r_error.error = Callable::CallError::CALL_ERROR_INVALID_ARGUMENT;
			r_error.argument = 0;
			r_error.expected = Variant::INT;
		} else {
			Callable *callable = &VariantInternalAccessor<Callable>::get(p_variant);
			callable->rpcp(*p_args[0], &p_args[1], p_argcount - 1, r_error);
		}
	}

	static void func_Callable_bind(Variant *p_variant, const Variant **p_args, int p_argcount, Variant &r_ret, Callable::CallError &r_error) {
		Callable *callable = &VariantInternalAccessor<Callable>::get(p_variant);
		r_ret = callable->bindp(p_args, p_argcount);
	}

	static int func_Callable_get_argument_count(Callable *p_callable) {
		return p_callable->get_argument_count();
	}

	static void func_Signal_emit(Variant *p_variant, const Variant **p_args, int p_argcount, Variant &r_ret, Callable::CallError &r_error) {
		Signal *signal = &VariantInternalAccessor<Signal>::get(p_variant);
		signal->emit(p_args, p_argcount);
	}

	// Storage for constants added via add_variant_constant(). Once GDType supports storing these directly, this can be removed and the variants constants can be stored in the GDType instead. Integer constants and enums are already handled that way.
	static HashMap<StringName, Variant> *variant_constants;

	static void add_constant(int p_type, const StringName &p_constant_name, int64_t p_constant_value) {
#ifdef DEBUG_ENABLED
		ERR_FAIL_COND(variant_constants[p_type].has(p_constant_name));
#endif // DEBUG_ENABLED
		const_cast<GDType &>(Variant::_get_gdtype_for_type(static_cast<Variant::Type>(p_type))).bind_integer_constant(StringName(), p_constant_name, p_constant_value);
	}

	static void add_variant_constant(int p_type, const StringName &p_constant_name, const Variant &p_constant_value) {
#ifdef DEBUG_ENABLED
		ERR_FAIL_COND(variant_constants[p_type].has(p_constant_name));
		ERR_FAIL_COND(Variant::_get_gdtype_for_type(static_cast<Variant::Type>(p_type)).members(true).has(p_constant_name));
#endif // DEBUG_ENABLED
		variant_constants[p_type][p_constant_name] = p_constant_value;
	}

	static void add_enum_constant(int p_type, const StringName &p_enum_type_name, const StringName &p_enumeration_name, int p_enum_value) {
#ifdef DEBUG_ENABLED
		ERR_FAIL_COND(variant_constants[p_type].has(p_enumeration_name));
#endif // DEBUG_ENABLED
		const_cast<GDType &>(Variant::_get_gdtype_for_type(static_cast<Variant::Type>(p_type))).bind_integer_constant(p_enum_type_name, p_enumeration_name, p_enum_value);
	}

#ifndef DISABLE_DEPRECATED
	template <typename T>
	static Vector<T> _duplicate_bind_compat_112290(Vector<T> *p_vector) {
		return *p_vector;
	}

	template <typename T>
	static int64_t _bsearch_bind_compat_112539(Vector<T> *p_vector, const T &p_value, bool p_before) {
		return p_vector->bsearch(p_value, p_before);
	}
#endif
};

HashMap<StringName, Variant> *_VariantCall::variant_constants = nullptr;

struct VariantMethodBind {
	MethodBind *bind;
	Variant::PTRBuiltInMethod ptrcall;
};

typedef AHashMap<StringName, VariantMethodBind> BuiltinMethodMap;
static BuiltinMethodMap *builtin_method_info;

#ifndef DISABLE_DEPRECATED
typedef AHashMap<StringName, LocalVector<VariantMethodBind>> BuiltinCompatMethodMap;
static BuiltinCompatMethodMap *builtin_compat_method_info;
#endif

static void register_builtin_method(Variant::Type p_type, const StringName &p_name, MethodBind *p_bind, const Vector<String> &p_arg_names, const Vector<Variant> &p_default_args, bool p_compatibility = false, Variant::PTRBuiltInMethod p_ptrcall = nullptr) {
	MethodBind *bind = p_bind;
	bind->set_name(p_name);
	bind->set_default_arguments(p_default_args);

#ifdef DEBUG_ENABLED
	if (bind->get_argument_count() != p_arg_names.size()) {
		memdelete(bind);
		ERR_FAIL_MSG(vformat(
				"Argument count mismatch for Variant method '%s'.",
				p_name));
	}

	Vector<StringName> argument_names;
	argument_names.resize(p_arg_names.size());
	for (int i = 0; i < p_arg_names.size(); i++) {
		argument_names.write[i] = StringName(p_arg_names[i]);
	}
	bind->set_argument_names(argument_names);
#endif // DEBUG_ENABLED

	VariantMethodBind method_bind;
	method_bind.bind = bind;
	method_bind.ptrcall = p_ptrcall;

	if (p_compatibility) {
#ifndef DISABLE_DEPRECATED
		if (!builtin_method_info[p_type].has(p_name)) {
			memdelete(bind);
			ERR_FAIL_MSG(vformat("Cannot bind Variant compatibility method '%s' without a normal method.", p_name));
		}

		if (!builtin_compat_method_info[p_type].has(p_name)) {
			builtin_compat_method_info[p_type].insert(p_name, LocalVector<VariantMethodBind>());
		}
		builtin_compat_method_info[p_type][p_name].push_back(method_bind);
#else
		memdelete(bind);
#endif // DISABLE_DEPRECATED
	} else {
		if (builtin_method_info[p_type].has(p_name)) {
			memdelete(bind);
			ERR_FAIL_MSG(vformat("Cannot bind Variant method '%s' twice.", p_name));
		}

		builtin_method_info[p_type].insert(p_name, method_bind);
	}
}

static uint32_t get_method_hash_from_bind(const MethodBind *p_method) {
	uint32_t hash = hash_murmur3_one_32(p_method->is_const());
	hash = hash_murmur3_one_32(p_method->is_static(), hash);
	hash = hash_murmur3_one_32(p_method->is_vararg(), hash);
	hash = hash_murmur3_one_32(p_method->has_return(), hash);
	if (p_method->has_return()) {
		hash = hash_murmur3_one_32(p_method->get_return_info().type, hash);
	}
	hash = hash_murmur3_one_32(p_method->get_argument_count(), hash);
	for (int i = 0; i < p_method->get_argument_count(); i++) {
		hash = hash_murmur3_one_32(p_method->get_argument_type(i), hash);
	}

	return hash_fmix32(hash);
}

void Variant::callp(const StringName &p_method, const Variant **p_args, int p_argcount, Variant &r_ret, Callable::CallError &r_error) {
	if (type == Variant::OBJECT) {
		//call object
		Object *obj = _get_obj().obj;
		if (!obj) {
			r_error.error = Callable::CallError::CALL_ERROR_INSTANCE_IS_NULL;
			return;
		}
#ifdef DEBUG_ENABLED
		if (EngineDebugger::is_active() && !_get_obj().id.is_ref_counted() && ObjectDB::get_instance(_get_obj().id) == nullptr) {
			r_error.error = Callable::CallError::CALL_ERROR_INSTANCE_IS_NULL;
			return;
		}

#endif // DEBUG_ENABLED
		r_ret = _get_obj().obj->callp(p_method, p_args, p_argcount, r_error);

	} else {
		r_error.error = Callable::CallError::CALL_OK;

		const VariantMethodBind *method_bind = builtin_method_info[type].getptr(p_method);

		if (!method_bind) {
			r_error.error = Callable::CallError::CALL_ERROR_INVALID_METHOD;
			return;
		}

		method_bind->bind->call(this, p_args, p_argcount, r_ret, r_error);
	}
}

void Variant::call_const(const StringName &p_method, const Variant **p_args, int p_argcount, Variant &r_ret, Callable::CallError &r_error) {
	if (type == Variant::OBJECT) {
		//call object
		Object *obj = _get_obj().obj;
		if (!obj) {
			r_error.error = Callable::CallError::CALL_ERROR_INSTANCE_IS_NULL;
			return;
		}
#ifdef DEBUG_ENABLED
		if (EngineDebugger::is_active() && !_get_obj().id.is_ref_counted() && ObjectDB::get_instance(_get_obj().id) == nullptr) {
			r_error.error = Callable::CallError::CALL_ERROR_INSTANCE_IS_NULL;
			return;
		}

#endif // DEBUG_ENABLED
		r_ret = _get_obj().obj->call_const(p_method, p_args, p_argcount, r_error);

		//else if (type==Variant::METHOD) {
	} else {
		r_error.error = Callable::CallError::CALL_OK;

		const VariantMethodBind *method_bind = builtin_method_info[type].getptr(p_method);

		if (!method_bind) {
			r_error.error = Callable::CallError::CALL_ERROR_INVALID_METHOD;
			return;
		}

		const MethodBind *method = method_bind->bind;
		if (!method->is_const()) {
			r_error.error = Callable::CallError::CALL_ERROR_METHOD_NOT_CONST;
			return;
		}

		method->call(this, p_args, p_argcount, r_ret, r_error);
	}
}

void Variant::call_static(Variant::Type p_type, const StringName &p_method, const Variant **p_args, int p_argcount, Variant &r_ret, Callable::CallError &r_error) {
	r_error.error = Callable::CallError::CALL_OK;

	const VariantMethodBind *method_bind = builtin_method_info[p_type].getptr(p_method);

	if (!method_bind) {
		r_error.error = Callable::CallError::CALL_ERROR_INVALID_METHOD;
		return;
	}

	const MethodBind *method = method_bind->bind;
	if (!method->is_static()) {
		r_error.error = Callable::CallError::CALL_ERROR_INSTANCE_IS_NULL;
		return;
	}

	method->call(nullptr, p_args, p_argcount, r_ret, r_error);
}

bool Variant::has_method(const StringName &p_method) const {
	if (type == OBJECT) {
		Object *obj = get_validated_object();
		if (!obj) {
			return false;
		}

		return obj->has_method(p_method);
	}

	return builtin_method_info[type].getptr(p_method) != nullptr;
}

bool Variant::has_builtin_method(Variant::Type p_type, const StringName &p_method) {
	ERR_FAIL_INDEX_V(p_type, Variant::VARIANT_MAX, false);
	return builtin_method_info[p_type].has(p_method);
}

const MethodBind *Variant::get_builtin_method(Variant::Type p_type, const StringName &p_method) {
	ERR_FAIL_INDEX_V(p_type, Variant::VARIANT_MAX, nullptr);
	const VariantMethodBind *bind = builtin_method_info[p_type].getptr(p_method);
	ERR_FAIL_NULL_V(bind, nullptr);
	return bind->bind;
}

Variant::PTRBuiltInMethod Variant::get_ptr_builtin_method(Variant::Type p_type, const StringName &p_method) {
	ERR_FAIL_INDEX_V(p_type, Variant::VARIANT_MAX, nullptr);
	const VariantMethodBind *bind = builtin_method_info[p_type].getptr(p_method);
	ERR_FAIL_NULL_V(bind, nullptr);
	return bind->ptrcall;
}

Variant::PTRBuiltInMethod Variant::get_ptr_builtin_method_with_compatibility(Variant::Type p_type, const StringName &p_method, uint32_t p_hash) {
	ERR_FAIL_INDEX_V(p_type, Variant::VARIANT_MAX, nullptr);

	const VariantMethodBind *bind = builtin_method_info[p_type].getptr(p_method);
	if (bind && get_method_hash_from_bind(bind->bind) == p_hash) {
		return bind->ptrcall;
	}

#ifndef DISABLE_DEPRECATED
	const LocalVector<VariantMethodBind> *compat_methods = builtin_compat_method_info[p_type].getptr(p_method);
	if (compat_methods) {
		for (const VariantMethodBind &compat_method : *compat_methods) {
			if (get_method_hash_from_bind(compat_method.bind) == p_hash) {
				return compat_method.ptrcall;
			}
		}
	}
#endif

	return nullptr;
}

void Variant::get_builtin_method_list(Variant::Type p_type, List<MethodBind *> *p_list) {
	ERR_FAIL_INDEX(p_type, Variant::VARIANT_MAX);
	for (const KeyValue<StringName, VariantMethodBind> &E : builtin_method_info[p_type]) {
		p_list->push_back(E.value.bind);
	}
}

int Variant::get_builtin_method_count(Variant::Type p_type) {
	ERR_FAIL_INDEX_V(p_type, Variant::VARIANT_MAX, -1);
	return builtin_method_info[p_type].size();
}

uint32_t Variant::get_builtin_method_hash(Variant::Type p_type, const StringName &p_method) {
	ERR_FAIL_INDEX_V(p_type, Variant::VARIANT_MAX, 0);
	const VariantMethodBind *bind = builtin_method_info[p_type].getptr(p_method);
	ERR_FAIL_NULL_V(bind, 0);
	return get_method_hash_from_bind(bind->bind);
}

Vector<uint32_t> Variant::get_builtin_method_compatibility_hashes(Variant::Type p_type, const StringName &p_method) {
	Vector<uint32_t> method_hashes;
#ifndef DISABLE_DEPRECATED
	ERR_FAIL_INDEX_V(p_type, Variant::VARIANT_MAX, method_hashes);
	const LocalVector<VariantMethodBind> *compat_methods = builtin_compat_method_info[p_type].getptr(p_method);
	if (compat_methods) {
		for (const VariantMethodBind &method : *compat_methods) {
			method_hashes.push_back(get_method_hash_from_bind(method.bind));
		}
	}
#endif
	return method_hashes;
}

void Variant::get_method_list(List<MethodInfo> *p_list) const {
	if (type == OBJECT) {
		Object *obj = get_validated_object();
		if (obj) {
			obj->get_method_list(p_list);
		}
	} else {
		for (const KeyValue<StringName, VariantMethodBind> &E : builtin_method_info[type]) {
			p_list->push_back(E.value.bind->get_method_info());
		}
	}
}

void Variant::get_constants_for_type(Variant::Type p_type, List<StringName> *p_constants) {
	ERR_FAIL_INDEX(p_type, Variant::VARIANT_MAX);

	for (const KeyValue<StringName, GDType::Member> &E : _get_gdtype_for_type(p_type).members()) {
		if (E.value.type != GDType::Member::Type::INTEGER_CONSTANT) {
			continue;
		}
		if (!E.value.payload.integer_constant.enum_info) {
			p_constants->push_back(E.key);
		}
	}

	for (const KeyValue<StringName, Variant> &E : _VariantCall::variant_constants[p_type]) {
		p_constants->push_back(E.key);
	}
}

int Variant::get_constants_count_for_type(Variant::Type p_type) {
	ERR_FAIL_INDEX_V(p_type, Variant::VARIANT_MAX, -1);

	List<StringName> constants;
	get_constants_for_type(p_type, &constants);
	return constants.size();
}

bool Variant::has_constant(Variant::Type p_type, const StringName &p_value) {
	ERR_FAIL_INDEX_V(p_type, Variant::VARIANT_MAX, false);
	const GDType::Member *member = _get_gdtype_for_type(p_type).members().getptr(p_value);
	const bool is_non_enum_integer_constant =
			member && member->type == GDType::Member::Type::INTEGER_CONSTANT && !member->payload.integer_constant.enum_info;
	return is_non_enum_integer_constant || _VariantCall::variant_constants[p_type].has(p_value);
}

Variant Variant::get_constant_value(Variant::Type p_type, const StringName &p_value, bool *r_valid) {
	if (r_valid) {
		*r_valid = false;
	}

	ERR_FAIL_INDEX_V(p_type, Variant::VARIANT_MAX, 0);

	const GDType::Member *member = _get_gdtype_for_type(p_type).members().getptr(p_value);
	if (member && member->type == GDType::Member::Type::INTEGER_CONSTANT && !member->payload.integer_constant.enum_info) {
		if (r_valid) {
			*r_valid = true;
		}
		return member->payload.integer_constant.value;
	}

	HashMap<StringName, Variant>::Iterator F = _VariantCall::variant_constants[p_type].find(p_value);
	if (F) {
		if (r_valid) {
			*r_valid = true;
		}
		return F->value;
	}

	return -1;
}

void Variant::get_enums_for_type(Variant::Type p_type, List<StringName> *p_enums) {
	ERR_FAIL_INDEX(p_type, Variant::VARIANT_MAX);
	for (const KeyValue<StringName, GDType::Member> &E : _get_gdtype_for_type(p_type).members()) {
		if (E.value.type == GDType::Member::Type::ENUM) {
			p_enums->push_back(E.key);
		}
	}
}

void Variant::get_enumerations_for_enum(Variant::Type p_type, const StringName &p_enum_name, List<StringName> *p_enumerations) {
	ERR_FAIL_INDEX(p_type, Variant::VARIANT_MAX);
	const GDType::Member *member = _get_gdtype_for_type(p_type).members().getptr(p_enum_name);
	if (!member || member->type != GDType::Member::Type::ENUM) {
		return;
	}

	for (const KeyValue<StringName, int64_t> &V : member->payload.enum_info->values) {
		p_enumerations->push_back(V.key);
	}
}

int Variant::get_enum_value(Variant::Type p_type, const StringName &p_enum_name, const StringName &p_enumeration, bool *r_valid) {
	if (r_valid) {
		*r_valid = false;
	}

	ERR_FAIL_INDEX_V(p_type, Variant::VARIANT_MAX, -1);
	const GDType::Member *member = _get_gdtype_for_type(p_type).members().getptr(p_enum_name);
	if (!member || member->type != GDType::Member::Type::ENUM) {
		return -1;
	}

	const int64_t *enum_value = member->payload.enum_info->values.getptr(p_enumeration);
	if (!enum_value) {
		return -1;
	}

	if (r_valid) {
		*r_valid = true;
	}

	return *enum_value;
}

bool Variant::has_enum(Variant::Type p_type, const StringName &p_enum_name) {
	ERR_FAIL_INDEX_V(p_type, Variant::VARIANT_MAX, false);
	const GDType::Member *member = _get_gdtype_for_type(p_type).members().getptr(p_enum_name);
	return member && member->type == GDType::Member::Type::ENUM;
}

StringName Variant::get_enum_for_enumeration(Variant::Type p_type, const StringName &p_enumeration) {
	ERR_FAIL_INDEX_V(p_type, Variant::VARIANT_MAX, StringName());
	const GDType::EnumInfo *enum_info = _get_gdtype_for_type(p_type).get_integer_constant_enum(p_enumeration, false);
	return enum_info ? enum_info->name : StringName();
}

template <auto Method>
static void bind_method(const char *p_name, const Vector<String> &p_arg_names = {}, const Vector<Variant> &p_default_args = {}, bool p_compat = false) {
	register_builtin_method(GetTypeInfo<VcClass<decltype(Method)>>::VARIANT_TYPE, StringName(p_name), create_variant_method_bind<Method>(), p_arg_names, p_default_args, p_compat, &vc_ptrcall<Method>);
}

template <auto Method>
static void bind_compat_method(const char *p_name, const Vector<String> &p_arg_names = {}, const Vector<Variant> &p_default_args = {}) {
	bind_method<Method>(p_name, p_arg_names, p_default_args, true);
}

template <typename From, auto Method>
static void bind_convert_method(const char *p_name, const Vector<String> &p_arg_names = {}, const Vector<Variant> &p_default_args = {}, bool p_compat = false) {
	register_builtin_method(GetTypeInfo<From>::VARIANT_TYPE, StringName(p_name), create_variant_convert_method_bind<From, Method>(), p_arg_names, p_default_args, p_compat, &vc_convert_ptrcall<From, Method>);
}

template <typename From, auto Method>
static void bind_convert_compat_method(const char *p_name, const Vector<String> &p_arg_names = {}, const Vector<Variant> &p_default_args = {}) {
	bind_convert_method<From, Method>(p_name, p_arg_names, p_default_args, true);
}

template <typename T, auto Method>
static void bind_static_method(const char *p_name, const Vector<String> &p_arg_names = {}, const Vector<Variant> &p_default_args = {}, bool p_compat = false) {
	register_builtin_method(GetTypeInfo<T>::VARIANT_TYPE, StringName(p_name), create_variant_static_method_bind<Method>(), p_arg_names, p_default_args, p_compat, &vc_static_ptrcall<Method>);
}

template <typename T, auto Method>
static void bind_static_compat_method(const char *p_name, const Vector<String> &p_arg_names = {}, const Vector<Variant> &p_default_args = {}) {
	bind_static_method<T, Method>(p_name, p_arg_names, p_default_args, true);
}

template <auto Method, bool IsConst = true>
static void bind_function(const char *p_name, const Vector<String> &p_arg_names = {}, const Vector<Variant> &p_default_args = {}, bool p_compat = false) {
	register_builtin_method(GetTypeInfo<VcClass<decltype(Method)>>::VARIANT_TYPE, StringName(p_name), create_variant_function_bind<IsConst, Method>(), p_arg_names, p_default_args, p_compat, &vc_ptrcall<Method>);
}

template <auto Method>
static void bind_compat_function(const char *p_name, const Vector<String> &p_arg_names = {}, const Vector<Variant> &p_default_args = {}) {
	bind_function<Method, true>(p_name, p_arg_names, p_default_args, true);
}

template <auto Method>
static void bind_functionnc(const char *p_name, const Vector<String> &p_arg_names = {}, const Vector<Variant> &p_default_args = {}) {
	bind_function<Method, false>(p_name, p_arg_names, p_default_args);
}

template <auto Method>
static void bind_compat_functionnc(const char *p_name, const Vector<String> &p_arg_names = {}, const Vector<Variant> &p_default_args = {}) {
	bind_function<Method, false>(p_name, p_arg_names, p_default_args, true);
}

template <auto Method>
static void bind_string_method(const char *p_name, const Vector<String> &p_arg_names = {}, const Vector<Variant> &p_default_args = {}, bool p_compat = false) {
	bind_method<Method>(p_name, p_arg_names, p_default_args, p_compat);
	bind_convert_method<StringName, Method>(p_name, p_arg_names, p_default_args, p_compat);
}

template <auto Method>
static void bind_string_compat_method(const char *p_name, const Vector<String> &p_arg_names = {}, const Vector<Variant> &p_default_args = {}) {
	bind_string_method<Method>(p_name, p_arg_names, p_default_args, true);
}

template <typename T, typename R, void (*Method)(Variant *, const Variant **, int, Variant &, Callable::CallError &)>
static void bind_vararg(const char *p_name, const Vector<PropertyInfo> &p_args = {}, bool p_compat = false) {
	MethodInfo method_info;
	Vector<String> arg_names;
	for (const PropertyInfo &arg : p_args) {
		method_info.arguments.push_back(arg);
		arg_names.push_back(arg.name);
	}
	register_builtin_method(GetTypeInfo<T>::VARIANT_TYPE, StringName(p_name), create_variant_vararg_bind<T, R, Method>(method_info), arg_names, {}, p_compat, &vc_vararg_ptrcall<T, R, Method>);
}

template <typename T, typename R, void (*Method)(Variant *, const Variant **, int, Variant &, Callable::CallError &)>
static void bind_compat_vararg(const char *p_name, const Vector<PropertyInfo> &p_args = {}) {
	bind_vararg<T, R, Method>(p_name, p_args, true);
}

static void _register_variant_builtin_methods_string() {
	/* String */

	bind_string_method<&String::casecmp_to>("casecmp_to", { "to" });
	bind_string_method<&String::nocasecmp_to>("nocasecmp_to", { "to" });
	bind_string_method<&String::naturalcasecmp_to>("naturalcasecmp_to", { "to" });
	bind_string_method<&String::naturalnocasecmp_to>("naturalnocasecmp_to", { "to" });
	bind_string_method<&String::filecasecmp_to>("filecasecmp_to", { "to" });
	bind_string_method<&String::filenocasecmp_to>("filenocasecmp_to", { "to" });
	bind_string_method<&String::length>("length");
	bind_string_method<&String::substr>("substr", { "from", "len" }, { -1 });
	bind_string_method<static_cast<String (String::*)(const String &, int) const>(&String::get_slice)>("get_slice", { "delimiter", "slice" });
	bind_string_method<&String::get_slicec>("get_slicec", { "delimiter", "slice" });
	bind_string_method<static_cast<int (String::*)(const String &) const>(&String::get_slice_count)>("get_slice_count", { "delimiter" });
	bind_string_method<static_cast<int (String::*)(const String &, int) const>(&String::find)>("find", { "what", "from" }, { 0 });
	bind_string_method<static_cast<int (String::*)(const String &, int) const>(&String::findn)>("findn", { "what", "from" }, { 0 });
	bind_string_method<static_cast<int (String::*)(const String &, int, int) const>(&String::count)>("count", { "what", "from", "to" }, { 0, 0 });
	bind_string_method<static_cast<int (String::*)(const String &, int, int) const>(&String::countn)>("countn", { "what", "from", "to" }, { 0, 0 });
	bind_string_method<static_cast<int (String::*)(const String &, int) const>(&String::rfind)>("rfind", { "what", "from" }, { -1 });
	bind_string_method<static_cast<int (String::*)(const String &, int) const>(&String::rfindn)>("rfindn", { "what", "from" }, { -1 });
	bind_string_method<&String::match>("match", { "expr" });
	bind_string_method<&String::matchn>("matchn", { "expr" });
	bind_string_method<static_cast<bool (String::*)(const String &) const>(&String::begins_with)>("begins_with", { "text" });
	bind_string_method<static_cast<bool (String::*)(const String &) const>(&String::ends_with)>("ends_with", { "text" });
	bind_string_method<&String::is_subsequence_of>("is_subsequence_of", { "text" });
	bind_string_method<&String::is_subsequence_ofn>("is_subsequence_ofn", { "text" });
	bind_string_method<&String::bigrams>("bigrams");
	bind_string_method<&String::similarity>("similarity", { "text" });

	bind_string_method<&String::format>("format", { "values", "placeholder" }, { "{_}" });
	bind_string_method<static_cast<String (String::*)(const String &, const String &) const>(&String::replace)>("replace", { "what", "forwhat" });
	bind_string_method<static_cast<String (String::*)(const String &, const String &) const>(&String::replacen)>("replacen", { "what", "forwhat" });
	bind_string_method<&String::replace_char>("replace_char", { "key", "with" });
	bind_string_method<static_cast<String (String::*)(const String &, char32_t) const>(&String::replace_chars)>("replace_chars", { "keys", "with" });
	bind_string_method<&String::remove_char>("remove_char", { "what" });
	bind_string_method<static_cast<String (String::*)(const String &) const>(&String::remove_chars)>("remove_chars", { "chars" });
	bind_string_method<&String::repeat>("repeat", { "count" });
	bind_string_method<&String::reverse>("reverse");
	bind_string_method<&String::insert>("insert", { "position", "what" });
	bind_string_method<&String::erase>("erase", { "position", "chars" }, { 1 });
	bind_string_method<&String::capitalize>("capitalize");
	bind_string_method<&String::to_camel_case>("to_camel_case");
	bind_string_method<&String::to_pascal_case>("to_pascal_case");
	bind_string_method<&String::to_snake_case>("to_snake_case");
	bind_string_method<&String::to_kebab_case>("to_kebab_case");
	bind_string_method<static_cast<Vector<String> (String::*)(const String &, bool, int) const>(&String::split)>("split", { "delimiter", "allow_empty", "maxsplit" }, { "", true, 0 });
	bind_string_method<static_cast<Vector<String> (String::*)(const String &, bool, int) const>(&String::rsplit)>("rsplit", { "delimiter", "allow_empty", "maxsplit" }, { "", true, 0 });
	bind_string_method<&String::split_floats>("split_floats", { "delimiter", "allow_empty" }, { true });
	bind_string_method<&String::join>("join", { "parts" });

	bind_string_method<&String::to_upper>("to_upper");
	bind_string_method<&String::to_lower>("to_lower");

	bind_string_method<&String::left>("left", { "length" });
	bind_string_method<&String::right>("right", { "length" });

	bind_string_method<&String::strip_edges>("strip_edges", { "left", "right" }, { true, true });
	bind_string_method<&String::strip_escapes>("strip_escapes");
	bind_string_method<&String::lstrip>("lstrip", { "chars" });
	bind_string_method<&String::rstrip>("rstrip", { "chars" });
	bind_string_method<&String::get_extension>("get_extension");
	bind_string_method<&String::get_basename>("get_basename");
	bind_string_method<&String::path_join>("path_join", { "path" });
	bind_string_method<&String::unicode_at>("unicode_at", { "at" });
	bind_string_method<&String::indent>("indent", { "prefix" });
	bind_string_method<&String::dedent>("dedent");
	bind_method<static_cast<uint32_t (String::*)() const>(&String::hash)>("hash");
	bind_string_method<&String::md5_text>("md5_text");
	bind_string_method<&String::sha1_text>("sha1_text");
	bind_string_method<&String::sha256_text>("sha256_text");
	bind_string_method<&String::md5_buffer>("md5_buffer");
	bind_string_method<&String::sha1_buffer>("sha1_buffer");
	bind_string_method<&String::sha256_buffer>("sha256_buffer");
	bind_string_method<&String::is_empty>("is_empty");
	bind_string_method<static_cast<bool (String::*)(const String &) const>(&String::contains)>("contains", { "what" });
	bind_string_method<static_cast<bool (String::*)(const String &) const>(&String::containsn)>("containsn", { "what" });

	bind_string_method<&String::is_absolute_path>("is_absolute_path");
	bind_string_method<&String::is_relative_path>("is_relative_path");
	bind_string_method<&String::simplify_path>("simplify_path");
	bind_string_method<&String::get_base_dir>("get_base_dir");
	bind_string_method<&String::get_file>("get_file");
	bind_string_method<&String::xml_escape>("xml_escape", { "escape_quotes" }, { false });
	bind_string_method<&String::xml_unescape>("xml_unescape");
	bind_string_method<&String::uri_encode>("uri_encode");
	bind_string_method<&String::uri_decode>("uri_decode");
	bind_string_method<&String::uri_file_decode>("uri_file_decode");
	bind_string_method<&String::c_escape>("c_escape");
	bind_string_method<&String::c_unescape>("c_unescape");
	bind_string_method<&String::json_escape>("json_escape");

	bind_string_method<&String::validate_node_name>("validate_node_name");
	bind_string_method<&String::validate_filename>("validate_filename");

	bind_string_method<&String::is_valid_ascii_identifier>("is_valid_ascii_identifier");
	bind_string_method<&String::is_valid_unicode_identifier>("is_valid_unicode_identifier");
	bind_string_method<&String::is_valid_identifier>("is_valid_identifier");
	bind_string_method<&String::is_valid_int>("is_valid_int");
	bind_string_method<&String::is_valid_float>("is_valid_float");
	bind_string_method<&String::is_valid_hex_number>("is_valid_hex_number", { "with_prefix" }, { false });
	bind_string_method<&String::is_valid_html_color>("is_valid_html_color");
	bind_string_method<&String::is_valid_ip_address>("is_valid_ip_address");
	bind_string_method<&String::is_valid_filename>("is_valid_filename");

	bind_string_method<static_cast<int64_t (String::*)() const>(&String::to_int)>("to_int");
	bind_string_method<static_cast<double (String::*)() const>(&String::to_float)>("to_float");
	bind_string_method<&String::hex_to_int>("hex_to_int");
	bind_string_method<&String::bin_to_int>("bin_to_int");

	bind_string_method<&String::lpad>("lpad", { "min_length", "character" }, { " " });
	bind_string_method<&String::rpad>("rpad", { "min_length", "character" }, { " " });
	bind_string_method<&String::pad_decimals>("pad_decimals", { "digits" });
	bind_string_method<&String::pad_zeros>("pad_zeros", { "digits" });
	bind_string_method<static_cast<String (String::*)(const String &) const>(&String::trim_prefix)>("trim_prefix", { "prefix" });
	bind_string_method<static_cast<String (String::*)(const String &) const>(&String::trim_suffix)>("trim_suffix", { "suffix" });

	bind_string_method<&String::to_ascii_buffer>("to_ascii_buffer");
	bind_string_method<&String::to_utf8_buffer>("to_utf8_buffer");
	bind_string_method<&String::to_utf16_buffer>("to_utf16_buffer");
	bind_string_method<&String::to_utf32_buffer>("to_utf32_buffer");
	bind_string_method<&String::to_wchar_buffer>("to_wchar_buffer");
	bind_string_method<&String::to_multibyte_char_buffer>("to_multibyte_char_buffer", { "encoding" }, { String() });
	bind_string_method<&String::hex_decode>("hex_decode");

	bind_static_method<String, static_cast<String (*)(double)>(&String::num_scientific)>("num_scientific", { "number" });
	bind_static_method<String, &String::num>("num", { "number", "decimals" }, { -1 });
	bind_static_method<String, &String::num_int64>("num_int64", { "number", "base", "capitalize_hex" }, { 10, false });
	bind_static_method<String, &String::num_uint64>("num_uint64", { "number", "base", "capitalize_hex" }, { 10, false });
	bind_static_method<String, &String::chr>("chr", { "code" });
	bind_static_method<String, &String::humanize_size>("humanize_size", { "size" });

	/* StringName */

	bind_method<&StringName::hash>("hash");
}

static void _register_variant_builtin_methods_math() {
	/* Vector2 */

	bind_method<&Vector2::angle>("angle");
	bind_method<&Vector2::angle_to>("angle_to", { "to" });
	bind_method<&Vector2::angle_to_point>("angle_to_point", { "to" });
	bind_method<&Vector2::direction_to>("direction_to", { "to" });
	bind_method<&Vector2::distance_to>("distance_to", { "to" });
	bind_method<&Vector2::distance_squared_to>("distance_squared_to", { "to" });
	bind_method<&Vector2::length>("length");
	bind_method<&Vector2::length_squared>("length_squared");
	bind_method<&Vector2::limit_length>("limit_length", { "length" }, { 1.0 });
	bind_method<&Vector2::normalized>("normalized");
	bind_method<&Vector2::is_normalized>("is_normalized");
	bind_method<&Vector2::is_equal_approx>("is_equal_approx", { "to" });
	bind_method<&Vector2::is_zero_approx>("is_zero_approx");
	bind_method<&Vector2::is_finite>("is_finite");
	bind_method<&Vector2::inverse>("inverse");
	bind_method<&Vector2::posmod>("posmod", { "mod" });
	bind_method<&Vector2::posmodv>("posmodv", { "modv" });
	bind_method<&Vector2::project>("project", { "b" });
	bind_method<&Vector2::lerp>("lerp", { "to", "weight" });
	bind_method<&Vector2::slerp>("slerp", { "to", "weight" });
	bind_method<&Vector2::cubic_interpolate>("cubic_interpolate", { "b", "pre_a", "post_b", "weight" });
	bind_method<&Vector2::cubic_interpolate_in_time>("cubic_interpolate_in_time", { "b", "pre_a", "post_b", "weight", "b_t", "pre_a_t", "post_b_t" });
	bind_method<&Vector2::bezier_interpolate>("bezier_interpolate", { "control_1", "control_2", "end", "t" });
	bind_method<&Vector2::bezier_derivative>("bezier_derivative", { "control_1", "control_2", "end", "t" });
	bind_method<&Vector2::max_axis_index>("max_axis_index");
	bind_method<&Vector2::min_axis_index>("min_axis_index");
	bind_method<&Vector2::move_toward>("move_toward", { "to", "delta" });
	bind_method<&Vector2::rotated>("rotated", { "angle" });
	bind_method<&Vector2::orthogonal>("orthogonal");
	bind_method<&Vector2::floor>("floor");
	bind_method<&Vector2::ceil>("ceil");
	bind_method<&Vector2::round>("round");
	bind_method<&Vector2::aspect>("aspect");
	bind_method<&Vector2::dot>("dot", { "with" });
	bind_method<&Vector2::slide>("slide", { "n" });
	bind_method<&Vector2::bounce>("bounce", { "n" });
	bind_method<&Vector2::reflect>("reflect", { "line" });
	bind_method<&Vector2::cross>("cross", { "with" });
	bind_method<&Vector2::abs>("abs");
	bind_method<&Vector2::sign>("sign");
	bind_method<&Vector2::clamp>("clamp", { "min", "max" });
	bind_method<&Vector2::clampf>("clampf", { "min", "max" });
	bind_method<&Vector2::snapped>("snapped", { "step" });
	bind_method<&Vector2::snappedf>("snappedf", { "step" });
	bind_method<&Vector2::min>("min", { "with" });
	bind_method<&Vector2::minf>("minf", { "with" });
	bind_method<&Vector2::max>("max", { "with" });
	bind_method<&Vector2::maxf>("maxf", { "with" });

	bind_static_method<Vector2, &Vector2::from_angle>("from_angle", { "angle" });

	/* Vector2i */

	bind_method<&Vector2i::aspect>("aspect");
	bind_method<&Vector2i::max_axis_index>("max_axis_index");
	bind_method<&Vector2i::min_axis_index>("min_axis_index");
	bind_method<&Vector2i::distance_to>("distance_to", { "to" });
	bind_method<&Vector2i::distance_squared_to>("distance_squared_to", { "to" });
	bind_method<&Vector2i::length>("length");
	bind_method<&Vector2i::length_squared>("length_squared");
	bind_method<&Vector2i::sign>("sign");
	bind_method<&Vector2i::abs>("abs");
	bind_method<&Vector2i::clamp>("clamp", { "min", "max" });
	bind_method<&Vector2i::clampi>("clampi", { "min", "max" });
	bind_method<&Vector2i::snapped>("snapped", { "step" });
	bind_method<&Vector2i::snappedi>("snappedi", { "step" });
	bind_method<&Vector2i::min>("min", { "with" });
	bind_method<&Vector2i::mini>("mini", { "with" });
	bind_method<&Vector2i::max>("max", { "with" });
	bind_method<&Vector2i::maxi>("maxi", { "with" });

	/* Rect2 */

	bind_method<&Rect2::get_center>("get_center");
	bind_method<&Rect2::get_area>("get_area");
	bind_method<&Rect2::has_area>("has_area");
	bind_method<&Rect2::has_point>("has_point", { "point" });
	bind_method<&Rect2::is_equal_approx>("is_equal_approx", { "rect" });
	bind_method<&Rect2::is_finite>("is_finite");
	bind_method<&Rect2::intersects>("intersects", { "b", "include_borders" }, { false });
	bind_method<&Rect2::encloses>("encloses", { "b" });
	bind_method<&Rect2::intersection>("intersection", { "b" });
	bind_method<&Rect2::merge>("merge", { "b" });
	bind_method<&Rect2::expand>("expand", { "to" });
	bind_method<&Rect2::get_support>("get_support", { "direction" });
	bind_method<&Rect2::grow>("grow", { "amount" });
	bind_method<&Rect2::grow_side_bind>("grow_side", { "side", "amount" });
	bind_method<&Rect2::grow_individual>("grow_individual", { "left", "top", "right", "bottom" });
	bind_method<&Rect2::abs>("abs");

	/* Rect2i */

	bind_method<&Rect2i::get_center>("get_center");
	bind_method<&Rect2i::get_area>("get_area");
	bind_method<&Rect2i::has_area>("has_area");
	bind_method<&Rect2i::has_point>("has_point", { "point" });
	bind_method<&Rect2i::intersects>("intersects", { "b" });
	bind_method<&Rect2i::encloses>("encloses", { "b" });
	bind_method<&Rect2i::intersection>("intersection", { "b" });
	bind_method<&Rect2i::merge>("merge", { "b" });
	bind_method<&Rect2i::expand>("expand", { "to" });
	bind_method<&Rect2i::grow>("grow", { "amount" });
	bind_method<&Rect2i::grow_side_bind>("grow_side", { "side", "amount" });
	bind_method<&Rect2i::grow_individual>("grow_individual", { "left", "top", "right", "bottom" });
	bind_method<&Rect2i::abs>("abs");

	/* Vector3 */

	bind_method<&Vector3::min_axis_index>("min_axis_index");
	bind_method<&Vector3::max_axis_index>("max_axis_index");
	bind_method<&Vector3::angle_to>("angle_to", { "to" });
	bind_method<&Vector3::signed_angle_to>("signed_angle_to", { "to", "axis" });
	bind_method<&Vector3::direction_to>("direction_to", { "to" });
	bind_method<&Vector3::distance_to>("distance_to", { "to" });
	bind_method<&Vector3::distance_squared_to>("distance_squared_to", { "to" });
	bind_method<&Vector3::length>("length");
	bind_method<&Vector3::length_squared>("length_squared");
	bind_method<&Vector3::limit_length>("limit_length", { "length" }, { 1.0 });
	bind_method<&Vector3::normalized>("normalized");
	bind_method<&Vector3::is_normalized>("is_normalized");
	bind_method<&Vector3::is_equal_approx>("is_equal_approx", { "to" });
	bind_method<&Vector3::is_zero_approx>("is_zero_approx");
	bind_method<&Vector3::is_finite>("is_finite");
	bind_method<&Vector3::inverse>("inverse");
	bind_method<&Vector3::clamp>("clamp", { "min", "max" });
	bind_method<&Vector3::clampf>("clampf", { "min", "max" });
	bind_method<&Vector3::snapped>("snapped", { "step" });
	bind_method<&Vector3::snappedf>("snappedf", { "step" });
	bind_method<&Vector3::rotated>("rotated", { "axis", "angle" });
	bind_method<&Vector3::lerp>("lerp", { "to", "weight" });
	bind_method<&Vector3::slerp>("slerp", { "to", "weight" });
	bind_method<&Vector3::cubic_interpolate>("cubic_interpolate", { "b", "pre_a", "post_b", "weight" });
	bind_method<&Vector3::cubic_interpolate_in_time>("cubic_interpolate_in_time", { "b", "pre_a", "post_b", "weight", "b_t", "pre_a_t", "post_b_t" });
	bind_method<&Vector3::bezier_interpolate>("bezier_interpolate", { "control_1", "control_2", "end", "t" });
	bind_method<&Vector3::bezier_derivative>("bezier_derivative", { "control_1", "control_2", "end", "t" });
	bind_method<&Vector3::move_toward>("move_toward", { "to", "delta" });
	bind_method<&Vector3::dot>("dot", { "with" });
	bind_method<&Vector3::cross>("cross", { "with" });
	bind_method<&Vector3::outer>("outer", { "with" });
	bind_method<&Vector3::abs>("abs");
	bind_method<&Vector3::floor>("floor");
	bind_method<&Vector3::ceil>("ceil");
	bind_method<&Vector3::round>("round");
	bind_method<&Vector3::posmod>("posmod", { "mod" });
	bind_method<&Vector3::posmodv>("posmodv", { "modv" });
	bind_method<&Vector3::project>("project", { "b" });
	bind_method<&Vector3::slide>("slide", { "n" });
	bind_method<&Vector3::bounce>("bounce", { "n" });
	bind_method<&Vector3::reflect>("reflect", { "n" });
	bind_method<&Vector3::sign>("sign");
	bind_method<&Vector3::octahedron_encode>("octahedron_encode");
	bind_method<&Vector3::min>("min", { "with" });
	bind_method<&Vector3::minf>("minf", { "with" });
	bind_method<&Vector3::max>("max", { "with" });
	bind_method<&Vector3::maxf>("maxf", { "with" });
	bind_static_method<Vector3, &Vector3::octahedron_decode>("octahedron_decode", { "uv" });

	/* Vector3i */

	bind_method<&Vector3i::min_axis_index>("min_axis_index");
	bind_method<&Vector3i::max_axis_index>("max_axis_index");
	bind_method<&Vector3i::distance_to>("distance_to", { "to" });
	bind_method<&Vector3i::distance_squared_to>("distance_squared_to", { "to" });
	bind_method<&Vector3i::length>("length");
	bind_method<&Vector3i::length_squared>("length_squared");
	bind_method<&Vector3i::sign>("sign");
	bind_method<&Vector3i::abs>("abs");
	bind_method<&Vector3i::clamp>("clamp", { "min", "max" });
	bind_method<&Vector3i::clampi>("clampi", { "min", "max" });
	bind_method<&Vector3i::snapped>("snapped", { "step" });
	bind_method<&Vector3i::snappedi>("snappedi", { "step" });
	bind_method<&Vector3i::min>("min", { "with" });
	bind_method<&Vector3i::mini>("mini", { "with" });
	bind_method<&Vector3i::max>("max", { "with" });
	bind_method<&Vector3i::maxi>("maxi", { "with" });

	/* Vector4 */

	bind_method<&Vector4::min_axis_index>("min_axis_index");
	bind_method<&Vector4::max_axis_index>("max_axis_index");
	bind_method<&Vector4::length>("length");
	bind_method<&Vector4::length_squared>("length_squared");
	bind_method<&Vector4::abs>("abs");
	bind_method<&Vector4::sign>("sign");
	bind_method<&Vector4::floor>("floor");
	bind_method<&Vector4::ceil>("ceil");
	bind_method<&Vector4::round>("round");
	bind_method<&Vector4::lerp>("lerp", { "to", "weight" });
	bind_method<&Vector4::cubic_interpolate>("cubic_interpolate", { "b", "pre_a", "post_b", "weight" });
	bind_method<&Vector4::cubic_interpolate_in_time>("cubic_interpolate_in_time", { "b", "pre_a", "post_b", "weight", "b_t", "pre_a_t", "post_b_t" });
	bind_method<&Vector4::posmod>("posmod", { "mod" });
	bind_method<&Vector4::posmodv>("posmodv", { "modv" });
	bind_method<&Vector4::snapped>("snapped", { "step" });
	bind_method<&Vector4::snappedf>("snappedf", { "step" });
	bind_method<&Vector4::clamp>("clamp", { "min", "max" });
	bind_method<&Vector4::clampf>("clampf", { "min", "max" });
	bind_method<&Vector4::normalized>("normalized");
	bind_method<&Vector4::is_normalized>("is_normalized");
	bind_method<&Vector4::direction_to>("direction_to", { "to" });
	bind_method<&Vector4::distance_to>("distance_to", { "to" });
	bind_method<&Vector4::distance_squared_to>("distance_squared_to", { "to" });
	bind_method<&Vector4::dot>("dot", { "with" });
	bind_method<&Vector4::inverse>("inverse");
	bind_method<&Vector4::is_equal_approx>("is_equal_approx", { "to" });
	bind_method<&Vector4::is_zero_approx>("is_zero_approx");
	bind_method<&Vector4::is_finite>("is_finite");
	bind_method<&Vector4::min>("min", { "with" });
	bind_method<&Vector4::minf>("minf", { "with" });
	bind_method<&Vector4::max>("max", { "with" });
	bind_method<&Vector4::maxf>("maxf", { "with" });

	/* Vector4i */

	bind_method<&Vector4i::min_axis_index>("min_axis_index");
	bind_method<&Vector4i::max_axis_index>("max_axis_index");
	bind_method<&Vector4i::length>("length");
	bind_method<&Vector4i::length_squared>("length_squared");
	bind_method<&Vector4i::sign>("sign");
	bind_method<&Vector4i::abs>("abs");
	bind_method<&Vector4i::clamp>("clamp", { "min", "max" });
	bind_method<&Vector4i::clampi>("clampi", { "min", "max" });
	bind_method<&Vector4i::snapped>("snapped", { "step" });
	bind_method<&Vector4i::snappedi>("snappedi", { "step" });
	bind_method<&Vector4i::min>("min", { "with" });
	bind_method<&Vector4i::mini>("mini", { "with" });
	bind_method<&Vector4i::max>("max", { "with" });
	bind_method<&Vector4i::maxi>("maxi", { "with" });
	bind_method<&Vector4i::distance_to>("distance_to", { "to" });
	bind_method<&Vector4i::distance_squared_to>("distance_squared_to", { "to" });

	/* Plane */

	bind_method<&Plane::normalized>("normalized");
	bind_method<&Plane::get_center>("get_center");
	bind_method<&Plane::is_equal_approx>("is_equal_approx", { "to_plane" });
	bind_method<&Plane::is_finite>("is_finite");
	bind_method<&Plane::is_point_over>("is_point_over", { "point" });
	bind_method<&Plane::distance_to>("distance_to", { "point" });
	bind_method<&Plane::has_point>("has_point", { "point", "tolerance" }, { CMP_EPSILON });
	bind_method<&Plane::project>("project", { "point" });
	bind_method<&Plane::intersect_3_bind>("intersect_3", { "b", "c" });
	bind_method<&Plane::intersects_ray_bind>("intersects_ray", { "from", "dir" });
	bind_method<&Plane::intersects_segment_bind>("intersects_segment", { "from", "to" });

	/* Quaternion */

	bind_method<&Quaternion::length>("length");
	bind_method<&Quaternion::length_squared>("length_squared");
	bind_method<&Quaternion::normalized>("normalized");
	bind_method<&Quaternion::is_normalized>("is_normalized");
	bind_method<&Quaternion::is_equal_approx>("is_equal_approx", { "to" });
	bind_method<&Quaternion::is_finite>("is_finite");
	bind_method<&Quaternion::inverse>("inverse");
	bind_method<&Quaternion::log>("log");
	bind_method<&Quaternion::exp>("exp");
	bind_method<&Quaternion::angle_to>("angle_to", { "to" });
	bind_method<&Quaternion::dot>("dot", { "with" });
	bind_method<&Quaternion::slerp>("slerp", { "to", "weight" });
	bind_method<&Quaternion::slerpni>("slerpni", { "to", "weight" });
	bind_method<&Quaternion::spherical_cubic_interpolate>("spherical_cubic_interpolate", { "b", "pre_a", "post_b", "weight" });
	bind_method<&Quaternion::spherical_cubic_interpolate_in_time>("spherical_cubic_interpolate_in_time", { "b", "pre_a", "post_b", "weight", "b_t", "pre_a_t", "post_b_t" });
	bind_method<&Quaternion::get_euler>("get_euler", { "order" }, { (int64_t)EulerOrder::YXZ });
	bind_static_method<Quaternion, &Quaternion::from_euler>("from_euler", { "euler" });
	bind_method<&Quaternion::get_axis>("get_axis");
	bind_method<&Quaternion::get_angle>("get_angle");

	/* Color */

	bind_method<&Color::to_argb32>("to_argb32");
	bind_method<&Color::to_abgr32>("to_abgr32");
	bind_method<&Color::to_rgba32>("to_rgba32");
	bind_method<&Color::to_argb64>("to_argb64");
	bind_method<&Color::to_abgr64>("to_abgr64");
	bind_method<&Color::to_rgba64>("to_rgba64");
	bind_method<&Color::to_html>("to_html", { "with_alpha" }, { true });

	bind_method<&Color::clamp>("clamp", { "min", "max" }, { Color(0, 0, 0, 0), Color(1, 1, 1, 1) });
	bind_method<&Color::inverted>("inverted");
	bind_method<&Color::lerp>("lerp", { "to", "weight" });
	bind_method<&Color::lightened>("lightened", { "amount" });
	bind_method<&Color::darkened>("darkened", { "amount" });
	bind_method<&Color::blend>("blend", { "over" });
	bind_method<&Color::get_luminance>("get_luminance");
	bind_method<&Color::srgb_to_linear>("srgb_to_linear");
	bind_method<&Color::linear_to_srgb>("linear_to_srgb");

	bind_method<&Color::is_equal_approx>("is_equal_approx", { "to" });

	bind_static_method<Color, &Color::hex>("hex", { "hex" });
	bind_static_method<Color, &Color::hex64>("hex64", { "hex" });
	bind_static_method<Color, &Color::html>("html", { "rgba" });
	bind_static_method<Color, &Color::html_is_valid>("html_is_valid", { "color" });

	bind_static_method<Color, &Color::from_string>("from_string", { "str", "default" });
	bind_static_method<Color, &Color::from_hsv>("from_hsv", { "h", "s", "v", "alpha" }, { 1.0 });
	bind_static_method<Color, &Color::from_ok_hsl>("from_ok_hsl", { "h", "s", "l", "alpha" }, { 1.0 });
	bind_static_method<Color, &Color::from_rgbe9995>("from_rgbe9995", { "rgbe" });
	bind_static_method<Color, &Color::from_rgba8>("from_rgba8", { "r8", "g8", "b8", "a8" }, { 255 });
}

VARIANT_ENUM_CAST_EXT(ResourceDeepDuplicateMode, Resource::DeepDuplicateMode);

static void _register_variant_builtin_methods_misc() {
	/* RID */

	bind_method<&RID::is_valid>("is_valid");
	bind_method<&RID::get_id>("get_id");

	/* NodePath */

	bind_method<&NodePath::is_absolute>("is_absolute");
	bind_method<&NodePath::get_name_count>("get_name_count");
	bind_method<&NodePath::get_name>("get_name", { "idx" });
	bind_method<&NodePath::get_subname_count>("get_subname_count");
	bind_method<&NodePath::hash>("hash");
	bind_method<&NodePath::get_subname>("get_subname", { "idx" });
	bind_method<&NodePath::get_concatenated_names>("get_concatenated_names");
	bind_method<&NodePath::get_concatenated_subnames>("get_concatenated_subnames");
	bind_method<&NodePath::slice>("slice", { "begin", "end" }, { INT_MAX });
	bind_method<&NodePath::get_as_property_path>("get_as_property_path");
	bind_method<&NodePath::is_empty>("is_empty");

	/* Callable */

	bind_static_method<Callable, &Callable::create>("create", { "variant", "method" });
	bind_method<&Callable::callv>("callv", { "arguments" });
	bind_method<&Callable::is_null>("is_null");
	bind_method<&Callable::is_custom>("is_custom");
	bind_method<&Callable::is_standard>("is_standard");
	bind_method<&Callable::is_valid>("is_valid");
	bind_method<&Callable::get_object>("get_object");
	bind_method<&Callable::get_object_id>("get_object_id");
	bind_method<&Callable::get_method>("get_method");
	bind_function<_VariantCall::func_Callable_get_argument_count>("get_argument_count");
	bind_method<&Callable::get_bound_arguments_count>("get_bound_arguments_count");
	bind_method<&Callable::get_bound_arguments>("get_bound_arguments");
	bind_method<&Callable::get_unbound_arguments_count>("get_unbound_arguments_count");
	bind_method<&Callable::hash>("hash");
	bind_method<&Callable::bindv>("bindv", { "arguments" });
	bind_method<&Callable::unbind>("unbind", { "argcount" });

	bind_vararg<Callable, Variant, _VariantCall::func_Callable_call>("call");
	bind_vararg<Callable, void, _VariantCall::func_Callable_call_deferred>("call_deferred");
	bind_vararg<Callable, void, _VariantCall::func_Callable_rpc>("rpc");
	bind_vararg<Callable, void, _VariantCall::func_Callable_rpc_id>("rpc_id", { PropertyInfo(Variant::INT, "peer_id") });
	bind_vararg<Callable, Callable, _VariantCall::func_Callable_bind>("bind");

	/* Signal */

	bind_method<&Signal::is_null>("is_null");
	bind_method<&Signal::get_object>("get_object");
	bind_method<&Signal::get_object_id>("get_object_id");
	bind_method<&Signal::get_name>("get_name");

	bind_method<&Signal::connect>("connect", { "callable", "flags" }, { 0 });
	bind_method<&Signal::disconnect>("disconnect", { "callable" });
	bind_method<&Signal::is_connected>("is_connected", { "callable" });
	bind_method<&Signal::get_connections>("get_connections");
	bind_method<&Signal::has_connections>("has_connections");

	bind_vararg<Signal, void, _VariantCall::func_Signal_emit>("emit");

	/* Transform2D */

	bind_method<&Transform2D::inverse>("inverse");
	bind_method<&Transform2D::affine_inverse>("affine_inverse");
	bind_method<&Transform2D::get_rotation>("get_rotation");
	bind_method<&Transform2D::get_origin>("get_origin");
	bind_method<&Transform2D::get_scale>("get_scale");
	bind_method<&Transform2D::get_skew>("get_skew");
	bind_method<&Transform2D::orthonormalized>("orthonormalized");
	bind_method<&Transform2D::rotated>("rotated", { "angle" });
	bind_method<&Transform2D::rotated_local>("rotated_local", { "angle" });
	bind_method<&Transform2D::scaled>("scaled", { "scale" });
	bind_method<&Transform2D::scaled_local>("scaled_local", { "scale" });
	bind_method<&Transform2D::translated>("translated", { "offset" });
	bind_method<&Transform2D::translated_local>("translated_local", { "offset" });
	bind_method<&Transform2D::determinant>("determinant");
	bind_method<&Transform2D::basis_xform>("basis_xform", { "v" });
	bind_method<&Transform2D::basis_xform_inv>("basis_xform_inv", { "v" });
	bind_method<&Transform2D::interpolate_with>("interpolate_with", { "xform", "weight" });
	bind_method<&Transform2D::is_conformal>("is_conformal");
	bind_method<&Transform2D::is_equal_approx>("is_equal_approx", { "xform" });
	bind_method<&Transform2D::is_finite>("is_finite");
	// Do not bind functions like set_rotation, set_scale, set_skew, etc because this type is immutable and can't be modified.
	bind_method<&Transform2D::looking_at>("looking_at", { "target" }, { Vector2() });

	/* Basis */

	bind_method<&Basis::inverse>("inverse");
	bind_method<&Basis::transposed>("transposed");
	bind_method<&Basis::orthonormalized>("orthonormalized");
	bind_method<&Basis::determinant>("determinant");
	bind_method<static_cast<Basis (Basis::*)(const Vector3 &, real_t) const>(&Basis::rotated)>("rotated", { "axis", "angle" });
	bind_method<&Basis::scaled>("scaled", { "scale" });
	bind_method<&Basis::scaled_local>("scaled_local", { "scale" });
	bind_method<&Basis::get_scale>("get_scale");
	bind_method<&Basis::get_euler>("get_euler", { "order" }, { (int64_t)EulerOrder::YXZ });
	bind_method<&Basis::tdotx>("tdotx", { "with" });
	bind_method<&Basis::tdoty>("tdoty", { "with" });
	bind_method<&Basis::tdotz>("tdotz", { "with" });
	bind_method<&Basis::slerp>("slerp", { "to", "weight" });
	bind_method<&Basis::is_conformal>("is_conformal");
	bind_method<&Basis::is_equal_approx>("is_equal_approx", { "b" });
	bind_method<&Basis::is_finite>("is_finite");
	bind_method<&Basis::is_orthonormal>("is_orthonormal");
	bind_method<&Basis::get_rotation_quaternion>("get_rotation_quaternion");
	bind_static_method<Basis, &Basis::looking_at>("looking_at", { "target", "up", "use_model_front" }, { Vector3::UP, false });
	bind_static_method<Basis, &Basis::from_scale>("from_scale", { "scale" });
	bind_static_method<Basis, &Basis::from_euler>("from_euler", { "euler", "order" }, { (int64_t)EulerOrder::YXZ });

	/* AABB */

	bind_method<&AABB::abs>("abs");
	bind_method<&AABB::get_center>("get_center");
	bind_method<&AABB::get_volume>("get_volume");
	bind_method<&AABB::has_volume>("has_volume");
	bind_method<&AABB::has_surface>("has_surface");
	bind_method<&AABB::has_point>("has_point", { "point" });
	bind_method<&AABB::is_equal_approx>("is_equal_approx", { "aabb" });
	bind_method<&AABB::is_finite>("is_finite");
	bind_method<&AABB::intersects>("intersects", { "with" });
	bind_method<&AABB::encloses>("encloses", { "with" });
	bind_method<&AABB::intersects_plane>("intersects_plane", { "plane" });
	bind_method<&AABB::intersection>("intersection", { "with" });
	bind_method<&AABB::merge>("merge", { "with" });
	bind_method<&AABB::expand>("expand", { "to_point" });
	bind_method<&AABB::grow>("grow", { "by" });
	bind_method<&AABB::get_support>("get_support", { "direction" });
	bind_method<&AABB::get_longest_axis>("get_longest_axis");
	bind_method<&AABB::get_longest_axis_index>("get_longest_axis_index");
	bind_method<&AABB::get_longest_axis_size>("get_longest_axis_size");
	bind_method<&AABB::get_shortest_axis>("get_shortest_axis");
	bind_method<&AABB::get_shortest_axis_index>("get_shortest_axis_index");
	bind_method<&AABB::get_shortest_axis_size>("get_shortest_axis_size");
	bind_method<&AABB::get_endpoint>("get_endpoint", { "idx" });
	bind_method<&AABB::intersects_segment_bind>("intersects_segment", { "from", "to" });
	bind_method<&AABB::intersects_ray_bind>("intersects_ray", { "from", "dir" });

	/* Transform3D */

	bind_method<&Transform3D::inverse>("inverse");
	bind_method<&Transform3D::affine_inverse>("affine_inverse");
	bind_method<&Transform3D::orthonormalized>("orthonormalized");
	bind_method<&Transform3D::rotated>("rotated", { "axis", "angle" });
	bind_method<&Transform3D::rotated_local>("rotated_local", { "axis", "angle" });
	bind_method<&Transform3D::scaled>("scaled", { "scale" });
	bind_method<&Transform3D::scaled_local>("scaled_local", { "scale" });
	bind_method<&Transform3D::translated>("translated", { "offset" });
	bind_method<&Transform3D::translated_local>("translated_local", { "offset" });
	bind_method<&Transform3D::looking_at>("looking_at", { "target", "up", "use_model_front" }, { Vector3::UP, false });
	bind_method<&Transform3D::interpolate_with>("interpolate_with", { "xform", "weight" });
	bind_method<&Transform3D::is_equal_approx>("is_equal_approx", { "xform" });
	bind_method<&Transform3D::is_finite>("is_finite");

	/* Projection */

	bind_static_method<Projection, &Projection::create_depth_correction>("create_depth_correction", { "flip_y" });
	bind_static_method<Projection, &Projection::create_light_atlas_rect>("create_light_atlas_rect", { "rect" });
	bind_static_method<Projection, &Projection::create_perspective>("create_perspective", { "fovy", "aspect", "z_near", "z_far", "flip_fov" }, { false });
	bind_static_method<Projection, &Projection::create_perspective_hmd>("create_perspective_hmd", { "fovy", "aspect", "z_near", "z_far", "flip_fov", "eye", "intraocular_dist", "convergence_dist" });
	bind_static_method<Projection, &Projection::create_for_hmd>("create_for_hmd", { "eye", "aspect", "intraocular_dist", "display_width", "display_to_lens", "oversample", "z_near", "z_far" });
	bind_static_method<Projection, &Projection::create_orthogonal>("create_orthogonal", { "left", "right", "bottom", "top", "z_near", "z_far" });
	bind_static_method<Projection, &Projection::create_orthogonal_aspect>("create_orthogonal_aspect", { "size", "aspect", "z_near", "z_far", "flip_fov" }, { false });
	bind_static_method<Projection, &Projection::create_frustum>("create_frustum", { "left", "right", "bottom", "top", "z_near", "z_far" });
	bind_static_method<Projection, &Projection::create_frustum_aspect>("create_frustum_aspect", { "size", "aspect", "offset", "z_near", "z_far", "flip_fov" }, { false });
	bind_static_method<Projection, &Projection::create_fit_aabb>("create_fit_aabb", { "aabb" });

	bind_method<&Projection::determinant>("determinant");
	bind_method<&Projection::perspective_znear_adjusted>("perspective_znear_adjusted", { "new_znear" });
	bind_method<&Projection::get_projection_plane>("get_projection_plane", { "plane" });
	bind_method<&Projection::flipped_y>("flipped_y");
	bind_method<&Projection::jitter_offseted>("jitter_offseted", { "offset" });

	bind_static_method<Projection, &Projection::get_fovy>("get_fovy", { "fovx", "aspect" });

	bind_method<&Projection::get_z_far>("get_z_far");
	bind_method<&Projection::get_z_near>("get_z_near");
	bind_method<&Projection::get_aspect>("get_aspect");
	bind_method<&Projection::get_fov>("get_fov");
	bind_method<&Projection::is_orthogonal>("is_orthogonal");

	bind_method<&Projection::get_viewport_half_extents>("get_viewport_half_extents");
	bind_method<&Projection::get_far_plane_half_extents>("get_far_plane_half_extents");

	bind_method<&Projection::inverse>("inverse");
	bind_method<&Projection::get_pixels_per_meter>("get_pixels_per_meter", { "for_pixel_width" });
	bind_method<&Projection::get_lod_multiplier>("get_lod_multiplier");

	/* Dictionary */

	bind_method<&Dictionary::size>("size");
	bind_method<&Dictionary::is_empty>("is_empty");
	bind_method<&Dictionary::clear>("clear");
	bind_method<&Dictionary::assign>("assign", { "dictionary" });
	bind_method<&Dictionary::sort>("sort");
	bind_method<&Dictionary::merge>("merge", { "dictionary", "overwrite" }, { false });
	bind_method<&Dictionary::merged>("merged", { "dictionary", "overwrite" }, { false });
	bind_method<&Dictionary::has>("has", { "key" });
	bind_method<&Dictionary::has_all>("has_all", { "keys" });
	bind_method<&Dictionary::find_key>("find_key", { "value" });
	bind_method<&Dictionary::erase>("erase", { "key" });
	bind_method<&Dictionary::hash>("hash");
	bind_method<&Dictionary::keys>("keys");
	bind_method<&Dictionary::values>("values");
	bind_method<&Dictionary::duplicate>("duplicate", { "deep" }, { false });
	bind_method<&Dictionary::duplicate_deep>("duplicate_deep", { "deep_subresources_mode" }, { RESOURCE_DEEP_DUPLICATE_INTERNAL });
	bind_method<&Dictionary::get>("get", { "key", "default" }, { Variant() });
	bind_method<&Dictionary::get_or_add>("get_or_add", { "key", "default" }, { Variant() });
	bind_method<&Dictionary::set>("set", { "key", "value" });
	bind_method<&Dictionary::is_typed>("is_typed");
	bind_method<&Dictionary::is_typed_key>("is_typed_key");
	bind_method<&Dictionary::is_typed_value>("is_typed_value");
	bind_method<&Dictionary::is_same_typed>("is_same_typed", { "dictionary" });
	bind_method<&Dictionary::is_same_typed_key>("is_same_typed_key", { "dictionary" });
	bind_method<&Dictionary::is_same_typed_value>("is_same_typed_value", { "dictionary" });
	bind_method<&Dictionary::get_typed_key_builtin>("get_typed_key_builtin");
	bind_method<&Dictionary::get_typed_value_builtin>("get_typed_value_builtin");
	bind_method<&Dictionary::get_typed_key_class_name>("get_typed_key_class_name");
	bind_method<&Dictionary::get_typed_value_class_name>("get_typed_value_class_name");
	bind_method<&Dictionary::get_typed_key_script>("get_typed_key_script");
	bind_method<&Dictionary::get_typed_value_script>("get_typed_value_script");
	bind_method<&Dictionary::make_read_only>("make_read_only");
	bind_method<&Dictionary::is_read_only>("is_read_only");
	bind_method<&Dictionary::recursive_equal>("recursive_equal", { "dictionary", "recursion_count" });
}

template <typename T>
static constexpr auto vector_append_array = static_cast<void (Vector<T>::*)(const Vector<T> &)>(&Vector<T>::append_array);

static void _register_variant_builtin_methods_array() {
	/* Array */

	bind_method<&Array::size>("size");
	bind_method<&Array::is_empty>("is_empty");
	bind_method<&Array::clear>("clear");
	bind_method<&Array::hash>("hash");
	bind_method<&Array::assign>("assign", { "array" });
	bind_function<_VariantCall::func_Array_get>("get", { "index" });
	bind_functionnc<_VariantCall::func_Array_set>("set", { "index", "value" });
	bind_method<&Array::push_back>("push_back", { "value" });
	bind_method<&Array::push_front>("push_front", { "value" });
	bind_method<&Array::append>("append", { "value" });
	bind_method<&Array::append_array>("append_array", { "array" });
	bind_method<&Array::resize>("resize", { "size" });
	bind_method<&Array::insert>("insert", { "position", "value" });
	bind_method<&Array::remove_at>("remove_at", { "position" });
	bind_method<&Array::fill>("fill", { "value" });
	bind_method<&Array::erase>("erase", { "value" });
	bind_method<&Array::front>("front");
	bind_method<&Array::back>("back");
	bind_method<&Array::pick_random>("pick_random");
	bind_method<&Array::find>("find", { "what", "from" }, { 0 });
	bind_method<&Array::find_custom>("find_custom", { "callable", "from" }, { 0 });
	bind_method<&Array::rfind>("rfind", { "what", "from" }, { -1 });
	bind_method<&Array::rfind_custom>("rfind_custom", { "callable", "from" }, { -1 });
	bind_method<&Array::count>("count", { "value" });
	bind_method<&Array::has>("has", { "value" });
	bind_method<&Array::pop_back>("pop_back");
	bind_method<&Array::pop_front>("pop_front");
	bind_method<&Array::pop_at>("pop_at", { "position" });
	bind_method<&Array::sort>("sort");
	bind_method<&Array::sort_custom>("sort_custom", { "func" });
	bind_method<&Array::shuffle>("shuffle");
	bind_method<&Array::bsearch>("bsearch", { "value", "before" }, { true });
	bind_method<&Array::bsearch_custom>("bsearch_custom", { "value", "func", "before" }, { true });
	bind_method<&Array::reverse>("reverse");
	bind_method<&Array::duplicate>("duplicate", { "deep" }, { false });
	bind_method<&Array::duplicate_deep>("duplicate_deep", { "deep_subresources_mode" }, { RESOURCE_DEEP_DUPLICATE_INTERNAL });
	bind_method<&Array::slice>("slice", { "begin", "end", "step", "deep" }, { INT_MAX, 1, false });
	bind_method<&Array::filter>("filter", { "callable" });
	bind_method<&Array::map>("map", { "callable" });
	bind_method<&Array::reduce>("reduce", { "callable", "accum" }, { Variant() });
	bind_method<&Array::any>("any", { "callable" });
	bind_method<&Array::all>("all", { "callable" });
	bind_method<&Array::max>("max");
	bind_method<&Array::min>("min");
	bind_method<&Array::is_typed>("is_typed");
	bind_method<&Array::is_same_typed>("is_same_typed", { "array" });
	bind_method<&Array::get_typed_builtin>("get_typed_builtin");
	bind_method<&Array::get_typed_class_name>("get_typed_class_name");
	bind_method<&Array::get_typed_script>("get_typed_script");
	bind_method<&Array::make_read_only>("make_read_only");
	bind_method<&Array::is_read_only>("is_read_only");

	/* Packed*Array get/set (see VARCALL_ARRAY_GETTER_SETTER macro) */
	bind_function<_VariantCall::func_PackedByteArray_get>("get", { "index" });
	bind_function<_VariantCall::func_PackedColorArray_get>("get", { "index" });
	bind_function<_VariantCall::func_PackedFloat32Array_get>("get", { "index" });
	bind_function<_VariantCall::func_PackedFloat64Array_get>("get", { "index" });
	bind_function<_VariantCall::func_PackedInt32Array_get>("get", { "index" });
	bind_function<_VariantCall::func_PackedInt64Array_get>("get", { "index" });
	bind_function<_VariantCall::func_PackedStringArray_get>("get", { "index" });
	bind_function<_VariantCall::func_PackedVector2Array_get>("get", { "index" });
	bind_function<_VariantCall::func_PackedVector3Array_get>("get", { "index" });
	bind_function<_VariantCall::func_PackedVector4Array_get>("get", { "index" });

	bind_functionnc<_VariantCall::func_PackedByteArray_set>("set", { "index", "value" });
	bind_functionnc<_VariantCall::func_PackedColorArray_set>("set", { "index", "value" });
	bind_functionnc<_VariantCall::func_PackedFloat32Array_set>("set", { "index", "value" });
	bind_functionnc<_VariantCall::func_PackedFloat64Array_set>("set", { "index", "value" });
	bind_functionnc<_VariantCall::func_PackedInt32Array_set>("set", { "index", "value" });
	bind_functionnc<_VariantCall::func_PackedInt64Array_set>("set", { "index", "value" });
	bind_functionnc<_VariantCall::func_PackedStringArray_set>("set", { "index", "value" });
	bind_functionnc<_VariantCall::func_PackedVector2Array_set>("set", { "index", "value" });
	bind_functionnc<_VariantCall::func_PackedVector3Array_set>("set", { "index", "value" });
	bind_functionnc<_VariantCall::func_PackedVector4Array_set>("set", { "index", "value" });

	/* Byte Array */
	bind_method<&PackedByteArray::size>("size");
	bind_method<&PackedByteArray::is_empty>("is_empty");
	bind_method<&PackedByteArray::push_back>("push_back", { "value" });
	bind_method<&PackedByteArray::append>("append", { "value" });
	bind_method<vector_append_array<uint8_t>>("append_array", { "array" });
	bind_method<&PackedByteArray::remove_at>("remove_at", { "index" });
	bind_method<&PackedByteArray::insert>("insert", { "at_index", "value" });
	bind_method<&PackedByteArray::fill>("fill", { "value" });
	bind_method<&PackedByteArray::resize_initialized>("resize", { "new_size" });
	bind_method<&PackedByteArray::clear>("clear");
	bind_method<&PackedByteArray::has>("has", { "value" });
	bind_method<&PackedByteArray::reverse>("reverse");
	bind_method<&PackedByteArray::slice>("slice", { "begin", "end" }, { INT_MAX });
	bind_method<&PackedByteArray::sort>("sort");
	bind_method<&PackedByteArray::bsearch>("bsearch", { "value", "before" }, { true });
	bind_method<&PackedByteArray::duplicate>("duplicate");
#ifndef DISABLE_DEPRECATED
	bind_compat_functionnc<_VariantCall::_duplicate_bind_compat_112290<uint8_t>>("duplicate");
	bind_compat_functionnc<_VariantCall::_bsearch_bind_compat_112539<uint8_t>>("bsearch", { "value", "before" }, { true });
#endif
	bind_method<&PackedByteArray::find>("find", { "value", "from" }, { 0 });
	bind_method<&PackedByteArray::rfind>("rfind", { "value", "from" }, { -1 });
	bind_method<&PackedByteArray::count>("count", { "value" });
	bind_method<&PackedByteArray::erase>("erase", { "value" });

	bind_function<_VariantCall::func_PackedByteArray_get_string_from_ascii>("get_string_from_ascii");
	bind_function<_VariantCall::func_PackedByteArray_get_string_from_utf8>("get_string_from_utf8");
	bind_function<_VariantCall::func_PackedByteArray_get_string_from_utf16>("get_string_from_utf16");
	bind_function<_VariantCall::func_PackedByteArray_get_string_from_utf32>("get_string_from_utf32");
	bind_function<_VariantCall::func_PackedByteArray_get_string_from_wchar>("get_string_from_wchar");
	bind_function<_VariantCall::func_PackedByteArray_get_string_from_multibyte_char>("get_string_from_multibyte_char", { "encoding" }, { String() });
	bind_function<_VariantCall::func_PackedByteArray_hex_encode>("hex_encode");
	bind_function<_VariantCall::func_PackedByteArray_compress>("compress", { "compression_mode" }, { 0 });
	bind_function<_VariantCall::func_PackedByteArray_decompress>("decompress", { "buffer_size", "compression_mode" }, { 0 });
	bind_function<_VariantCall::func_PackedByteArray_decompress_dynamic>("decompress_dynamic", { "max_output_size", "compression_mode" }, { 0 });

	bind_function<_VariantCall::func_PackedByteArray_decode_u8>("decode_u8", { "byte_offset" });
	bind_function<_VariantCall::func_PackedByteArray_decode_s8>("decode_s8", { "byte_offset" });
	bind_function<_VariantCall::func_PackedByteArray_decode_u16>("decode_u16", { "byte_offset" });
	bind_function<_VariantCall::func_PackedByteArray_decode_s16>("decode_s16", { "byte_offset" });
	bind_function<_VariantCall::func_PackedByteArray_decode_u32>("decode_u32", { "byte_offset" });
	bind_function<_VariantCall::func_PackedByteArray_decode_s32>("decode_s32", { "byte_offset" });
	bind_function<_VariantCall::func_PackedByteArray_decode_u64>("decode_u64", { "byte_offset" });
	bind_function<_VariantCall::func_PackedByteArray_decode_s64>("decode_s64", { "byte_offset" });
	bind_function<_VariantCall::func_PackedByteArray_decode_half>("decode_half", { "byte_offset" });
	bind_function<_VariantCall::func_PackedByteArray_decode_float>("decode_float", { "byte_offset" });
	bind_function<_VariantCall::func_PackedByteArray_decode_double>("decode_double", { "byte_offset" });
	bind_function<_VariantCall::func_PackedByteArray_has_encoded_var>("has_encoded_var", { "byte_offset", "allow_objects" }, { false });
	bind_function<_VariantCall::func_PackedByteArray_decode_var>("decode_var", { "byte_offset", "allow_objects" }, { false });
	bind_function<_VariantCall::func_PackedByteArray_decode_var_size>("decode_var_size", { "byte_offset", "allow_objects" }, { false });

	bind_function<_VariantCall::func_PackedByteArray_decode_s32_array>("to_int32_array");
	bind_function<_VariantCall::func_PackedByteArray_decode_s64_array>("to_int64_array");
	bind_function<_VariantCall::func_PackedByteArray_decode_float_array>("to_float32_array");
	bind_function<_VariantCall::func_PackedByteArray_decode_double_array>("to_float64_array");
	bind_function<_VariantCall::func_PackedByteArray_decode_vector2_array>("to_vector2_array");
	bind_function<_VariantCall::func_PackedByteArray_decode_vector3_array>("to_vector3_array");
	bind_function<_VariantCall::func_PackedByteArray_decode_vector4_array>("to_vector4_array");
	bind_function<_VariantCall::func_PackedByteArray_decode_color_array>("to_color_array");

	bind_functionnc<_VariantCall::func_PackedByteArray_bswap16>("bswap16", { "offset", "count" }, { 0, -1 });
	bind_functionnc<_VariantCall::func_PackedByteArray_bswap32>("bswap32", { "offset", "count" }, { 0, -1 });
	bind_functionnc<_VariantCall::func_PackedByteArray_bswap64>("bswap64", { "offset", "count" }, { 0, -1 });

	bind_functionnc<_VariantCall::func_PackedByteArray_encode_u8>("encode_u8", { "byte_offset", "value" });
	bind_functionnc<_VariantCall::func_PackedByteArray_encode_s8>("encode_s8", { "byte_offset", "value" });
	bind_functionnc<_VariantCall::func_PackedByteArray_encode_u16>("encode_u16", { "byte_offset", "value" });
	bind_functionnc<_VariantCall::func_PackedByteArray_encode_s16>("encode_s16", { "byte_offset", "value" });
	bind_functionnc<_VariantCall::func_PackedByteArray_encode_u32>("encode_u32", { "byte_offset", "value" });
	bind_functionnc<_VariantCall::func_PackedByteArray_encode_s32>("encode_s32", { "byte_offset", "value" });
	bind_functionnc<_VariantCall::func_PackedByteArray_encode_u64>("encode_u64", { "byte_offset", "value" });
	bind_functionnc<_VariantCall::func_PackedByteArray_encode_s64>("encode_s64", { "byte_offset", "value" });
	bind_functionnc<_VariantCall::func_PackedByteArray_encode_half>("encode_half", { "byte_offset", "value" });
	bind_functionnc<_VariantCall::func_PackedByteArray_encode_float>("encode_float", { "byte_offset", "value" });
	bind_functionnc<_VariantCall::func_PackedByteArray_encode_double>("encode_double", { "byte_offset", "value" });
	bind_functionnc<_VariantCall::func_PackedByteArray_encode_var>("encode_var", { "byte_offset", "value", "allow_objects" }, { false });

	/* Int32 Array */

	bind_method<&PackedInt32Array::size>("size");
	bind_method<&PackedInt32Array::is_empty>("is_empty");
	bind_method<&PackedInt32Array::push_back>("push_back", { "value" });
	bind_method<&PackedInt32Array::append>("append", { "value" });
	bind_method<vector_append_array<int32_t>>("append_array", { "array" });
	bind_method<&PackedInt32Array::remove_at>("remove_at", { "index" });
	bind_method<&PackedInt32Array::insert>("insert", { "at_index", "value" });
	bind_method<&PackedInt32Array::fill>("fill", { "value" });
	bind_method<&PackedInt32Array::resize_initialized>("resize", { "new_size" });
	bind_method<&PackedInt32Array::clear>("clear");
	bind_method<&PackedInt32Array::has>("has", { "value" });
	bind_method<&PackedInt32Array::reverse>("reverse");
	bind_method<&PackedInt32Array::slice>("slice", { "begin", "end" }, { INT_MAX });
	bind_method<&PackedInt32Array::to_byte_array>("to_byte_array");
	bind_method<&PackedInt32Array::sort>("sort");
	bind_method<&PackedInt32Array::bsearch>("bsearch", { "value", "before" }, { true });
	bind_method<&PackedInt32Array::duplicate>("duplicate");
#ifndef DISABLE_DEPRECATED
	bind_compat_functionnc<_VariantCall::_duplicate_bind_compat_112290<int32_t>>("duplicate");
	bind_compat_functionnc<_VariantCall::_bsearch_bind_compat_112539<int32_t>>("bsearch", { "value", "before" }, { true });
#endif
	bind_method<&PackedInt32Array::find>("find", { "value", "from" }, { 0 });
	bind_method<&PackedInt32Array::rfind>("rfind", { "value", "from" }, { -1 });
	bind_method<&PackedInt32Array::count>("count", { "value" });
	bind_method<&PackedInt32Array::erase>("erase", { "value" });

	/* Int64 Array */

	bind_method<&PackedInt64Array::size>("size");
	bind_method<&PackedInt64Array::is_empty>("is_empty");
	bind_method<&PackedInt64Array::push_back>("push_back", { "value" });
	bind_method<&PackedInt64Array::append>("append", { "value" });
	bind_method<vector_append_array<int64_t>>("append_array", { "array" });
	bind_method<&PackedInt64Array::remove_at>("remove_at", { "index" });
	bind_method<&PackedInt64Array::insert>("insert", { "at_index", "value" });
	bind_method<&PackedInt64Array::fill>("fill", { "value" });
	bind_method<&PackedInt64Array::resize_initialized>("resize", { "new_size" });
	bind_method<&PackedInt64Array::clear>("clear");
	bind_method<&PackedInt64Array::has>("has", { "value" });
	bind_method<&PackedInt64Array::reverse>("reverse");
	bind_method<&PackedInt64Array::slice>("slice", { "begin", "end" }, { INT_MAX });
	bind_method<&PackedInt64Array::to_byte_array>("to_byte_array");
	bind_method<&PackedInt64Array::sort>("sort");
	bind_method<&PackedInt64Array::bsearch>("bsearch", { "value", "before" }, { true });
	bind_method<&PackedInt64Array::duplicate>("duplicate");
#ifndef DISABLE_DEPRECATED
	bind_compat_functionnc<_VariantCall::_duplicate_bind_compat_112290<int64_t>>("duplicate");
	bind_compat_functionnc<_VariantCall::_bsearch_bind_compat_112539<int64_t>>("bsearch", { "value", "before" }, { true });
#endif
	bind_method<&PackedInt64Array::find>("find", { "value", "from" }, { 0 });
	bind_method<&PackedInt64Array::rfind>("rfind", { "value", "from" }, { -1 });
	bind_method<&PackedInt64Array::count>("count", { "value" });
	bind_method<&PackedInt64Array::erase>("erase", { "value" });

	/* Float32 Array */

	bind_method<&PackedFloat32Array::size>("size");
	bind_method<&PackedFloat32Array::is_empty>("is_empty");
	bind_method<&PackedFloat32Array::push_back>("push_back", { "value" });
	bind_method<&PackedFloat32Array::append>("append", { "value" });
	bind_method<vector_append_array<float>>("append_array", { "array" });
	bind_method<&PackedFloat32Array::remove_at>("remove_at", { "index" });
	bind_method<&PackedFloat32Array::insert>("insert", { "at_index", "value" });
	bind_method<&PackedFloat32Array::fill>("fill", { "value" });
	bind_method<&PackedFloat32Array::resize_initialized>("resize", { "new_size" });
	bind_method<&PackedFloat32Array::clear>("clear");
	bind_method<&PackedFloat32Array::has>("has", { "value" });
	bind_method<&PackedFloat32Array::reverse>("reverse");
	bind_method<&PackedFloat32Array::slice>("slice", { "begin", "end" }, { INT_MAX });
	bind_method<&PackedFloat32Array::to_byte_array>("to_byte_array");
	bind_method<&PackedFloat32Array::sort>("sort");
	bind_method<&PackedFloat32Array::bsearch>("bsearch", { "value", "before" }, { true });
	bind_method<&PackedFloat32Array::duplicate>("duplicate");
#ifndef DISABLE_DEPRECATED
	bind_compat_functionnc<_VariantCall::_duplicate_bind_compat_112290<float>>("duplicate");
	bind_compat_functionnc<_VariantCall::_bsearch_bind_compat_112539<float>>("bsearch", { "value", "before" }, { true });
#endif
	bind_method<&PackedFloat32Array::find>("find", { "value", "from" }, { 0 });
	bind_method<&PackedFloat32Array::rfind>("rfind", { "value", "from" }, { -1 });
	bind_method<&PackedFloat32Array::count>("count", { "value" });
	bind_method<&PackedFloat32Array::erase>("erase", { "value" });

	/* Float64 Array */

	bind_method<&PackedFloat64Array::size>("size");
	bind_method<&PackedFloat64Array::is_empty>("is_empty");
	bind_method<&PackedFloat64Array::push_back>("push_back", { "value" });
	bind_method<&PackedFloat64Array::append>("append", { "value" });
	bind_method<vector_append_array<double>>("append_array", { "array" });
	bind_method<&PackedFloat64Array::remove_at>("remove_at", { "index" });
	bind_method<&PackedFloat64Array::insert>("insert", { "at_index", "value" });
	bind_method<&PackedFloat64Array::fill>("fill", { "value" });
	bind_method<&PackedFloat64Array::resize_initialized>("resize", { "new_size" });
	bind_method<&PackedFloat64Array::clear>("clear");
	bind_method<&PackedFloat64Array::has>("has", { "value" });
	bind_method<&PackedFloat64Array::reverse>("reverse");
	bind_method<&PackedFloat64Array::slice>("slice", { "begin", "end" }, { INT_MAX });
	bind_method<&PackedFloat64Array::to_byte_array>("to_byte_array");
	bind_method<&PackedFloat64Array::sort>("sort");
	bind_method<&PackedFloat64Array::bsearch>("bsearch", { "value", "before" }, { true });
	bind_method<&PackedFloat64Array::duplicate>("duplicate");
#ifndef DISABLE_DEPRECATED
	bind_compat_functionnc<_VariantCall::_duplicate_bind_compat_112290<double>>("duplicate");
	bind_compat_functionnc<_VariantCall::_bsearch_bind_compat_112539<double>>("bsearch", { "value", "before" }, { true });
#endif
	bind_method<&PackedFloat64Array::find>("find", { "value", "from" }, { 0 });
	bind_method<&PackedFloat64Array::rfind>("rfind", { "value", "from" }, { -1 });
	bind_method<&PackedFloat64Array::count>("count", { "value" });
	bind_method<&PackedFloat64Array::erase>("erase", { "value" });

	/* String Array */

	bind_method<&PackedStringArray::size>("size");
	bind_method<&PackedStringArray::is_empty>("is_empty");
	bind_method<&PackedStringArray::push_back>("push_back", { "value" });
	bind_method<&PackedStringArray::append>("append", { "value" });
	bind_method<vector_append_array<String>>("append_array", { "array" });
	bind_method<&PackedStringArray::remove_at>("remove_at", { "index" });
	bind_method<&PackedStringArray::insert>("insert", { "at_index", "value" });
	bind_method<&PackedStringArray::fill>("fill", { "value" });
	bind_method<&PackedStringArray::resize_initialized>("resize", { "new_size" });
	bind_method<&PackedStringArray::clear>("clear");
	bind_method<&PackedStringArray::has>("has", { "value" });
	bind_method<&PackedStringArray::reverse>("reverse");
	bind_method<&PackedStringArray::slice>("slice", { "begin", "end" }, { INT_MAX });
	bind_function<_VariantCall::func_PackedStringArray_to_byte_array>("to_byte_array");
	bind_method<&PackedStringArray::sort>("sort");
	bind_method<&PackedStringArray::bsearch>("bsearch", { "value", "before" }, { true });
	bind_method<&PackedStringArray::duplicate>("duplicate");
#ifndef DISABLE_DEPRECATED
	bind_compat_functionnc<_VariantCall::_duplicate_bind_compat_112290<String>>("duplicate");
	bind_compat_functionnc<_VariantCall::_bsearch_bind_compat_112539<String>>("bsearch", { "value", "before" }, { true });
#endif
	bind_method<&PackedStringArray::find>("find", { "value", "from" }, { 0 });
	bind_method<&PackedStringArray::rfind>("rfind", { "value", "from" }, { -1 });
	bind_method<&PackedStringArray::count>("count", { "value" });
	bind_method<&PackedStringArray::erase>("erase", { "value" });

	/* Vector2 Array */

	bind_method<&PackedVector2Array::size>("size");
	bind_method<&PackedVector2Array::is_empty>("is_empty");
	bind_method<&PackedVector2Array::push_back>("push_back", { "value" });
	bind_method<&PackedVector2Array::append>("append", { "value" });
	bind_method<vector_append_array<Vector2>>("append_array", { "array" });
	bind_method<&PackedVector2Array::remove_at>("remove_at", { "index" });
	bind_method<&PackedVector2Array::insert>("insert", { "at_index", "value" });
	bind_method<&PackedVector2Array::fill>("fill", { "value" });
	bind_method<&PackedVector2Array::resize_initialized>("resize", { "new_size" });
	bind_method<&PackedVector2Array::clear>("clear");
	bind_method<&PackedVector2Array::has>("has", { "value" });
	bind_method<&PackedVector2Array::reverse>("reverse");
	bind_method<&PackedVector2Array::slice>("slice", { "begin", "end" }, { INT_MAX });
	bind_method<&PackedVector2Array::to_byte_array>("to_byte_array");
	bind_method<&PackedVector2Array::sort>("sort");
	bind_method<&PackedVector2Array::bsearch>("bsearch", { "value", "before" }, { true });
	bind_method<&PackedVector2Array::duplicate>("duplicate");
#ifndef DISABLE_DEPRECATED
	bind_compat_functionnc<_VariantCall::_duplicate_bind_compat_112290<Vector2>>("duplicate");
	bind_compat_functionnc<_VariantCall::_bsearch_bind_compat_112539<Vector2>>("bsearch", { "value", "before" }, { true });
#endif
	bind_method<&PackedVector2Array::find>("find", { "value", "from" }, { 0 });
	bind_method<&PackedVector2Array::rfind>("rfind", { "value", "from" }, { -1 });
	bind_method<&PackedVector2Array::count>("count", { "value" });
	bind_method<&PackedVector2Array::erase>("erase", { "value" });

	/* Vector3 Array */

	bind_method<&PackedVector3Array::size>("size");
	bind_method<&PackedVector3Array::is_empty>("is_empty");
	bind_method<&PackedVector3Array::push_back>("push_back", { "value" });
	bind_method<&PackedVector3Array::append>("append", { "value" });
	bind_method<vector_append_array<Vector3>>("append_array", { "array" });
	bind_method<&PackedVector3Array::remove_at>("remove_at", { "index" });
	bind_method<&PackedVector3Array::insert>("insert", { "at_index", "value" });
	bind_method<&PackedVector3Array::fill>("fill", { "value" });
	bind_method<&PackedVector3Array::resize_initialized>("resize", { "new_size" });
	bind_method<&PackedVector3Array::clear>("clear");
	bind_method<&PackedVector3Array::has>("has", { "value" });
	bind_method<&PackedVector3Array::reverse>("reverse");
	bind_method<&PackedVector3Array::slice>("slice", { "begin", "end" }, { INT_MAX });
	bind_method<&PackedVector3Array::to_byte_array>("to_byte_array");
	bind_method<&PackedVector3Array::sort>("sort");
	bind_method<&PackedVector3Array::bsearch>("bsearch", { "value", "before" }, { true });
	bind_method<&PackedVector3Array::duplicate>("duplicate");
#ifndef DISABLE_DEPRECATED
	bind_compat_functionnc<_VariantCall::_duplicate_bind_compat_112290<Vector3>>("duplicate");
	bind_compat_functionnc<_VariantCall::_bsearch_bind_compat_112539<Vector3>>("bsearch", { "value", "before" }, { true });
#endif
	bind_method<&PackedVector3Array::find>("find", { "value", "from" }, { 0 });
	bind_method<&PackedVector3Array::rfind>("rfind", { "value", "from" }, { -1 });
	bind_method<&PackedVector3Array::count>("count", { "value" });
	bind_method<&PackedVector3Array::erase>("erase", { "value" });

	/* Color Array */

	bind_method<&PackedColorArray::size>("size");
	bind_method<&PackedColorArray::is_empty>("is_empty");
	bind_method<&PackedColorArray::push_back>("push_back", { "value" });
	bind_method<&PackedColorArray::append>("append", { "value" });
	bind_method<vector_append_array<Color>>("append_array", { "array" });
	bind_method<&PackedColorArray::remove_at>("remove_at", { "index" });
	bind_method<&PackedColorArray::insert>("insert", { "at_index", "value" });
	bind_method<&PackedColorArray::fill>("fill", { "value" });
	bind_method<&PackedColorArray::resize_initialized>("resize", { "new_size" });
	bind_method<&PackedColorArray::clear>("clear");
	bind_method<&PackedColorArray::has>("has", { "value" });
	bind_method<&PackedColorArray::reverse>("reverse");
	bind_method<&PackedColorArray::slice>("slice", { "begin", "end" }, { INT_MAX });
	bind_method<&PackedColorArray::to_byte_array>("to_byte_array");
	bind_method<&PackedColorArray::sort>("sort");
	bind_method<&PackedColorArray::bsearch>("bsearch", { "value", "before" }, { true });
	bind_method<&PackedColorArray::duplicate>("duplicate");
#ifndef DISABLE_DEPRECATED
	bind_compat_functionnc<_VariantCall::_duplicate_bind_compat_112290<Color>>("duplicate");
	bind_compat_functionnc<_VariantCall::_bsearch_bind_compat_112539<Color>>("bsearch", { "value", "before" }, { true });
#endif
	bind_method<&PackedColorArray::find>("find", { "value", "from" }, { 0 });
	bind_method<&PackedColorArray::rfind>("rfind", { "value", "from" }, { -1 });
	bind_method<&PackedColorArray::count>("count", { "value" });
	bind_method<&PackedColorArray::erase>("erase", { "value" });

	/* Vector4 Array */

	bind_method<&PackedVector4Array::size>("size");
	bind_method<&PackedVector4Array::is_empty>("is_empty");
	bind_method<&PackedVector4Array::push_back>("push_back", { "value" });
	bind_method<&PackedVector4Array::append>("append", { "value" });
	bind_method<vector_append_array<Vector4>>("append_array", { "array" });
	bind_method<&PackedVector4Array::remove_at>("remove_at", { "index" });
	bind_method<&PackedVector4Array::insert>("insert", { "at_index", "value" });
	bind_method<&PackedVector4Array::fill>("fill", { "value" });
	bind_method<&PackedVector4Array::resize_initialized>("resize", { "new_size" });
	bind_method<&PackedVector4Array::clear>("clear");
	bind_method<&PackedVector4Array::has>("has", { "value" });
	bind_method<&PackedVector4Array::reverse>("reverse");
	bind_method<&PackedVector4Array::slice>("slice", { "begin", "end" }, { INT_MAX });
	bind_method<&PackedVector4Array::to_byte_array>("to_byte_array");
	bind_method<&PackedVector4Array::sort>("sort");
	bind_method<&PackedVector4Array::bsearch>("bsearch", { "value", "before" }, { true });
	bind_method<&PackedVector4Array::duplicate>("duplicate");
#ifndef DISABLE_DEPRECATED
	bind_compat_functionnc<_VariantCall::_duplicate_bind_compat_112290<Vector4>>("duplicate");
	bind_compat_functionnc<_VariantCall::_bsearch_bind_compat_112539<Vector4>>("bsearch", { "value", "before" }, { true });
#endif
	bind_method<&PackedVector4Array::find>("find", { "value", "from" }, { 0 });
	bind_method<&PackedVector4Array::rfind>("rfind", { "value", "from" }, { -1 });
	bind_method<&PackedVector4Array::count>("count", { "value" });
	bind_method<&PackedVector4Array::erase>("erase", { "value" });
}

static void _register_variant_builtin_constants() {
	/* Register constants */

	int ncc = Color::get_named_color_count();
	for (int i = 0; i < ncc; i++) {
		_VariantCall::add_variant_constant(Variant::COLOR, Color::get_named_color_name(i), Color::get_named_color(i));
	}

	_VariantCall::add_enum_constant(Variant::VECTOR3, "Axis", "AXIS_X", Vector3::AXIS_X);
	_VariantCall::add_enum_constant(Variant::VECTOR3, "Axis", "AXIS_Y", Vector3::AXIS_Y);
	_VariantCall::add_enum_constant(Variant::VECTOR3, "Axis", "AXIS_Z", Vector3::AXIS_Z);

	_VariantCall::add_variant_constant(Variant::VECTOR3, "ZERO", Vector3(0, 0, 0));
	_VariantCall::add_variant_constant(Variant::VECTOR3, "ONE", Vector3(1, 1, 1));
	_VariantCall::add_variant_constant(Variant::VECTOR3, "INF", Vector3(Math::INF, Math::INF, Math::INF));
	_VariantCall::add_variant_constant(Variant::VECTOR3, "LEFT", Vector3::LEFT);
	_VariantCall::add_variant_constant(Variant::VECTOR3, "RIGHT", Vector3::RIGHT);
	_VariantCall::add_variant_constant(Variant::VECTOR3, "UP", Vector3::UP);
	_VariantCall::add_variant_constant(Variant::VECTOR3, "DOWN", Vector3::DOWN);
	_VariantCall::add_variant_constant(Variant::VECTOR3, "FORWARD", Vector3::FORWARD);
	_VariantCall::add_variant_constant(Variant::VECTOR3, "BACK", Vector3::BACK);

	_VariantCall::add_variant_constant(Variant::VECTOR3, "MODEL_LEFT", Vector3::MODEL_LEFT);
	_VariantCall::add_variant_constant(Variant::VECTOR3, "MODEL_RIGHT", Vector3::MODEL_RIGHT);
	_VariantCall::add_variant_constant(Variant::VECTOR3, "MODEL_TOP", Vector3::MODEL_TOP);
	_VariantCall::add_variant_constant(Variant::VECTOR3, "MODEL_BOTTOM", Vector3::MODEL_BOTTOM);
	_VariantCall::add_variant_constant(Variant::VECTOR3, "MODEL_FRONT", Vector3::MODEL_FRONT);
	_VariantCall::add_variant_constant(Variant::VECTOR3, "MODEL_REAR", Vector3::MODEL_REAR);

	_VariantCall::add_enum_constant(Variant::VECTOR4, "Axis", "AXIS_X", Vector4::AXIS_X);
	_VariantCall::add_enum_constant(Variant::VECTOR4, "Axis", "AXIS_Y", Vector4::AXIS_Y);
	_VariantCall::add_enum_constant(Variant::VECTOR4, "Axis", "AXIS_Z", Vector4::AXIS_Z);
	_VariantCall::add_enum_constant(Variant::VECTOR4, "Axis", "AXIS_W", Vector4::AXIS_W);

	_VariantCall::add_variant_constant(Variant::VECTOR4, "ZERO", Vector4(0, 0, 0, 0));
	_VariantCall::add_variant_constant(Variant::VECTOR4, "ONE", Vector4(1, 1, 1, 1));
	_VariantCall::add_variant_constant(Variant::VECTOR4, "INF", Vector4(Math::INF, Math::INF, Math::INF, Math::INF));

	_VariantCall::add_enum_constant(Variant::VECTOR3I, "Axis", "AXIS_X", Vector3i::AXIS_X);
	_VariantCall::add_enum_constant(Variant::VECTOR3I, "Axis", "AXIS_Y", Vector3i::AXIS_Y);
	_VariantCall::add_enum_constant(Variant::VECTOR3I, "Axis", "AXIS_Z", Vector3i::AXIS_Z);

	_VariantCall::add_enum_constant(Variant::VECTOR4I, "Axis", "AXIS_X", Vector4i::AXIS_X);
	_VariantCall::add_enum_constant(Variant::VECTOR4I, "Axis", "AXIS_Y", Vector4i::AXIS_Y);
	_VariantCall::add_enum_constant(Variant::VECTOR4I, "Axis", "AXIS_Z", Vector4i::AXIS_Z);
	_VariantCall::add_enum_constant(Variant::VECTOR4I, "Axis", "AXIS_W", Vector4i::AXIS_W);

	_VariantCall::add_variant_constant(Variant::VECTOR4I, "ZERO", Vector4i(0, 0, 0, 0));
	_VariantCall::add_variant_constant(Variant::VECTOR4I, "ONE", Vector4i(1, 1, 1, 1));
	_VariantCall::add_variant_constant(Variant::VECTOR4I, "MIN", Vector4i(INT32_MIN, INT32_MIN, INT32_MIN, INT32_MIN));
	_VariantCall::add_variant_constant(Variant::VECTOR4I, "MAX", Vector4i(INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX));

	_VariantCall::add_variant_constant(Variant::VECTOR3I, "ZERO", Vector3i(0, 0, 0));
	_VariantCall::add_variant_constant(Variant::VECTOR3I, "ONE", Vector3i(1, 1, 1));
	_VariantCall::add_variant_constant(Variant::VECTOR3I, "MIN", Vector3i(INT32_MIN, INT32_MIN, INT32_MIN));
	_VariantCall::add_variant_constant(Variant::VECTOR3I, "MAX", Vector3i(INT32_MAX, INT32_MAX, INT32_MAX));
	_VariantCall::add_variant_constant(Variant::VECTOR3I, "LEFT", Vector3i::LEFT);
	_VariantCall::add_variant_constant(Variant::VECTOR3I, "RIGHT", Vector3i::RIGHT);
	_VariantCall::add_variant_constant(Variant::VECTOR3I, "UP", Vector3i::UP);
	_VariantCall::add_variant_constant(Variant::VECTOR3I, "DOWN", Vector3i::DOWN);
	_VariantCall::add_variant_constant(Variant::VECTOR3I, "FORWARD", Vector3i::FORWARD);
	_VariantCall::add_variant_constant(Variant::VECTOR3I, "BACK", Vector3i::BACK);

	_VariantCall::add_enum_constant(Variant::VECTOR2, "Axis", "AXIS_X", Vector2::AXIS_X);
	_VariantCall::add_enum_constant(Variant::VECTOR2, "Axis", "AXIS_Y", Vector2::AXIS_Y);

	_VariantCall::add_enum_constant(Variant::VECTOR2I, "Axis", "AXIS_X", Vector2i::AXIS_X);
	_VariantCall::add_enum_constant(Variant::VECTOR2I, "Axis", "AXIS_Y", Vector2i::AXIS_Y);

	_VariantCall::add_variant_constant(Variant::VECTOR2, "ZERO", Vector2(0, 0));
	_VariantCall::add_variant_constant(Variant::VECTOR2, "ONE", Vector2(1, 1));
	_VariantCall::add_variant_constant(Variant::VECTOR2, "INF", Vector2(Math::INF, Math::INF));
	_VariantCall::add_variant_constant(Variant::VECTOR2, "LEFT", Vector2::LEFT);
	_VariantCall::add_variant_constant(Variant::VECTOR2, "RIGHT", Vector2::RIGHT);
	_VariantCall::add_variant_constant(Variant::VECTOR2, "UP", Vector2::UP);
	_VariantCall::add_variant_constant(Variant::VECTOR2, "DOWN", Vector2::DOWN);

	_VariantCall::add_variant_constant(Variant::VECTOR2I, "ZERO", Vector2i(0, 0));
	_VariantCall::add_variant_constant(Variant::VECTOR2I, "ONE", Vector2i(1, 1));
	_VariantCall::add_variant_constant(Variant::VECTOR2I, "MIN", Vector2i(INT32_MIN, INT32_MIN));
	_VariantCall::add_variant_constant(Variant::VECTOR2I, "MAX", Vector2i(INT32_MAX, INT32_MAX));
	_VariantCall::add_variant_constant(Variant::VECTOR2I, "LEFT", Vector2i::LEFT);
	_VariantCall::add_variant_constant(Variant::VECTOR2I, "RIGHT", Vector2i::RIGHT);
	_VariantCall::add_variant_constant(Variant::VECTOR2I, "UP", Vector2i::UP);
	_VariantCall::add_variant_constant(Variant::VECTOR2I, "DOWN", Vector2i::DOWN);

	_VariantCall::add_variant_constant(Variant::TRANSFORM2D, "IDENTITY", Transform2D());
	_VariantCall::add_variant_constant(Variant::TRANSFORM2D, "FLIP_X", Transform2D::FLIP_X);
	_VariantCall::add_variant_constant(Variant::TRANSFORM2D, "FLIP_Y", Transform2D::FLIP_Y);

	_VariantCall::add_variant_constant(Variant::TRANSFORM3D, "IDENTITY", Transform3D());
	_VariantCall::add_variant_constant(Variant::TRANSFORM3D, "FLIP_X", Transform3D::FLIP_X);
	_VariantCall::add_variant_constant(Variant::TRANSFORM3D, "FLIP_Y", Transform3D::FLIP_Y);
	_VariantCall::add_variant_constant(Variant::TRANSFORM3D, "FLIP_Z", Transform3D::FLIP_Z);

	_VariantCall::add_variant_constant(Variant::BASIS, "IDENTITY", Basis());
	_VariantCall::add_variant_constant(Variant::BASIS, "FLIP_X", Basis::FLIP_X);
	_VariantCall::add_variant_constant(Variant::BASIS, "FLIP_Y", Basis::FLIP_Y);
	_VariantCall::add_variant_constant(Variant::BASIS, "FLIP_Z", Basis::FLIP_Z);

	_VariantCall::add_variant_constant(Variant::PLANE, "PLANE_YZ", Plane::PLANE_YZ);
	_VariantCall::add_variant_constant(Variant::PLANE, "PLANE_XZ", Plane::PLANE_XZ);
	_VariantCall::add_variant_constant(Variant::PLANE, "PLANE_XY", Plane::PLANE_XY);

	_VariantCall::add_variant_constant(Variant::QUATERNION, "IDENTITY", Quaternion());

	_VariantCall::add_enum_constant(Variant::PROJECTION, "Planes", "PLANE_NEAR", Projection::PLANE_NEAR);
	_VariantCall::add_enum_constant(Variant::PROJECTION, "Planes", "PLANE_FAR", Projection::PLANE_FAR);
	_VariantCall::add_enum_constant(Variant::PROJECTION, "Planes", "PLANE_LEFT", Projection::PLANE_LEFT);
	_VariantCall::add_enum_constant(Variant::PROJECTION, "Planes", "PLANE_TOP", Projection::PLANE_TOP);
	_VariantCall::add_enum_constant(Variant::PROJECTION, "Planes", "PLANE_RIGHT", Projection::PLANE_RIGHT);
	_VariantCall::add_enum_constant(Variant::PROJECTION, "Planes", "PLANE_BOTTOM", Projection::PLANE_BOTTOM);

	Projection p;
	_VariantCall::add_variant_constant(Variant::PROJECTION, "IDENTITY", p);
	p.set_zero();
	_VariantCall::add_variant_constant(Variant::PROJECTION, "ZERO", p);
}

void Variant::_register_variant_methods() {
	_VariantCall::variant_constants = memnew_arr_template<HashMap<StringName, Variant>>(Variant::VARIANT_MAX);
	builtin_method_info = memnew_arr(BuiltinMethodMap, Variant::VARIANT_MAX);
#ifndef DISABLE_DEPRECATED
	builtin_compat_method_info = memnew_arr(BuiltinCompatMethodMap, Variant::VARIANT_MAX);
#endif
	_register_variant_builtin_methods_string();
	_register_variant_builtin_methods_math();
	_register_variant_builtin_methods_misc();
	_register_variant_builtin_methods_array();
	_register_variant_builtin_constants();
}

void Variant::_unregister_variant_methods() {
	// Clear methods.
	for (int i = 0; i < Variant::VARIANT_MAX; i++) {
		for (const KeyValue<StringName, VariantMethodBind> &E : builtin_method_info[i]) {
			memdelete(E.value.bind);
		}
#ifndef DISABLE_DEPRECATED
		for (const KeyValue<StringName, LocalVector<VariantMethodBind>> &E : builtin_compat_method_info[i]) {
			for (const VariantMethodBind &compat_method : E.value) {
				memdelete(compat_method.bind);
			}
		}
#endif
	}
	memdelete_arr(builtin_method_info);
#ifndef DISABLE_DEPRECATED
	memdelete_arr(builtin_compat_method_info);
#endif
	memdelete_arr(_VariantCall::variant_constants);
}
