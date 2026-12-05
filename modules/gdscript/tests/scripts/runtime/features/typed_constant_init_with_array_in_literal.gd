const ARRAY: Array[PackedStringArray] = [["a", "b"]]
const DICTIONARY: Dictionary[int, PackedStringArray] = { 0: ["a", "b"] }

func test():
	Utils.check(typeof(ARRAY[0]) == TYPE_PACKED_STRING_ARRAY)
	Utils.check(typeof(DICTIONARY[0]) == TYPE_PACKED_STRING_ARRAY)
	print('ok')
