class Iterator:
	func _iter_init(_count):
		return true
	func _iter_next(_count):
		return false
	func _iter_get(_count) -> StringName:
		return &"custom"

enum { ENUM_VALUE = 1 }

func test():
	# Literals.

	for x in true:
		pass

	for x in 1:
		var a = x as StringName

	# Constants.

	const CONSTANT_INT = 1
	for x in CONSTANT_INT:
		var a = x as StringName

	const CONSTANT_FLOAT = 1.0
	for x in CONSTANT_FLOAT:
		var a = x as StringName

	# Hard types.

	var hard_int := 1
	for x in hard_int:
		var a = x as StringName

	var hard_float := 1.0
	for x in hard_float:
		var a = x as StringName

	var hard_string := "a"
	for x in hard_string:
		var a = x as Vector2

	# Other.

	for x in ENUM_VALUE:
		var a = x as StringName

	var hard_iterator := Iterator.new()
	for x in hard_iterator:
		var a = x as int
