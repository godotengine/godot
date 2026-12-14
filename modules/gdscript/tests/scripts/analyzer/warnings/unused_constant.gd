func test():
	const UNUSED = "not used"

	const _UNUSED = "not used, but no warning since the constant name starts with an underscore"

class TestClass:
	pass

func constant_as_type():
	const A = TestClass
	var _a: A
