@warning_ignore_start("UNSAFE_METHOD_ACCESS")
@warning_ignore_start("UNUSED_PARAMETER")

static func s_0(): pass
func m_0(): pass
var l_0 := func l_0(): pass

static func s_1(a): pass
func m_1(a): pass
var l_1 := func l_1(a): pass

static func s_2d1(a, b = 1): pass
func m_2d1(a, b = 1): pass
var l_2d1 := func l2d1(a, b = 1): pass

static func s_1v(a, ...args): pass
func m_1v(a, ...args): pass
var l_1v := func l_1v(a, ...args): pass

static func s_3d1v(a, b, c = 1, ...args): pass
func m_3d1v(a, b, c = 1, ...args): pass
var l_3d1v := func l_3d1v(a, b, c = 1, ...args): pass


var self_untyped: Variant = self

# This test focuses on how callee GDScript functions validate their arg counts.
# So native methods or other special functions are not covered. There also is no intention to cover all call site opcodes.
# TODO: Remove `print(:/)` after verifying that other tests sufficiently cover the call site.
func test():
	print("=== Too many arguments ===")
	(func f(): self_untyped.s_0([]); print(":/")).call()
	(func f(): self_untyped.m_0([]); print(":/")).call()
	(func f(): self_untyped.l_0.call([]); print(":/")).call()

	(func f(): self_untyped.s_1(1, 2); print(":/")).call()
	(func f(): self_untyped.m_1(1, 2); print(":/")).call()
	(func f(): self_untyped.l_1.call(1, 2); print(":/")).call()

	(func f(): self_untyped.s_2d1(1, 2, 3); print(":/")).call()
	(func f(): self_untyped.m_2d1(1, 2, 3); print(":/")).call()
	(func f(): self_untyped.l_2d1.call(1, 2, 3); print(":/")).call()
	print("Ok")

	print("=== Too few arguments ===")
	(func f(): self_untyped.s_1(); print(":/")).call()
	(func f(): self_untyped.m_1(); print(":/")).call()
	(func f(): self_untyped.l_1.call(); print(":/")).call()

	(func f(): self_untyped.s_2d1(); print(":/")).call()
	(func f(): self_untyped.m_2d1(); print(":/")).call()
	(func f(): self_untyped.l_2d1.call(); print(":/")).call()

	(func f(): self_untyped.s_1v(); print(":/")).call()
	(func f(): self_untyped.m_1v(); print(":/")).call()
	(func f(): self_untyped.l_1v.call(); print(":/")).call()

	(func f(): self_untyped.s_3d1v(1); print(":/")).call()
	(func f(): self_untyped.m_3d1v(1); print(":/")).call()
	(func f(): self_untyped.l_3d1v.call(1); print(":/")).call()
	print("Ok")
