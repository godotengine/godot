class A extends RefCounted:
	pass

class B extends A:
	pass

class C extends Node:
	pass

func test():
	# Ensures correct evaluation.
	test_untyped_vars()
	# Ensures that the analyzer does allow unsatisfiable `is`.
	test_typed_vars()
	print("ok")

func test_untyped_vars():
	var builtin: Variant = 3
	Utils.check((builtin is Variant) == true)
	Utils.check((builtin is int) == true)
	Utils.check(is_instance_of(builtin, TYPE_INT) == true)
	Utils.check((builtin is float) == false)
	Utils.check(is_instance_of(builtin, TYPE_FLOAT) == false)

	const const_builtin: Variant = 3
	Utils.check((const_builtin is Variant) == true)
	Utils.check((const_builtin is int) == true)
	Utils.check(is_instance_of(const_builtin, TYPE_INT) == true)
	Utils.check((const_builtin is float) == false)
	Utils.check(is_instance_of(const_builtin, TYPE_FLOAT) == false)

	var untyped_array: Variant = []
	Utils.check((untyped_array is Variant) == true)
	Utils.check((untyped_array is Array) == true)
	Utils.check(is_instance_of(untyped_array, TYPE_ARRAY) == true)
	Utils.check((untyped_array is Array[int]) == false)
	Utils.check((untyped_array is Array[float]) == false)
	Utils.check((untyped_array is int) == false)
	Utils.check(is_instance_of(untyped_array, TYPE_INT) == false)

	const const_untyped_array: Variant = []
	Utils.check((const_untyped_array is Variant) == true)
	Utils.check((const_untyped_array is Array) == true)
	Utils.check(is_instance_of(const_untyped_array, TYPE_ARRAY) == true)
	Utils.check((const_untyped_array is Array[int]) == false)
	Utils.check((const_untyped_array is Array[float]) == false)
	Utils.check((const_untyped_array is int) == false)
	Utils.check(is_instance_of(const_untyped_array, TYPE_INT) == false)

	var int_array: Variant = [] as Array[int]
	Utils.check((int_array is Variant) == true)
	Utils.check((int_array is Array) == true)
	Utils.check(is_instance_of(int_array, TYPE_ARRAY) == true)
	Utils.check((int_array is Array[int]) == true)
	Utils.check((int_array is Array[float]) == false)
	Utils.check((int_array is int) == false)
	Utils.check(is_instance_of(int_array, TYPE_INT) == false)

	const const_int_array: Variant = [] as Array[int]
	Utils.check((const_int_array is Variant) == true)
	Utils.check((const_int_array is Array) == true)
	Utils.check(is_instance_of(const_int_array, TYPE_ARRAY) == true)
	Utils.check((const_int_array is Array[int]) == true)
	Utils.check((const_int_array is Array[float]) == false)
	Utils.check((const_int_array is int) == false)
	Utils.check(is_instance_of(const_int_array, TYPE_INT) == false)

	var b_array: Variant = [] as Array[B]
	Utils.check((b_array is Variant) == true)
	Utils.check((b_array is Array) == true)
	Utils.check(is_instance_of(b_array, TYPE_ARRAY) == true)
	Utils.check((b_array is Array[B]) == true)
	Utils.check((b_array is Array[A]) == false)
	Utils.check((b_array is Array[int]) == false)
	Utils.check((b_array is int) == false)
	Utils.check(is_instance_of(b_array, TYPE_INT) == false)

	const const_b_array: Variant = [] as Array[B]
	Utils.check((const_b_array is Variant) == true)
	Utils.check((const_b_array is Array) == true)
	Utils.check(is_instance_of(const_b_array, TYPE_ARRAY) == true)
	Utils.check((const_b_array is Array[B]) == true)
	Utils.check((const_b_array is Array[A]) == false)
	Utils.check((const_b_array is Array[int]) == false)
	Utils.check((const_b_array is int) == false)
	Utils.check(is_instance_of(const_b_array, TYPE_INT) == false)

	var untyped_dict: Variant = {}
	Utils.check((untyped_dict is Variant) == true)
	Utils.check((untyped_dict is Dictionary) == true)
	Utils.check(is_instance_of(untyped_dict, TYPE_DICTIONARY) == true)
	Utils.check((untyped_dict is Dictionary[int, int]) == false)
	Utils.check((untyped_dict is Dictionary[float, String]) == false)
	Utils.check((untyped_dict is int) == false)
	Utils.check(is_instance_of(untyped_dict, TYPE_INT) == false)

	const const_untyped_dict: Variant = {}
	Utils.check((const_untyped_dict is Variant) == true)
	Utils.check((const_untyped_dict is Dictionary) == true)
	Utils.check(is_instance_of(const_untyped_dict, TYPE_DICTIONARY) == true)
	Utils.check((const_untyped_dict is Dictionary[int, int]) == false)
	Utils.check((const_untyped_dict is Dictionary[float, String]) == false)
	Utils.check((const_untyped_dict is int) == false)
	Utils.check(is_instance_of(const_untyped_dict, TYPE_INT) == false)

	var int_dict: Variant = {} as Dictionary[int, int]
	Utils.check((int_dict is Variant) == true)
	Utils.check((int_dict is Dictionary) == true)
	Utils.check(is_instance_of(int_dict, TYPE_DICTIONARY) == true)
	Utils.check((int_dict is Dictionary[int, int]) == true)
	Utils.check((int_dict is Dictionary[float, String]) == false)
	Utils.check((int_dict is int) == false)
	Utils.check(is_instance_of(int_dict, TYPE_INT) == false)

	const const_int_dict: Variant = {} as Dictionary[int, int]
	Utils.check((const_int_dict is Variant) == true)
	Utils.check((const_int_dict is Dictionary) == true)
	Utils.check(is_instance_of(const_int_dict, TYPE_DICTIONARY) == true)
	Utils.check((const_int_dict is Dictionary[int, int]) == true)
	Utils.check((const_int_dict is Dictionary[float, String]) == false)
	Utils.check((const_int_dict is int) == false)
	Utils.check(is_instance_of(const_int_dict, TYPE_INT) == false)

	var b_dict: Variant = {} as Dictionary[String, B]
	Utils.check((b_dict is Variant) == true)
	Utils.check((b_dict is Dictionary) == true)
	Utils.check(is_instance_of(b_dict, TYPE_DICTIONARY) == true)
	Utils.check((b_dict is Dictionary[String, B]) == true)
	Utils.check((b_dict is Dictionary[String, A]) == false)
	Utils.check((b_dict is Dictionary[String, int]) == false)
	Utils.check((b_dict is int) == false)
	Utils.check(is_instance_of(b_dict, TYPE_INT) == false)

	const const_b_dict: Variant = {} as Dictionary[String, B]
	Utils.check((const_b_dict is Variant) == true)
	Utils.check((const_b_dict is Dictionary) == true)
	Utils.check(is_instance_of(const_b_dict, TYPE_DICTIONARY) == true)
	Utils.check((const_b_dict is Dictionary[String, B]) == true)
	Utils.check((const_b_dict is Dictionary[String, A]) == false)
	Utils.check((const_b_dict is Dictionary[String, int]) == false)
	Utils.check((const_b_dict is int) == false)
	Utils.check(is_instance_of(const_b_dict, TYPE_INT) == false)

	var native: Variant = RefCounted.new()
	Utils.check((native is Variant) == true)
	Utils.check((native is Object) == true)
	Utils.check(is_instance_of(native, TYPE_OBJECT) == true)
	Utils.check(is_instance_of(native, Object) == true)
	Utils.check((native is RefCounted) == true)
	Utils.check(is_instance_of(native, RefCounted) == true)
	Utils.check((native is Node) == false)
	Utils.check(is_instance_of(native, Node) == false)
	Utils.check((native is int) == false)
	Utils.check(is_instance_of(native, TYPE_INT) == false)

	var a_script: Variant = A.new()
	Utils.check((a_script is Variant) == true)
	Utils.check((a_script is Object) == true)
	Utils.check(is_instance_of(a_script, TYPE_OBJECT) == true)
	Utils.check(is_instance_of(a_script, Object) == true)
	Utils.check((a_script is RefCounted) == true)
	Utils.check(is_instance_of(a_script, RefCounted) == true)
	Utils.check((a_script is A) == true)
	Utils.check(is_instance_of(a_script, A) == true)
	Utils.check((a_script is B) == false)
	Utils.check(is_instance_of(a_script, B) == false)
	Utils.check((a_script is Node) == false)
	Utils.check(is_instance_of(a_script, Node) == false)
	Utils.check((a_script is int) == false)
	Utils.check(is_instance_of(a_script, TYPE_INT) == false)

	var b_script: Variant = B.new()
	Utils.check((b_script is Variant) == true)
	Utils.check((b_script is Object) == true)
	Utils.check(is_instance_of(b_script, TYPE_OBJECT) == true)
	Utils.check(is_instance_of(b_script, Object) == true)
	Utils.check((b_script is RefCounted) == true)
	Utils.check(is_instance_of(b_script, RefCounted) == true)
	Utils.check((b_script is A) == true)
	Utils.check(is_instance_of(b_script, A) == true)
	Utils.check((b_script is B) == true)
	Utils.check(is_instance_of(b_script, B) == true)
	Utils.check((b_script is Node) == false)
	Utils.check(is_instance_of(b_script, Node) == false)
	Utils.check((b_script is int) == false)
	Utils.check(is_instance_of(b_script, TYPE_INT) == false)

	var c_mixin := Node2D.new()
	c_mixin.set_script(C)
	Utils.check((c_mixin is Variant) == true)
	Utils.check((c_mixin is Object) == true)
	Utils.check(is_instance_of(c_mixin, TYPE_OBJECT) == true)
	Utils.check(is_instance_of(c_mixin, Object) == true)
	Utils.check((c_mixin is RefCounted) == false)
	Utils.check(is_instance_of(c_mixin, RefCounted) == false)
	Utils.check((c_mixin is B) == false)
	Utils.check(is_instance_of(c_mixin, B) == false)
	Utils.check((c_mixin is Node) == true)
	Utils.check(is_instance_of(c_mixin, Node) == true)
	Utils.check((c_mixin is Node2D) == true)
	Utils.check(is_instance_of(c_mixin, Node2D) == true)
	Utils.check((c_mixin is C) == true)
	Utils.check(is_instance_of(c_mixin, C) == true)
	Utils.check((c_mixin is int) == false)
	Utils.check(is_instance_of(c_mixin, TYPE_INT) == false)
	c_mixin.free()

	var var_null: Variant = null
	Utils.check((var_null is Variant) == true)
	Utils.check((var_null is int) == false)
	Utils.check(is_instance_of(var_null, TYPE_INT) == false)
	Utils.check((var_null is Object) == false)
	Utils.check(is_instance_of(var_null, TYPE_OBJECT) == false)
	Utils.check((var_null is RefCounted) == false)
	Utils.check(is_instance_of(var_null, RefCounted) == false)
	Utils.check((var_null is A) == false)
	Utils.check(is_instance_of(var_null, A) == false)

	const const_null: Variant = null
	Utils.check((const_null is Variant) == true)
	Utils.check((const_null is int) == false)
	Utils.check(is_instance_of(const_null, TYPE_INT) == false)
	Utils.check((const_null is Object) == false)
	Utils.check(is_instance_of(const_null, TYPE_OBJECT) == false)
	Utils.check((const_null is RefCounted) == false)
	Utils.check(is_instance_of(const_null, RefCounted) == false)
	Utils.check((const_null is A) == false)
	Utils.check(is_instance_of(const_null, A) == false)

func test_typed_vars():
	var builtin := 3
	Utils.check((builtin is Variant) == true)
	Utils.check((builtin is int) == true)
	Utils.check((builtin is float) == false)

	const const_builtin = 3
	Utils.check((const_builtin is Variant) == true)
	Utils.check((const_builtin is int) == true)
	Utils.check((const_builtin is float) == false)

	var untyped_array := []
	Utils.check((untyped_array is Variant) == true)
	Utils.check((untyped_array is Array) == true)
	Utils.check((untyped_array is Array[int]) == false)
	Utils.check((untyped_array is Array[float]) == false)
	Utils.check((untyped_array is int) == false)

	const const_untyped_array = []
	Utils.check((const_untyped_array is Variant) == true)
	Utils.check((const_untyped_array is Array) == true)
	Utils.check((const_untyped_array is Array[int]) == false)
	Utils.check((const_untyped_array is Array[float]) == false)
	Utils.check((const_untyped_array is int) == false)

	var int_array := [] as Array[int]
	Utils.check((int_array is Variant) == true)
	Utils.check((int_array is Array) == true)
	Utils.check((int_array is Array[int]) == true)
	Utils.check((int_array is Array[float]) == false)
	Utils.check((int_array is int) == false)

	const const_int_array := [] as Array[int]
	Utils.check((const_int_array is Variant) == true)
	Utils.check((const_int_array is Array) == true)
	Utils.check((const_int_array is Array[int]) == true)
	Utils.check((const_int_array is Array[float]) == false)
	Utils.check((const_int_array is int) == false)

	var b_array := [] as Array[B]
	Utils.check((b_array is Variant) == true)
	Utils.check((b_array is Array) == true)
	Utils.check((b_array is Array[B]) == true)
	Utils.check((b_array is Array[A]) == false)
	Utils.check((b_array is Array[int]) == false)
	Utils.check((b_array is int) == false)

	const const_b_array := [] as Array[B]
	Utils.check((const_b_array is Variant) == true)
	Utils.check((const_b_array is Array) == true)
	Utils.check((const_b_array is Array[B]) == true)
	Utils.check((const_b_array is Array[A]) == false)
	Utils.check((const_b_array is Array[int]) == false)
	Utils.check((const_b_array is int) == false)

	var untyped_dict := {}
	Utils.check((untyped_dict is Variant) == true)
	Utils.check((untyped_dict is Dictionary) == true)
	Utils.check((untyped_dict is Dictionary[int, int]) == false)
	Utils.check((untyped_dict is Dictionary[float, String]) == false)
	Utils.check((untyped_dict is int) == false)

	const const_untyped_dict = {}
	Utils.check((const_untyped_dict is Variant) == true)
	Utils.check((const_untyped_dict is Dictionary) == true)
	Utils.check((const_untyped_dict is Dictionary[int, int]) == false)
	Utils.check((const_untyped_dict is Dictionary[float, String]) == false)
	Utils.check((const_untyped_dict is int) == false)

	var int_dict := {} as Dictionary[int, int]
	Utils.check((int_dict is Variant) == true)
	Utils.check((int_dict is Dictionary) == true)
	Utils.check((int_dict is Dictionary[int, int]) == true)
	Utils.check((int_dict is Dictionary[float, String]) == false)
	Utils.check((int_dict is int) == false)

	const const_int_dict := {} as Dictionary[int, int]
	Utils.check((const_int_dict is Variant) == true)
	Utils.check((const_int_dict is Dictionary) == true)
	Utils.check((const_int_dict is Dictionary[int, int]) == true)
	Utils.check((const_int_dict is Dictionary[float, String]) == false)
	Utils.check((const_int_dict is int) == false)

	var b_dict := {} as Dictionary[String, B]
	Utils.check((b_dict is Variant) == true)
	Utils.check((b_dict is Dictionary) == true)
	Utils.check((b_dict is Dictionary[String, B]) == true)
	Utils.check((b_dict is Dictionary[String, A]) == false)
	Utils.check((b_dict is Dictionary[String, int]) == false)
	Utils.check((b_dict is int) == false)

	const const_b_dict := {} as Dictionary[String, B]
	Utils.check((const_b_dict is Variant) == true)
	Utils.check((const_b_dict is Dictionary) == true)
	Utils.check((const_b_dict is Dictionary[String, B]) == true)
	Utils.check((const_b_dict is Dictionary[String, A]) == false)
	Utils.check((const_b_dict is Dictionary[String, int]) == false)
	Utils.check((const_b_dict is int) == false)

	var native := RefCounted.new()
	Utils.check((native is Variant) == true)
	Utils.check((native is Object) == true)
	Utils.check((native is RefCounted) == true)
	Utils.check((native is Node) == false)
	Utils.check((native is int) == false)

	var a_script := A.new()
	Utils.check((a_script is Variant) == true)
	Utils.check((a_script is Object) == true)
	Utils.check((a_script is RefCounted) == true)
	Utils.check((a_script is A) == true)
	Utils.check((a_script is B) == false)
	Utils.check((a_script is Node) == false)
	Utils.check((a_script is int) == false)

	var b_script := B.new()
	Utils.check((b_script is Variant) == true)
	Utils.check((b_script is Object) == true)
	Utils.check((b_script is RefCounted) == true)
	Utils.check((b_script is A) == true)
	Utils.check((b_script is B) == true)
	Utils.check((b_script is Node) == false)
	Utils.check((b_script is int) == false)

	var c_mixin := Node2D.new()
	c_mixin.set_script(C)
	Utils.check((c_mixin is Variant) == true)
	Utils.check((c_mixin is Object) == true)
	Utils.check((c_mixin is RefCounted) == false)
	Utils.check((c_mixin is B) == false)
	Utils.check((c_mixin is Node) == true)
	Utils.check((c_mixin is Node2D) == true)
	Utils.check((c_mixin is C) == true)
	Utils.check((c_mixin is int) == false)
	c_mixin.free()
