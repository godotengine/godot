var untyped_array: Array = [1, 2, 3, 4]
var var_typed_array: Array[Variant] = [1, 2, 3, 4]
var untyped_dictionary: Dictionary = {1: 2, 3: 4}
var var_typed_dictionary: Dictionary[Variant, Variant] = {1: 2, 3: 4}
var value_typed_dictionary: Dictionary[Variant, int] = {1: 2, 3: 4}
var key_typed_dictionary: Dictionary[int, Variant] = {1: 2, 3: 4}

func make_var(v) -> Variant:
	return v

func make_untyped_arr(v: Array) -> Array:
	return v

func make_untyped_dict(v: Dictionary) -> Dictionary:
	return v

class A:
	pass

class B extends A:
	pass

var a := A.new()
var ref_counted := RefCounted.new()

func test():
	print("=== Invalid Array return ===")
	(func t() -> Array[int]: return untyped_array).call()
	(func t() -> Array[int]: return var_typed_array).call()
	(func t() -> Array[int]: return make_untyped_arr(untyped_array)).call()
	(func t() -> Array[int]: return make_untyped_arr(var_typed_array)).call()
	(func t() -> Array[int]: return make_var(untyped_array)).call()
	(func t() -> Array[int]: return make_var(var_typed_array)).call()
	print("=== Invalid Dictionary return ===")
	(func t() -> Dictionary[int, int]: return untyped_dictionary).call()
	(func t() -> Dictionary[int, int]: return var_typed_dictionary).call()
	(func t() -> Dictionary[int, int]: return make_untyped_dict(untyped_dictionary)).call()
	(func t() -> Dictionary[int, int]: return make_untyped_dict(var_typed_dictionary)).call()
	(func t() -> Dictionary[int, int]: return make_untyped_dict(value_typed_dictionary)).call()
	(func t() -> Dictionary[int, int]: return make_untyped_dict(key_typed_dictionary)).call()
	(func t() -> Dictionary[int, int]: return make_var(untyped_dictionary)).call()
	(func t() -> Dictionary[int, int]: return make_var(var_typed_dictionary)).call()
	(func t() -> Dictionary[int, int]: return make_var(value_typed_dictionary)).call()
	(func t() -> Dictionary[int, int]: return make_var(key_typed_dictionary)).call()
	print("=== Invalid polymorphic return ===")
	(func t() -> B: return a).call()
	(func t() -> B: return ref_counted).call()
	(func t() -> Resource: return ref_counted).call()
	print("=== Invalid script return ===")
	(func t() -> B: return make_var("I'm not even an object ._.")).call()
	(func t() -> B: return make_var(ref_counted)).call()
	(func t() -> B: return make_var(a)).call()
	print("=== Invalid native return ===")
	(func t() -> Resource: return make_var("Still not an object.")).call()
	(func t() -> Resource: return make_var(ref_counted)).call()
	(func t() -> Resource: return make_var(a)).call()
