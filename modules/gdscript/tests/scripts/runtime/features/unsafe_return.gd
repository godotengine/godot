func make_mixin(obj: Object, scr: Script) -> Variant:
	obj.set_script(scr)
	return obj

func check_return(fn: Callable, val: Variant, strict: bool = true) -> void:
	var res = fn.call(val)
	if strict:
		Utils.check(is_same(res, val))
	else:
		Utils.check(res == val)


class A extends RefCounted:
	pass

class B extends A:
	pass

class C extends B:
	pass

class ObjScr extends Object:
	pass

class ExtObjScr extends ObjScr:
	pass


func ret_ref(val: Variant) -> RefCounted:
	return val

func ret_a(val: Variant) -> A:
	return val

func test():
	print("=== Valid Array return ===")
	check_return((func arr(val: Variant) -> Array[int]: return val), [1, 2, 3, 4] as Array[int])
	check_return((func arr(val: Array) -> Array[int]: return val), [1, 2, 3, 4] as Array[int])
	check_return((func arr(val: Array[Variant]) -> Array[int]: return val), [1, 2, 3, 4] as Array[int])

	check_return((func arr(val: Variant) -> Array[Variant]: return val), [1, "2", true])
	check_return((func arr(val: Array) -> Array[Variant]: return val), [1, "2", true])

	check_return((func arr(val: Variant) -> Array: return val), [1, "2", true])
	check_return((func arr(val: Array[Variant]) -> Array: return val), [1, "2", true])
	print("ok")

	print("=== Valid Dictionary return ===")
	check_return((func dict(val: Variant) -> Dictionary[int, int]: return val), {1: 2, 3: 4} as Dictionary[int, int])
	check_return((func dict(val: Dictionary) -> Dictionary[int, int]: return val), {1: 2, 3: 4} as Dictionary[int, int])
	check_return((func dict(val: Dictionary[Variant, Variant]) -> Dictionary[int, int]: return val), {1: 2, 3: 4} as Dictionary[int, int])

	check_return((func dict(val: Variant) -> Dictionary[Variant, Variant]: return val), {1: 2, 3: 4})
	check_return((func dict(val: Dictionary) -> Dictionary[Variant, Variant]: return val), {1: 2, 3: 4})

	check_return((func dict(val: Variant) -> Dictionary: return val), {1: 2, 3: 4})
	check_return((func dict(val: Dictionary[Variant, Variant]) -> Dictionary: return val), {1: 2, 3: 4})

	check_return((func dict(val: Variant) -> Dictionary[int, Variant]: return val), {1: 2, 3: 4} as Dictionary[int, Variant])
	check_return((func dict(val: Dictionary) -> Dictionary[int, Variant]: return val), {1: 2, 3: 4} as Dictionary[int, Variant])
	check_return((func dict(val: Dictionary[Variant, Variant]) -> Dictionary[int, Variant]: return val), {1: 2, 3: 4} as Dictionary[int, Variant])

	check_return((func dict(val: Variant) -> Dictionary[Variant, int]: return val), {1: 2, 3: 4} as Dictionary[Variant, int])
	check_return((func dict(val: Dictionary) -> Dictionary[Variant, int]: return val), {1: 2, 3: 4} as Dictionary[Variant, int])
	check_return((func dict(val: Dictionary[Variant, Variant]) -> Dictionary[Variant, int]: return val), {1: 2, 3: 4} as Dictionary[Variant, int])
	print("ok")

	print("=== Valid polymorphic return ===")
	check_return((func obj(val: Object) -> B: return val), null)
	check_return((func obj(val: Object) -> B: return val), B.new())
	check_return((func obj(val: Object) -> B: return val), C.new())

	check_return((func obj(val: Object) -> RefCounted: return val), null)
	check_return((func obj(val: Object) -> RefCounted: return val), RefCounted.new())
	check_return((func obj(val: Object) -> RefCounted: return val), A.new())
	check_return((func obj(val: Object) -> RefCounted: return val), B.new())

	check_return((func obj(val: Object) -> ObjScr: return val), make_mixin(RefCounted.new(), ExtObjScr))
	check_return((func obj(val: Object) -> ObjScr: return val), make_mixin(RefCounted.new(), ObjScr))
	check_return((func obj(val: Object) -> ExtObjScr: return val), make_mixin(RefCounted.new(), ExtObjScr))

	check_return((func obj(val: Object) -> RefCounted: return val), make_mixin(RefCounted.new(), ExtObjScr))
	check_return((func obj(val: Object) -> RefCounted: return val), make_mixin(RefCounted.new(), ObjScr))
	check_return((func obj(val: Object) -> Resource: return val), make_mixin(Resource.new(), ObjScr))
	check_return((func obj(val: Object) -> Resource: return val), make_mixin(Resource.new(), ExtObjScr))
	print("ok")

	print("=== Valid script return ===")
	check_return(ret_a, null)

	check_return(ret_a, A.new())
	check_return(ret_a, B.new())
	check_return(ret_a, C.new())

	check_return(ret_a, make_mixin(Resource.new(), A))
	check_return(ret_a, make_mixin(Resource.new(), B))
	print("ok")

	print("=== Valid native return ===")
	check_return(ret_ref, null)

	check_return(ret_ref, RefCounted.new())
	check_return(ret_ref, Resource.new())
	check_return(ret_ref, Curve3D.new())

	check_return(ret_ref, A.new())
	check_return(ret_ref, B.new())
	check_return(ret_ref, C.new())

	check_return(ret_ref, make_mixin(RefCounted.new(), ObjScr))
	check_return(ret_ref, make_mixin(RefCounted.new(), ExtObjScr))
	check_return(ret_ref, make_mixin(Resource.new(), ObjScr))
	check_return(ret_ref, make_mixin(Resource.new(), ExtObjScr))
	print("ok")
