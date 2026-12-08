func test():
	var false_value := false
	@warning_ignore("narrowing_conversion")
	var color = Color.from_rgba8(255, 0.0, false_value)
	print(var_to_str(color))

	var string := "A"
	var string_name := &"A"
	print(ord(string))
	print(ord(string_name))

	const PATH_STRING = "../../utils.notest.gd"
	const PATH_STRING_NAME = &"../../utils.notest.gd"
	print((preload(PATH_STRING) as GDScript).get_class())
	print((preload(PATH_STRING_NAME) as GDScript).get_class())
