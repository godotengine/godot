func test():
	const CHAR = char(67.0)
	@warning_ignore("narrowing_conversion")
	var fchar = char(67.0)
	print(var_to_str(CHAR))
	print(var_to_str(fchar))

	var string := "A"
	var string_name := &"A"
	print(ord(string))
	print(ord(string_name))

	const PATH_STRING = "../../utils.notest.gd"
	const PATH_STRING_NAME = &"../../utils.notest.gd"
	print((preload(PATH_STRING) as GDScript).get_class())
	print((preload(PATH_STRING_NAME) as GDScript).get_class())
