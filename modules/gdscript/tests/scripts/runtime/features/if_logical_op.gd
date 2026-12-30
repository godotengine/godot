func test():
	print("=== One binary operator two var ===")
	bin_two()
	print("=== Three binary operator four var ===")
	bin_four()
	print("=== One var with not ===")
	not_one()
	print("=== One binary operator two var with not ===")
	not_two()
	print("=== Two binary operator three var with not ===")
	not_three()


# Generates source code with a number of boolean variables named a, b, c...
# Iterates through each combination of values and checks that an if statement with
# the provided expression jumps correctly.
func if_statement_code(variables: int, expr: String) -> String:
	var var_decls: String = ""

	for i in range(variables):
		var_decls += "		var {0} : bool = (i & {1}) > 0\n".format([String.chr(97+i), 2**(i)])

	return '''
extends Resource

func test() -> void:
	var fail = false

	for i in 2**{0}:
{1}

		var if_branch = false
		var else_branch = false
		if {2}:
			if_branch = true
		else:
			else_branch = true

		fail = fail or if_branch == else_branch or if_branch != ({2})

	prints("{2}:", "FAIL" if fail else "SUCCESS")
'''.format([variables, var_decls, expr])


func bin_two():
	var cases: Array[String] = ["a and b", "a or b"]
	for expr in cases:
		Utils.run_src(if_statement_code(2, expr))


func bin_four():
	var cases: Array[String] = [
		"(a and b) and (c and d)",
		"(a and b) and (c or d)",
		"(a and b) or (c and d)",
		"(a and b) or (c or d)",
		"(a or b) and (c and d)",
		"(a or b) and (c or d)",
		"(a or b) or (c and d)",
		"(a or b) or (c or d)"
	]
	for expr in cases:
		Utils.run_src(if_statement_code(4, expr))


func not_one():
	Utils.run_src(if_statement_code(1, "not a"))


func not_two():
	var cases: Array[String] = [
		"a and not b",
		"not a and b",
		"not a and not b",
		"not (a and b)",
		"not (a and not b)",
		"not (not a and b)",
		"not (not a and not b)",
	]
	for expr in cases:
		Utils.run_src(if_statement_code(2, expr))


# Recursively constructs and runs an expression
func not_three_construct(expr: String, i):
	match i:
		0:
			not_three_construct("a ", 1)
			not_three_construct("not a ", 1)
		1:
			not_three_construct(expr + "and ", 2)
			not_three_construct(expr + "or ", 2)
		2:
			not_three_construct(expr + "not (", 3)
			not_three_construct(expr + "(", 3)
		3:
			not_three_construct(expr + "b ", 4)
			not_three_construct(expr + "not b ", 4)
		4:
			not_three_construct(expr + "and ", 5)
			not_three_construct(expr + "or ", 5)
		5:
			Utils.run_src(if_statement_code(3, expr + "c)"))
			Utils.run_src(if_statement_code(3, expr + "not c)"))

func not_three():
	not_three_construct("", 0)
