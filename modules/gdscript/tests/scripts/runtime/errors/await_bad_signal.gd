@warning_ignore_start("MISSING_AWAIT")

var sig := Signal(null, "sig")

func subtest_untyped(v: Variant):
	print("=== Start untyped ===")
	await v
	print("End")

func subtest_typed(v: Signal):
	print("=== Start typed ===")
	await v
	print("End")

func test():
	subtest_untyped(sig)
	subtest_typed(sig)
