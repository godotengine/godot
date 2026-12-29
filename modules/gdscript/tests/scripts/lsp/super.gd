extends Node

class Inner1:
#     ^^^^^^ class1 -> class1
	func _init():
	#    ^^^^^ class1:init
		pass

	func test():
	#    ^^^^ class1:test
		pass

class Inner2 extends Inner1:
#     |    |         ^^^^^^ -> class1
#     ^^^^^^ class2 -> class2
	func _init():
	#    ^^^^^ class2:init
		super ()
		#<^^^ -> class1:init
		pass

	func test():
	#    ^^^^ class2:test
		super()
		#<^^^ -> class1:test
		var test = true
		#   ^^^^ class2:test:test
		super.test()
		#     ^^^^ -> class1:test
