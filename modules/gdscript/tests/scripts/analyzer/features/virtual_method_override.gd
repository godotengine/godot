class Base extends Node:
	func process() -> void:
		_ready();
		_process(0);
		print(_to_string());

class Derived extends Base:
	func _ready() ->void:
		print("ready");
	func _process(_delta: float)-> void:
		print(_delta);


func test() -> void:
	var btn = Derived.new();
	btn.process();
	btn.free();
