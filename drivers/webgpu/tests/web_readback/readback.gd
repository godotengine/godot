# Async readback on the web, where RD delivers downloads only after a map completes (async_texture_readback).
extends Node

var rd: RenderingDevice
var order: Array[String] = []
var failed := false


func _ready() -> void:
	rd = RenderingServer.get_rendering_device()
	_run.call_deferred()


func _check(condition: bool, message: String) -> void:
	if not condition:
		failed = true
		printerr("READBACK_FAIL: ", message)


func _frames(count: int) -> void:
	for i in count:
		await RenderingServer.frame_post_draw


func _bytes(start: int, count: int) -> PackedByteArray:
	var data := PackedByteArray()
	for i in count:
		data.append((start + i) % 256)
	return data


func _texture(color: Color) -> RID:
	var format := RDTextureFormat.new()
	format.width = 4
	format.height = 4
	format.format = RenderingDevice.DATA_FORMAT_R8G8B8A8_UNORM
	format.usage_bits = RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_CAN_UPDATE_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT
	var image := Image.create_empty(4, 4, false, Image.FORMAT_RGBA8)
	image.fill(color)
	return rd.texture_create(format, RDTextureView.new(), [image.get_data()])


func _run() -> void:
	# Native Dawn reads back synchronously, so the lag checks below hold only on the web.
	if rd == null or RenderingServer.get_current_rendering_driver_name() != "webgpu" or not OS.has_feature("web"):
		print("READBACK_TEST_SKIPPED: needs WebGPU in a web build")
		return
	await _frames(2)

	# The synchronous getter lags one request behind: empty first, then the data of the last completed readback.
	var buffer := rd.storage_buffer_create(64, _bytes(1, 64))
	_check(rd.buffer_get_data(buffer).is_empty(), "first buffer_get_data was not empty")
	var data := PackedByteArray()
	for attempt in 10:
		await _frames(1)
		data = rd.buffer_get_data(buffer)
		if not data.is_empty():
			break
	_check(data == _bytes(1, 64), "buffer_get_data never returned the uploaded bytes: %s" % [data.slice(0, 8)])
	rd.buffer_update(buffer, 0, 64, _bytes(100, 64))
	_check(rd.buffer_get_data(buffer) == _bytes(1, 64), "the call after an update did not return the previous readback")
	for attempt in 10:
		await _frames(1)
		data = rd.buffer_get_data(buffer)
		if data == _bytes(100, 64):
			break
	_check(data == _bytes(100, 64), "buffer_get_data never caught up with the update")

	# Callbacks arrive in request order, each with its own data.
	var first := rd.storage_buffer_create(1 << 20, _bytes(7, 1 << 20))
	var middle := _texture(Color(0, 1, 0, 1))
	var last := rd.storage_buffer_create(16, _bytes(200, 16))
	rd.buffer_get_data_async(first, func(bytes: PackedByteArray) -> void:
		order.append("first")
		_check(bytes.size() == 1 << 20 and bytes[0] == 7 and bytes[(1 << 20) - 1] == (7 + (1 << 20) - 1) % 256, "first download has wrong bytes"))
	rd.texture_get_data_async(middle, 0, func(bytes: PackedByteArray) -> void:
		order.append("middle")
		_check(bytes.size() == 64 and bytes[0] == 0 and bytes[1] == 255 and bytes[3] == 255, "texture download has wrong bytes: %s" % [bytes.slice(0, 4)]))
	rd.buffer_get_data_async(last, func(bytes: PackedByteArray) -> void:
		order.append("last")
		_check(bytes == _bytes(200, 16), "last download has wrong bytes"))

	# A texture freed while its download is pending still delivers its data.
	var freed := _texture(Color(1, 0, 0, 1))
	rd.texture_get_data_async(freed, 0, func(bytes: PackedByteArray) -> void:
		order.append("freed")
		_check(bytes.size() == 64 and bytes[0] == 255 and bytes[1] == 0, "freed texture delivered wrong bytes: %s" % [bytes.slice(0, 4)]))
	rd.free_rid(freed)
	for attempt in 20:
		await _frames(1)
		if order.size() == 4:
			break
	_check(order == ["first", "middle", "last", "freed"], "callbacks arrived as %s" % [order])

	# The viewport image is empty until its first readback lands, then holds the rendered color.
	RenderingServer.set_default_clear_color(Color(0, 0, 1, 1))
	var image: Image = null
	for attempt in 20:
		await _frames(1)
		image = get_viewport().get_texture().get_image()
		if image != null and not image.is_empty():
			break
	_check(image != null and not image.is_empty(), "viewport image never arrived")
	if image != null and not image.is_empty():
		var pixel := image.get_pixel(32, 32)
		_check(pixel.b > 0.9 and pixel.r < 0.1, "viewport image has the wrong color: %s" % [pixel])

	for rid in [buffer, first, middle, last]:
		rd.free_rid(rid)
	await _frames(2)
	print("READBACK_TEST_" + ("FAILED" if failed else "PASSED"))
