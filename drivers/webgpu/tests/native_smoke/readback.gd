class_name WebGPUReadbackProbe
extends SceneTree

var buffer: RID
var buffer_complete := false
var failed := false
var next_callback := 0
var remaining_frames := 300

func _initialize() -> void:
	RenderingServer.call_on_render_thread(_queue_downloads)

func _queue_downloads() -> void:
	var rd := RenderingServer.get_rendering_device()
	if rd == null or RenderingServer.get_current_rendering_driver_name() != "webgpu":
		_fail.call_deferred("WebGPU RenderingDevice required")
		return
	if OS.has_feature("web"):
		var bytes := PackedByteArray([1, 2, 3, 4])
		buffer = rd.storage_buffer_create(bytes.size(), bytes)
		if not buffer.is_valid() or not rd.buffer_get_data(buffer).is_empty():
			_fail.call_deferred("First buffer request must queue the read and return no bytes")
			return
	var format := RDTextureFormat.new()
	format.format = RenderingDevice.DATA_FORMAT_R8G8B8A8_UNORM
	format.width = 3
	format.height = 2
	format.usage_bits = RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT | RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT
	var depth_format := RDTextureFormat.new()
	depth_format.format = RenderingDevice.DATA_FORMAT_D32_SFLOAT_S8_UINT
	depth_format.usage_bits = RenderingDevice.TEXTURE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT
	depth_format.width = 4
	depth_format.height = 4
	if rd.texture_is_format_supported_for_usage(depth_format.format, depth_format.usage_bits):
		var depth := rd.texture_create(depth_format, RDTextureView.new())
		if not depth.is_valid():
			_fail.call_deferred("Could not create depth/stencil texture")
			return
		var bytes := rd.texture_get_data(depth, 0)
		var err := rd.texture_get_data_async(depth, 0, _unexpected_download)
		rd.free_rid(depth)
		if not bytes.is_empty() or err != ERR_UNAVAILABLE:
			_fail.call_deferred("Incomplete depth/stencil readback was accepted")
			return
	for i in 2:
		var bytes := PackedByteArray()
		bytes.resize(24)
		for j in bytes.size():
			bytes[j] = i * 32 + j
		var texture := rd.texture_create(format, RDTextureView.new(), [bytes])
		if not texture.is_valid():
			_fail.call_deferred("Could not create texture")
			return
		var err := rd.texture_get_data_async(texture, 0, _delivered.bind(i, bytes))
		rd.free_rid(texture)
		if err != OK:
			_fail.call_deferred("Download failed: %s" % error_string(err))
			return

func _unexpected_download(_data: PackedByteArray) -> void:
	_fail.call_deferred("Rejected readback invoked its callback")

func _delivered(data: PackedByteArray, index: int, expected: PackedByteArray) -> void:
	_check.call_deferred(data, index, expected)

func _check(data: PackedByteArray, index: int, expected: PackedByteArray) -> void:
	if index != next_callback or data != expected:
		_fail("Wrong download order or bytes for request %d" % index)
		return
	next_callback += 1
	_finish_if_ready()

func _poll_buffer() -> void:
	if not buffer.is_valid():
		return
	var rd := RenderingServer.get_rendering_device()
	var bytes := rd.buffer_get_data(buffer)
	if bytes.is_empty():
		return
	rd.free_rid(buffer)
	buffer = RID()
	if bytes != PackedByteArray([1, 2, 3, 4]):
		_fail.call_deferred("Wrong bytes on the completed buffer request")
		return
	_buffer_delivered.call_deferred()

func _buffer_delivered() -> void:
	buffer_complete = true
	_finish_if_ready()

func _finish_if_ready() -> void:
	if failed:
		return
	if next_callback == 2 and (buffer_complete or not OS.has_feature("web")):
		print("WEBGPU_READBACK_PASSED")
		quit()

func _process(_delta: float) -> bool:
	if OS.has_feature("web") and not buffer_complete:
		RenderingServer.call_on_render_thread(_poll_buffer)
	remaining_frames -= 1
	if remaining_frames == 0:
		_fail("Timed out waiting for WebGPU downloads")
	return false

func _fail(message: String) -> void:
	failed = true
	push_error(message)
	quit(1)
