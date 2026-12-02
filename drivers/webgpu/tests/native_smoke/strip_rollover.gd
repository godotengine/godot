extends SceneTree


func _initialize() -> void:
	_run.call_deferred()


func _run() -> void:
	if RenderingServer.get_current_rendering_driver_name() != "webgpu":
		push_error("Strip rollover requires the WebGPU rendering driver")
		quit(1)
		return
	for indirect in [false, true]:
		if not _draw_strip(indirect):
			quit(1)
			return
	print("WEBGPU_STRIP_ROLLOVER_PASSED")
	quit()


func _draw_strip(indirect: bool) -> bool:
	var rd := RenderingServer.create_local_rendering_device()
	if rd == null:
		push_error("Could not create a local WebGPU device for strip rollover")
		return false
	var source := RDShaderSource.new()
	source.source_vertex = """#version 450
void main() {
	vec2 vertices[3] = vec2[](vec2(-1, -1), vec2(3, -1), vec2(-1, 3));
	gl_Position = vec4(vertices[gl_VertexIndex], 0, 1);
}"""
	source.source_fragment = """#version 450
layout(push_constant, std430) uniform Push { vec4 color; } pc;
layout(location = 0) out vec4 color;
void main() { color = pc.color; }"""
	var shader := rd.shader_create_from_spirv(rd.shader_compile_spirv_from_source(source))
	var format := RDTextureFormat.new()
	format.width = 1
	format.height = 1
	format.format = RenderingDevice.DATA_FORMAT_R8G8B8A8_UNORM
	format.usage_bits = RenderingDevice.TEXTURE_USAGE_COLOR_ATTACHMENT_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT
	var target := rd.texture_create(format, RDTextureView.new())
	var framebuffer := rd.framebuffer_create([target])
	var blend := RDPipelineColorBlendState.new()
	blend.attachments = [RDPipelineColorBlendStateAttachment.new()]
	var pipeline := rd.render_pipeline_create(shader, rd.framebuffer_get_format(framebuffer), -1,
		RenderingDevice.RENDER_PRIMITIVE_TRIANGLE_STRIPS, RDPipelineRasterizationState.new(),
		RDPipelineMultisampleState.new(), RDPipelineDepthStencilState.new(), blend)
	var indices := rd.index_buffer_create(3, RenderingDevice.INDEX_BUFFER_FORMAT_UINT16, PackedByteArray([0, 0, 1, 0, 2, 0]))
	var index_array := rd.index_array_create(indices, 0, 3)
	var command := rd.storage_buffer_create(20, PackedInt32Array([3, 1, 0, 0, 0]).to_byte_array(),
		RenderingDevice.STORAGE_BUFFER_USAGE_DISPATCH_INDIRECT)
	var list := rd.draw_list_begin(framebuffer, RenderingDevice.DRAW_CLEAR_COLOR_0, PackedColorArray([Color.BLACK]))
	rd.draw_list_bind_render_pipeline(list, pipeline)
	rd.draw_list_bind_index_array(list, index_array)
	var red := PackedFloat32Array([1, 0, 0, 1]).to_byte_array()
	var blue := PackedFloat32Array([0, 0, 1, 1]).to_byte_array()
	# The 2 MiB page holds 8192 aligned slots. Only the indexed draw on the new page writes green.
	for i in 8192:
		rd.draw_list_set_push_constant(list, red if i % 2 == 0 else blue, 16)
		rd.draw_list_draw(list, true, 1)
	rd.draw_list_set_push_constant(list, PackedFloat32Array([0, 1, 0, 1]).to_byte_array(), 16)
	if indirect:
		rd.draw_list_draw_indirect(list, true, command)
	else:
		rd.draw_list_draw(list, true, 1)
	rd.draw_list_end()
	rd.submit()
	rd.sync()
	var result := rd.texture_get_data(target, 0)
	for rid in [command, index_array, indices, pipeline, framebuffer, target, shader]:
		rd.free_rid(rid)
	rd.free()
	if result != PackedByteArray([0, 255, 0, 255]):
		push_error("Expected a green pixel after strip rollover (indirect=%s), received %s" % [indirect, result])
		return false
	return true
