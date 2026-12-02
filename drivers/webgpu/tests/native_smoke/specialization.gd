extends SceneTree


func _initialize() -> void:
	_run.call_deferred()


func _run() -> void:
	var rd := RenderingServer.create_local_rendering_device()
	if rd == null or RenderingServer.get_current_rendering_driver_name() != "webgpu":
		push_error("Mixed specialization requires a local WebGPU device")
		quit(1)
		return

	var source := RDShaderSource.new()
	source.source_vertex = """#version 450
layout(constant_id = 0) const uint FLAGS = 0u;
layout(location = 0) out float red;
void main() {
	vec2 vertices[3] = vec2[](vec2(-1, -1), vec2(3, -1), vec2(-1, 3));
	gl_Position = vec4(vertices[gl_VertexIndex], 0, 1);
	red = ((FLAGS & 1u) != 0u) ? 1.0 : 0.0;
}"""
	source.source_fragment = """#version 450
layout(constant_id = 1) const float GREEN = 0.0;
layout(location = 0) in float red;
layout(location = 0) out vec4 color;
void main() { color = vec4(red, GREEN, 0, 1); }"""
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
	var vertex_flags := RDPipelineSpecializationConstant.new()
	vertex_flags.constant_id = 0
	vertex_flags.value = 1
	var green := RDPipelineSpecializationConstant.new()
	green.constant_id = 1
	green.value = 1.0
	var pipeline := rd.render_pipeline_create(shader, rd.framebuffer_get_format(framebuffer), -1,
		RenderingDevice.RENDER_PRIMITIVE_TRIANGLES, RDPipelineRasterizationState.new(), RDPipelineMultisampleState.new(),
		RDPipelineDepthStencilState.new(), blend, 0, 0, [vertex_flags, green])
	var list := rd.draw_list_begin(framebuffer, RenderingDevice.DRAW_CLEAR_COLOR_0, PackedColorArray([Color.BLACK]))
	rd.draw_list_bind_render_pipeline(list, pipeline)
	rd.draw_list_draw(list, false, 1, 3)
	rd.draw_list_end()
	rd.submit()
	rd.sync()
	var pixel := rd.texture_get_data(target, 0)
	for rid in [pipeline, framebuffer, target, shader]:
		rd.free_rid(rid)
	rd.free()
	if pixel != PackedByteArray([255, 255, 0, 255]):
		push_error("Expected red from the specialized vertex and green from the fragment, received %s" % [pixel])
		quit(1)
		return
	print("WEBGPU_MIXED_SPECIALIZATION_PASSED")
	quit()
