# Run with --rendering-driver webgpu --rendering-method mobile --path drivers/webgpu/tests/native_smoke --script res://scaled_aa.gd
# Screen-space AA with 3D scaling renders through intermediates in the base color format (RGB10A2 on Mobile).
extends SceneTree


func _initialize() -> void:
	_run.call_deferred()


func _run() -> void:
	if RenderingServer.get_current_rendering_driver_name() != "webgpu":
		push_error("Native WebGPU fell back to another renderer")
		quit(1)
		return
	for aa in [Viewport.SCREEN_SPACE_AA_FXAA, Viewport.SCREEN_SPACE_AA_SMAA]:
		var viewport := SubViewport.new()
		viewport.size = Vector2i(64, 64)
		viewport.own_world_3d = true
		viewport.render_target_update_mode = SubViewport.UPDATE_ALWAYS
		viewport.scaling_3d_scale = 0.75
		viewport.screen_space_aa = aa
		root.add_child(viewport)
		var box := MeshInstance3D.new()
		box.mesh = BoxMesh.new()
		var material := StandardMaterial3D.new()
		material.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		material.albedo_color = Color.BLUE
		box.material_override = material
		viewport.add_child(box)
		var camera := Camera3D.new()
		camera.position = Vector3(0, 0, 3)
		viewport.add_child(camera)
		for frame in 6:
			await process_frame
			await RenderingServer.frame_post_draw
		var pixel := viewport.get_texture().get_image().get_pixel(32, 32)
		viewport.free()
		if pixel.b < 0.8:
			push_error("Scaled 3D with screen-space AA %d lost the blue target: %s" % [aa, pixel])
			quit(1)
			return
	print("WEBGPU_SCALED_AA_PASSED")
	quit()
