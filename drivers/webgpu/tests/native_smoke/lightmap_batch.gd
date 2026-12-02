extends SceneTree

const PACKED_DIRECTIONAL := &"_uses_packed_directional"


func _initialize() -> void:
	_run.call_deferred()


func _lightmap(mesh: MeshInstance3D, atlas: Texture2DArray) -> LightmapGI:
	var data := LightmapGIData.new()
	data.set_uses_spherical_harmonics(true)
	data.set(PACKED_DIRECTIONAL, true)
	data.lightmap_textures = [atlas]
	RenderingServer.lightmap_set_probe_bounds(data.get_rid(), AABB(Vector3(-2, -2, -2), Vector3(4, 4, 4)))
	data.add_user(NodePath("../" + str(mesh.name)), Rect2(0, 0, 1, 1), 0, -1)
	var lightmap := LightmapGI.new()
	lightmap.specular_intensity = 0.0
	lightmap.light_data = data
	root.add_child(lightmap)
	return lightmap


func _pixel(point: Vector2i) -> float:
	for frame in 3:
		await RenderingServer.frame_post_draw
	var image := root.get_texture().get_image()
	return image.get_pixelv(point).r


func _run() -> void:
	if RenderingServer.get_current_rendering_driver_name() != "webgpu" or RenderingServer.get_current_rendering_method() != "mobile":
		push_error("The Mobile lightmap batching test requires the WebGPU Mobile renderer")
		quit(1)
		return
	if PACKED_DIRECTIONAL not in LightmapGIData.new():
		push_error("Missing LightmapGIData property: %s" % PACKED_DIRECTIONAL)
		quit(1)
		return
	var camera := Camera3D.new()
	camera.projection = Camera3D.PROJECTION_ORTHOGONAL
	camera.size = 2.0
	camera.position.z = 2.0
	root.add_child(camera)
	var material := StandardMaterial3D.new()
	material.metallic = 1.0
	material.roughness = 0.3
	var quad := QuadMesh.new()
	quad.size = Vector2(0.9, 0.9)
	quad.add_uv2 = true
	quad.material = material
	var left := MeshInstance3D.new()
	left.name = "Left"
	left.mesh = quad
	left.position.x = -0.5
	root.add_child(left)
	var right := MeshInstance3D.new()
	right.name = "Right"
	right.mesh = quad
	right.position.x = 0.5
	root.add_child(right)

	var layers: Array[Image] = []
	# The four packed spherical harmonic layers encode incident light along the camera-facing normal.
	for strength in [0.25, 0.5, 1.0, 0.5]:
		var image := Image.create_empty(4, 4, false, Image.FORMAT_RGBA8)
		image.fill(Color(strength, strength, strength))
		layers.append(image)
	var atlas := Texture2DArray.new()
	atlas.create_from_images(layers)
	_lightmap(left, atlas)
	var right_map := _lightmap(right, atlas)
	var point := Vector2i(camera.unproject_position(right.global_position))
	left.hide()
	var unlit := await _pixel(point)
	right_map.specular_intensity = 1.0
	var lit := await _pixel(point)
	left.show()
	var adjacent := await _pixel(point)
	if lit - unlit < 0.1 or absf(lit - adjacent) > 0.02:
		push_error("Specular lightmap alone=%f, disabled=%f, beside a non-specular draw=%f" % [lit, unlit, adjacent])
		quit(1)
		return
	print("WEBGPU_LIGHTMAP_BATCH_PASSED")
	quit()
