#[compute]

#version 450

#VERSION_DEFINES

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(rgba16f, set = 0, binding = 0) uniform image2D dest_image;
layout(set = 0, binding = 1) uniform sampler2D source_ssil;

layout(set = 1, binding = 0) uniform sampler2D depth_buffer;
layout(rgba8, set = 1, binding = 1) uniform restrict readonly image2D normal_buffer;

layout(push_constant, std430) uniform Params {
	float edge_sharpness;
	float pad;
	vec2 half_screen_pixel_size;
}
params;

vec3 load_normal(ivec2 p_pos) {
	vec3 encoded_normal = normalize(imageLoad(normal_buffer, p_pos).xyz * 2.0 - 1.0);
	encoded_normal.z = -encoded_normal.z;
	return encoded_normal;
}

void add_sample(float threshold, float p_center_depth, float p_depth_value, vec3 p_center_norm, vec3 p_norm_value, vec4 p_ssil, inout vec4 r_sum, inout float r_weight_sum) {
	float depth_weight = (abs(p_depth_value - p_center_depth) / max(p_center_depth, 0.001)) <= threshold ? 1.0 : 0.0;
	float normal_weight = dot(p_norm_value, p_center_norm) >= 0.8 ? 1.0 : 0.0;

	float weight = 1.0;
	if (depth_weight == 0.0) {
		weight -= 0.5;
	}

	if (normal_weight == 0.0) {
		weight -= 0.5;
	}

	r_weight_sum += weight;
	r_sum += weight * p_ssil;
}

vec4 bilateral_upsample(ivec2 p_pos, vec2 p_coord) {

	vec2 step_uv = 1.0 / vec2(textureSize(source_ssil, 0));

	vec4 vC = textureLod(source_ssil, vec2(p_coord), 0.0);
	vec4 vL = textureLod(source_ssil, vec2(p_coord.x - step_uv.x, p_coord.y), 0.0);
	vec4 vT = textureLod(source_ssil, vec2(p_coord.x, p_coord.y - step_uv.y), 0.0);
	vec4 vR = textureLod(source_ssil, vec2(p_coord.x + step_uv.x, p_coord.y), 0.0);
	vec4 vB = textureLod(source_ssil, vec2(p_coord.x, p_coord.y + step_uv.y), 0.0);

	float dC = textureLod(depth_buffer, vec2(p_coord), 0.0).r;
	float dL = textureLod(depth_buffer, vec2(p_coord.x - step_uv.x, p_coord.y), 0.0).r;
	float dT = textureLod(depth_buffer, vec2(p_coord.x, p_coord.y - step_uv.y), 0.0).r;
	float dR = textureLod(depth_buffer, vec2(p_coord.x + step_uv.x, p_coord.y), 0.0).r;
	float dB = textureLod(depth_buffer, vec2(p_coord.x, p_coord.y + step_uv.y), 0.0).r;	

	ivec2 full_res_pos = ivec2(p_coord * imageSize(normal_buffer));
	vec3 nC = load_normal(full_res_pos);
	vec3 nL = load_normal(ivec2(full_res_pos.x - 1, full_res_pos.y));
	vec3 nT = load_normal(ivec2(full_res_pos.x, full_res_pos.y - 1));
	vec3 nR = load_normal(ivec2(full_res_pos.x + 1, full_res_pos.y));
	vec3 nB = load_normal(ivec2(full_res_pos.x, full_res_pos.y + 1));

	float sum_weight = 0.5;
	vec4 sum = vC * sum_weight;
	float threshold = params.edge_sharpness;

	add_sample(threshold, dC, dL, nC, nL, vL, sum, sum_weight);
	add_sample(threshold, dC, dT, nC, nT, vT, sum, sum_weight);
	add_sample(threshold, dC, dR, nC, nR, vR, sum, sum_weight);
	add_sample(threshold, dC, dB, nC, nB, vB, sum, sum_weight);

	return sum / sum_weight;
}

void main() {
	ivec2 ssC = ivec2(gl_GlobalInvocationID.xy);

	vec2 p_coord = (vec2(ssC) + 0.5) * vec2(params.half_screen_pixel_size);

	vec4 upsampled_ssil = bilateral_upsample(ssC, p_coord);

	imageStore(dest_image, ssC, upsampled_ssil);
}
