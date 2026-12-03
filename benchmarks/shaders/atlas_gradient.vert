#version 450
layout(location = 0) in vec2 pixel;
layout(std430, set = 0, binding = 0) readonly buffer Adjoint { vec4 grad[]; };
layout(location = 0) flat out vec4 contribution;

void main() {
    ivec2 corner = ivec2(gl_InstanceIndex & 1, gl_InstanceIndex >> 1);
    vec2 f = fract(pixel);
    vec2 weights = mix(1.0 - f, f, vec2(corner));
    ivec2 size = ivec2(ATLAS_WIDTH, ATLAS_HEIGHT);
    ivec2 texel = clamp(ivec2(floor(pixel)) + corner, ivec2(0), size - 1);
    vec2 center = (vec2(texel) + 0.5) / vec2(size);
    gl_Position = vec4(2.0 * center - 1.0, 0.5, 1.0);
    gl_PointSize = 1.0;
    contribution = grad[gl_VertexIndex] * (weights.x * weights.y);
}
