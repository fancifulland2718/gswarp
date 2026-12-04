#version 450
layout(location = 0) in vec2 unitCorner;
layout(std430, set = 0, binding = 0) readonly buffer Records { vec4 rows[]; };
layout(std430, set = 0, binding = 1) readonly buffer Order { uint ids[]; };
layout(location = 0) flat out vec2 center;
layout(location = 1) flat out vec4 conicOpacity;
layout(location = 2) flat out vec3 rgb;
layout(location = 3) flat out ivec4 tileRect;

void main() {
    uint k = 5u * ids[gl_InstanceIndex];
    vec4 screen = rows[k];
    center = screen.xy;
    vec4 axes = rows[k + 1u];
    vec2 pixel = center + mat2(axes.xy, axes.zw) * unitCorner;
    gl_Position = vec4((pixel + 0.5) * screen.zw - 1.0, 0.5, 1.0);
    conicOpacity = rows[k + 2u];
    rgb = rows[k + 3u].rgb;
    tileRect = ivec4(rows[k + 4u]);
}
