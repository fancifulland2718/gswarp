#version 450
layout(location = 0) flat in vec2 center;
layout(location = 1) flat in vec4 conicOpacity;
layout(location = 2) flat in vec3 rgb;
layout(location = 3) flat in ivec4 tileRect;
layout(location = 0) out vec4 contribution;

void main() {
    ivec2 tile = ivec2(gl_FragCoord.xy) / 16;
    if (any(lessThan(tile, tileRect.xy)) || any(greaterThanEqual(tile, tileRect.zw))) discard;
    vec2 d = center - (gl_FragCoord.xy - 0.5);
    float power = -0.5 * (conicOpacity.x * d.x * d.x + conicOpacity.z * d.y * d.y)
                  - conicOpacity.y * d.x * d.y;
    float alpha = min(0.99, conicOpacity.w * exp(min(power, 0.0)));
    if (power > 0.0 || alpha < 1.0 / 255.0) discard;
    contribution = vec4(alpha * rgb, alpha);
}
