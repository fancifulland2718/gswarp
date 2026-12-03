#version 450
layout(location = 0) flat in vec4 contribution;
layout(location = 0) out vec4 gradient;

void main() {
    gradient = contribution;
}
