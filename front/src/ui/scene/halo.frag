#version 300 es
// What is a light goes a little around it: one way, then the other.
precision mediump float;
in vec2 at;
uniform sampler2D drawn;
uniform vec2 way;
uniform bool first;
out vec4 seen;

vec3 there(vec2 at) {
    vec4 it = texture(drawn, at);
    return first ? it.rgb * it.a : it.rgb;
}

void main() {
    const float parts[5] = float[](0.2042, 0.1802, 0.1238, 0.0663, 0.0276);
    vec3 all = there(at) * parts[0];
    for (int n = 1; n < 5; n++) all += (there(at + way * float(n)) + there(at - way * float(n))) * parts[n];
    seen = vec4(all, 1.0);
}
