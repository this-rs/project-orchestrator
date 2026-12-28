#version 300 es
precision mediump float;
in vec2 at;
uniform sampler2D drawn;
uniform sampler2D near;
uniform sampler2D far;
out vec4 seen;

void main() {
    vec3 light = texture(near, at).rgb * 0.3 + texture(far, at).rgb * 0.62;
    vec3 here = texture(drawn, at).rgb;
    seen = vec4(here + light * (1.0 - 0.6 * here), 1.0);
}
