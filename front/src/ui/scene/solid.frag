#version 300 es
// The sky, a lamp that darkens what is behind something, and a light from the other side for the edges.
precision highp float;
precision highp sampler2DShadow;
in vec3 place;
in vec3 way;
in vec3 shade;
in vec4 color;
in vec2 kind;
uniform vec3 lamp;
uniform vec3 from;
uniform mat4 lit;
uniform sampler2DShadow shadow;
out vec4 seen;

float sun(vec3 look) {
    vec2 points = vec2(textureSize(shadow, 0));
    // One point of what the lamp sees is a small square: a face that leans would be darkened by itself. One looks a little
    // over it, as far as the points that are looked at go.
    float wide = 2.0 / (points.x * length(vec3(lit[0].x, lit[1].x, lit[2].x)));
    float day = max(dot(look, lamp), 0.0);
    float over = wide * (0.6 + 2.8 * sqrt(1.0 - day * day));
    vec3 at = shade + 0.5 * mat3(lit) * look * over;
    if (any(lessThan(at, vec3(0.0))) || any(greaterThan(at, vec3(1.0)))) return 1.0;
    vec2 part = 1.3 / points;
    float all = 0.0;
    for (int n = -1; n <= 1; n++)
        for (int k = -1; k <= 1; k++) all += texture(shadow, vec3(at.xy + vec2(n, k) * part, at.z - 0.0008));
    return all / 9.0;
}

vec3 written(vec3 light) {
    light = clamp(light, 0.0, 1.0);
    return mix(light * 12.92, 1.055 * pow(light, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, light));
}

void main() {
    vec3 look = normalize(way);
    float edge = pow(1.0 - max(dot(look, from), 0.0), 3.0);
    // Between the corners of a face seen in perspective, what is 1 at each of them is not quite 1.
    if (color.a < 0.99) {
        seen = vec4(written(color.rgb), color.a + 0.5 * edge);
        return;
    }
    float metal = kind.y;
    float up = look.z * 0.5 + 0.5;
    vec3 sky = mix(vec3(0.10, 0.11, 0.17), vec3(0.62, 0.68, 0.86), up);
    // Less of the sky comes to what is low, between what stands there.
    sky *= mix(0.72, 1.0, smoothstep(-0.2, 1.6, place.z));
    float day = max(dot(look, lamp), 0.0);
    if (day > 0.0) day *= sun(look);
    float shine = pow(max(dot(look, normalize(lamp + from)), 0.0), mix(26.0, 60.0, metal)) * mix(0.12, 0.7, metal);
    float back = max(dot(look, normalize(vec3(-lamp.x, 0.5, 0.25))), 0.0);
    vec3 light = color.rgb * (sky + day * vec3(1.62, 1.52, 1.36) + back * vec3(0.10, 0.13, 0.26));
    light += (day > 0.0 ? shine : 0.0) * mix(vec3(1.0), color.rgb * 1.6, metal);
    light += edge * mix(0.05, 0.16, metal) * vec3(0.55, 0.65, 1.0);
    // What is very light does not lose its colour at once.
    light = light / (1.0 + 0.22 * light);
    light = mix(light, color.rgb * (kind.x < 0.0 ? 0.92 : 1.12) + 0.02, abs(kind.x));
    seen = vec4(written(light), max(kind.x, 0.0));
}
