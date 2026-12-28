#version 300 es
// A form that is there many times: where each is, how it is turned and stretched, and what it is made of.
precision highp float;
layout(location = 0) in vec3 at;
layout(location = 1) in vec3 look;
layout(location = 2) in vec4 x;
layout(location = 3) in vec4 y;
layout(location = 4) in vec4 z;
layout(location = 5) in vec4 tint;
layout(location = 6) in vec2 matter;
uniform mat4 seen;
uniform mat4 lit;
out vec3 place;
out vec3 way;
out vec3 shade;
out vec4 color;
out vec2 kind;

void main() {
    vec4 here = vec4(at, 1.0);
    place = vec3(dot(x, here), dot(y, here), dot(z, here));
    // What is stretched one way looks the other way.
    vec3 wide = vec3(dot(vec3(x.x, y.x, z.x), vec3(x.x, y.x, z.x)), dot(vec3(x.y, y.y, z.y), vec3(x.y, y.y, z.y)),
        dot(vec3(x.z, y.z, z.z), vec3(x.z, y.z, z.z)));
    vec3 turned = look / max(wide, vec3(1e-9));
    way = vec3(dot(x.xyz, turned), dot(y.xyz, turned), dot(z.xyz, turned));
    shade = (lit * vec4(place, 1.0)).xyz * 0.5 + 0.5;
    color = tint;
    kind = matter;
    gl_Position = seen * vec4(place, 1.0);
}
