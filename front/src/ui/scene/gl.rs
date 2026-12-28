//! What a scene looks like, on the graphics card: its forms are sent there once, and only where they are changes.

use js_sys::{Float32Array, Uint32Array};
use po_scene::{BACK, Picture, ROW, Shape, written};
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    HtmlCanvasElement, WebGl2RenderingContext as Gl, WebGlBuffer, WebGlContextAttributes,
    WebGlFramebuffer, WebGlProgram, WebGlRenderbuffer, WebGlTexture, WebGlVertexArrayObject,
};

/// So many parts of the light, each way.
const MAP: i32 = 1024;
/// A form that was not there for so many pictures is forgotten.
const FORGOTTEN: u32 = 90;

struct Form {
    shape: Shape,
    all: WebGlVertexArrayObject,
    rows: WebGlBuffer,
    held: [WebGlBuffer; 2],
    many: i32,
    /// The last picture that it was in.
    last: u32,
}

/// Where something is drawn that is not the page.
struct Room {
    frame: WebGlFramebuffer,
    drawn: WebGlTexture,
}

/// What depends on how big the picture is.
struct Rooms {
    size: [i32; 2],
    /// Drawn with smooth edges, then read as a picture.
    smooth: WebGlFramebuffer,
    held: [WebGlRenderbuffer; 2],
    whole: Room,
    /// Twice what goes around a light: near it, and far from it.
    halos: [Room; 4],
}

pub struct Drawer {
    gl: Gl,
    solid: WebGlProgram,
    /// The same forms, for the lamp: only how far they are.
    dark: WebGlProgram,
    halo: WebGlProgram,
    page: WebGlProgram,
    shadow: Room,
    rooms: Option<Rooms>,
    forms: Vec<Form>,
    pictures: u32,
}

type Made<T> = Result<T, JsValue>;

fn made<T>(it: Option<T>) -> Made<T> {
    it.ok_or_else(|| JsValue::from_str("the graphics card gives nothing more"))
}

fn program(gl: &Gl, first: &str, second: &str) -> Made<WebGlProgram> {
    let program = made(gl.create_program())?;
    for (kind, source) in [(Gl::VERTEX_SHADER, first), (Gl::FRAGMENT_SHADER, second)] {
        let part = made(gl.create_shader(kind))?;
        gl.shader_source(&part, source);
        gl.compile_shader(&part);
        gl.attach_shader(&program, &part);
        gl.delete_shader(Some(&part));
        if gl.get_shader_parameter(&part, Gl::COMPILE_STATUS) != true && !gl.is_context_lost() {
            return Err(gl.get_shader_info_log(&part).unwrap_or_default().into());
        }
    }
    gl.link_program(&program);
    if gl.get_program_parameter(&program, Gl::LINK_STATUS) != true && !gl.is_context_lost() {
        return Err(gl.get_program_info_log(&program).unwrap_or_default().into());
    }
    Ok(program)
}

/// A picture that is drawn in, of so many points each way.
fn room(gl: &Gl, [wide, high]: [i32; 2], is_depth: bool) -> Made<Room> {
    let (kind, format, of, at, smooth) = match is_depth {
        true => (
            Gl::DEPTH_COMPONENT24,
            Gl::DEPTH_COMPONENT,
            Gl::UNSIGNED_INT,
            Gl::DEPTH_ATTACHMENT,
            Gl::LINEAR,
        ),
        false => (
            Gl::RGBA8,
            Gl::RGBA,
            Gl::UNSIGNED_BYTE,
            Gl::COLOR_ATTACHMENT0,
            Gl::LINEAR,
        ),
    };
    let drawn = made(gl.create_texture())?;
    gl.bind_texture(Gl::TEXTURE_2D, Some(&drawn));
    gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_u8_array(
        Gl::TEXTURE_2D,
        0,
        kind as i32,
        wide,
        high,
        0,
        format,
        of,
        None,
    )?;
    let set = |name: u32, to: u32| gl.tex_parameteri(Gl::TEXTURE_2D, name, to as i32);
    set(Gl::TEXTURE_MIN_FILTER, smooth);
    set(Gl::TEXTURE_MAG_FILTER, smooth);
    set(Gl::TEXTURE_WRAP_S, Gl::CLAMP_TO_EDGE);
    set(Gl::TEXTURE_WRAP_T, Gl::CLAMP_TO_EDGE);
    if is_depth {
        set(Gl::TEXTURE_COMPARE_MODE, Gl::COMPARE_REF_TO_TEXTURE);
        set(Gl::TEXTURE_COMPARE_FUNC, Gl::LEQUAL);
    }
    let frame = made(gl.create_framebuffer())?;
    gl.bind_framebuffer(Gl::FRAMEBUFFER, Some(&frame));
    gl.framebuffer_texture_2d(Gl::FRAMEBUFFER, at, Gl::TEXTURE_2D, Some(&drawn), 0);
    Ok(Room { frame, drawn })
}

impl Rooms {
    fn new(gl: &Gl, size: [i32; 2]) -> Made<Self> {
        let smooth = made(gl.create_framebuffer())?;
        gl.bind_framebuffer(Gl::FRAMEBUFFER, Some(&smooth));
        let most = gl.get_parameter(Gl::MAX_SAMPLES)?.as_f64().unwrap_or(1.0) as i32;
        let held = |kind: u32, at: u32| -> Made<WebGlRenderbuffer> {
            let it = made(gl.create_renderbuffer())?;
            gl.bind_renderbuffer(Gl::RENDERBUFFER, Some(&it));
            gl.renderbuffer_storage_multisample(
                Gl::RENDERBUFFER,
                most.min(4),
                kind,
                size[0],
                size[1],
            );
            gl.framebuffer_renderbuffer(Gl::FRAMEBUFFER, at, Gl::RENDERBUFFER, Some(&it));
            Ok(it)
        };
        let held = [
            held(Gl::RGBA8, Gl::COLOR_ATTACHMENT0)?,
            held(Gl::DEPTH_COMPONENT24, Gl::DEPTH_ATTACHMENT)?,
        ];
        let part = |by: i32| room(gl, size.map(|it| (it / by).max(1)), false);
        Ok(Self {
            size,
            smooth,
            held,
            whole: room(gl, size, false)?,
            halos: [part(3)?, part(3)?, part(8)?, part(8)?],
        })
    }

    fn forget(&self, gl: &Gl) {
        gl.delete_framebuffer(Some(&self.smooth));
        self.held
            .iter()
            .for_each(|it| gl.delete_renderbuffer(Some(it)));
        for it in self.halos.iter().chain([&self.whole]) {
            gl.delete_framebuffer(Some(&it.frame));
            gl.delete_texture(Some(&it.drawn));
        }
    }
}

impl Form {
    fn new(gl: &Gl, shape: Shape) -> Made<Self> {
        let (points, faces) = shape.mesh();
        let all = made(gl.create_vertex_array())?;
        gl.bind_vertex_array(Some(&all));
        let held = [made(gl.create_buffer())?, made(gl.create_buffer())?];
        gl.bind_buffer(Gl::ARRAY_BUFFER, Some(&held[0]));
        let points = Float32Array::from(points.as_slice());
        gl.buffer_data_with_array_buffer_view(Gl::ARRAY_BUFFER, &points, Gl::STATIC_DRAW);
        for (n, at) in [(0, 0), (1, 12)] {
            gl.enable_vertex_attrib_array(n);
            gl.vertex_attrib_pointer_with_i32(n, 3, Gl::FLOAT, false, 24, at);
        }
        gl.bind_buffer(Gl::ELEMENT_ARRAY_BUFFER, Some(&held[1]));
        let many = faces.len() as i32;
        let faces = Uint32Array::from(faces.as_slice());
        gl.buffer_data_with_array_buffer_view(Gl::ELEMENT_ARRAY_BUFFER, &faces, Gl::STATIC_DRAW);
        let rows = made(gl.create_buffer())?;
        gl.bind_buffer(Gl::ARRAY_BUFFER, Some(&rows));
        for (n, (long, at)) in [(4, 0), (4, 16), (4, 32), (4, 48), (2, 64)]
            .into_iter()
            .enumerate()
        {
            let n = n as u32 + 2;
            gl.enable_vertex_attrib_array(n);
            gl.vertex_attrib_pointer_with_i32(n, long, Gl::FLOAT, false, ROW as i32 * 4, at);
            gl.vertex_attrib_divisor(n, 1);
        }
        gl.bind_vertex_array(None);
        Ok(Self {
            shape,
            all,
            rows,
            held,
            many,
            last: 0,
        })
    }

    fn forget(&self, gl: &Gl) {
        gl.delete_vertex_array(Some(&self.all));
        self.held
            .iter()
            .chain([&self.rows])
            .for_each(|it| gl.delete_buffer(Some(it)));
    }
}

impl Drawer {
    /// Nothing when this browser, or this machine, does not draw this way.
    pub fn new(canvas: &HtmlCanvasElement) -> Option<Self> {
        let wants = WebGlContextAttributes::new();
        wants.set_alpha(false);
        wants.set_antialias(false);
        wants.set_depth(false);
        let gl = canvas
            .get_context_with_context_options("webgl2", &wants)
            .ok()??;
        let gl = gl.dyn_into::<Gl>().ok()?;
        let made = || -> Made<Self> {
            Ok(Self {
                solid: program(&gl, include_str!("solid.vert"), include_str!("solid.frag"))?,
                dark: program(
                    &gl,
                    include_str!("solid.vert"),
                    "#version 300 es\nprecision mediump float;\nvoid main() {}\n",
                )?,
                halo: program(&gl, include_str!("page.vert"), include_str!("halo.frag"))?,
                page: program(&gl, include_str!("page.vert"), include_str!("page.frag"))?,
                shadow: room(&gl, [MAP; 2], true)?,
                rooms: None,
                forms: Vec::new(),
                pictures: 0,
                gl: gl.clone(),
            })
        };
        made()
            .inspect_err(|why| web_sys::console::warn_2(&"a 3D scene cannot be drawn:".into(), why))
            .ok()
    }

    /// Each form with what is drawn of it now.
    fn place(&mut self, picture: &Picture) -> Made<Vec<(usize, i32, bool)>> {
        let gl = &self.gl;
        self.pictures += 1;
        let mut drawn = Vec::with_capacity(picture.groups.len());
        for it in &picture.groups {
            // The same form can be there twice: as it is, and as one sees through it.
            let is_free = |form: &Form| form.shape == it.shape && form.last != self.pictures;
            let n = match self.forms.iter().position(is_free) {
                Some(n) => n,
                None => {
                    self.forms.push(Form::new(gl, it.shape.clone())?);
                    self.forms.len() - 1
                }
            };
            let form = &mut self.forms[n];
            form.last = self.pictures;
            gl.bind_buffer(Gl::ARRAY_BUFFER, Some(&form.rows));
            let rows = Float32Array::from(it.rows.as_slice());
            gl.buffer_data_with_array_buffer_view(Gl::ARRAY_BUFFER, &rows, Gl::DYNAMIC_DRAW);
            drawn.push((n, (it.rows.len() / ROW) as i32, it.is_ghost));
        }
        Ok(drawn)
    }

    fn matrix(&self, of: &WebGlProgram, name: &str, to: &[f32; 16]) {
        let at = self.gl.get_uniform_location(of, name);
        self.gl
            .uniform_matrix4fv_with_f32_array(at.as_ref(), false, to);
    }

    fn form(&self, (n, many, _): (usize, i32, bool)) {
        let form = &self.forms[n];
        self.gl.bind_vertex_array(Some(&form.all));
        self.gl.draw_elements_instanced_with_i32(
            Gl::TRIANGLES,
            form.many,
            Gl::UNSIGNED_INT,
            0,
            many,
        );
    }

    /// `[wide, high]`: in points of the screen.
    pub fn draw(&mut self, picture: &Picture, size: [i32; 2]) -> Result<(), JsValue> {
        if self.gl.is_context_lost() {
            return Ok(());
        }
        if self.rooms.as_ref().is_none_or(|it| it.size != size) {
            if let Some(it) = self.rooms.take() {
                it.forget(&self.gl);
            }
            self.rooms = Some(Rooms::new(&self.gl, size)?);
        }
        let drawn = self.place(picture)?;
        let Some(rooms) = &self.rooms else {
            return Ok(());
        };
        let gl = &self.gl;
        let three = |of: &WebGlProgram, name: &str, to: &[f32; 3]| {
            gl.uniform3fv_with_f32_array(gl.get_uniform_location(of, name).as_ref(), to);
        };
        gl.use_program(Some(&self.dark));
        gl.enable(Gl::DEPTH_TEST);
        gl.enable(Gl::CULL_FACE);
        // Where `x` goes to the left, what turned to the left turns to the right.
        gl.front_face(Gl::CW);
        gl.active_texture(Gl::TEXTURE0);

        // What the lamp sees.
        gl.bind_texture(Gl::TEXTURE_2D, None);
        gl.bind_framebuffer(Gl::FRAMEBUFFER, Some(&self.shadow.frame));
        gl.viewport(0, 0, MAP, MAP);
        gl.clear(Gl::DEPTH_BUFFER_BIT);
        self.matrix(&self.dark, "seen", &picture.lit);
        drawn
            .iter()
            .filter(|it| !it.2)
            .for_each(|it| self.form(*it));

        // What one sees.
        gl.bind_framebuffer(Gl::FRAMEBUFFER, Some(&rooms.smooth));
        gl.viewport(0, 0, size[0], size[1]);
        let [r, g, b] = written(BACK);
        gl.clear_color(r, g, b, 0.0);
        gl.clear(Gl::COLOR_BUFFER_BIT | Gl::DEPTH_BUFFER_BIT);
        gl.bind_texture(Gl::TEXTURE_2D, Some(&self.shadow.drawn));
        gl.use_program(Some(&self.solid));
        self.matrix(&self.solid, "seen", &picture.seen);
        self.matrix(&self.solid, "lit", &picture.lit);
        three(&self.solid, "lamp", &picture.lamp);
        three(&self.solid, "from", &picture.from);
        drawn
            .iter()
            .filter(|it| !it.2)
            .for_each(|it| self.form(*it));
        gl.enable(Gl::BLEND);
        gl.depth_mask(false);
        gl.blend_func_separate(Gl::SRC_ALPHA, Gl::ONE_MINUS_SRC_ALPHA, Gl::ZERO, Gl::ONE);
        drawn.iter().filter(|it| it.2).for_each(|it| self.form(*it));
        gl.depth_mask(true);
        gl.disable(Gl::BLEND);
        gl.disable(Gl::DEPTH_TEST);
        gl.disable(Gl::CULL_FACE);
        gl.bind_vertex_array(None);
        gl.bind_framebuffer(Gl::READ_FRAMEBUFFER, Some(&rooms.smooth));
        gl.bind_framebuffer(Gl::DRAW_FRAMEBUFFER, Some(&rooms.whole.frame));
        let [wide, high] = size;
        gl.blit_framebuffer(
            0,
            0,
            wide,
            high,
            0,
            0,
            wide,
            high,
            Gl::COLOR_BUFFER_BIT,
            Gl::NEAREST,
        );
        gl.invalidate_framebuffer(
            Gl::READ_FRAMEBUFFER,
            &js_sys::Array::of2(&Gl::COLOR_ATTACHMENT0.into(), &Gl::DEPTH_ATTACHMENT.into()),
        )?;

        // What goes around the lights, near them, then farther.
        gl.use_program(Some(&self.halo));
        let is_first = gl.get_uniform_location(&self.halo, "first");
        let way = gl.get_uniform_location(&self.halo, "way");
        let [near, near_too, far, far_too] = &rooms.halos;
        let steps = [
            (&rooms.whole, near, 3),
            (near, near_too, 3),
            (near_too, far, 8),
            (far, far_too, 8),
        ];
        for (n, (read, to, by)) in steps.into_iter().enumerate() {
            let part = size.map(|it| (it / by).max(1));
            gl.bind_framebuffer(Gl::FRAMEBUFFER, Some(&to.frame));
            gl.viewport(0, 0, part[0], part[1]);
            gl.bind_texture(Gl::TEXTURE_2D, Some(&read.drawn));
            gl.uniform1i(is_first.as_ref(), i32::from(n == 0));
            let one = |k: usize, it: i32| if n % 2 == k { 1.4 / it as f32 } else { 0.0 };
            gl.uniform2f(way.as_ref(), one(0, part[0]), one(1, part[1]));
            gl.draw_arrays(Gl::TRIANGLES, 0, 3);
        }
        gl.bind_framebuffer(Gl::FRAMEBUFFER, None);
        gl.viewport(0, 0, wide, high);
        gl.use_program(Some(&self.page));
        for (n, (name, it)) in [
            ("drawn", &rooms.whole),
            ("near", near_too),
            ("far", far_too),
        ]
        .into_iter()
        .enumerate()
        {
            gl.active_texture(Gl::TEXTURE0 + n as u32);
            gl.bind_texture(Gl::TEXTURE_2D, Some(&it.drawn));
            gl.uniform1i(gl.get_uniform_location(&self.page, name).as_ref(), n as i32);
        }
        gl.draw_arrays(Gl::TRIANGLES, 0, 3);

        let (now, gone) = (self.pictures, |it: &Form, now: u32| {
            now - it.last > FORGOTTEN
        });
        self.forms
            .iter()
            .filter(|it| gone(it, now))
            .for_each(|it| it.forget(gl));
        self.forms.retain(|it| !gone(it, now));
        Ok(())
    }
}

impl Drop for Drawer {
    fn drop(&mut self) {
        // A browser keeps few of them, and drops the oldest when there is one more: this one is not needed.
        if let Ok(Some(it)) = self.gl.get_extension("WEBGL_lose_context") {
            it.unchecked_into::<web_sys::WebglLoseContext>()
                .lose_context();
        }
    }
}
