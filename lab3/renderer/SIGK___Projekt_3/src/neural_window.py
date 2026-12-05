from pathlib import Path

import moderngl
import numpy as np
from PIL import Image
from pyrr import Matrix44
import torch

from phong_window import PhongWindow


_QUAD_VERT = """
#version 330 core
in vec2 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

_QUAD_FRAG = """
#version 330 core
uniform sampler2D tex;
in vec2 v_uv;
out vec4 f_color;
void main() {
    f_color = texture(tex, v_uv);
}
"""


class NeuralPhongWindow(PhongWindow):
    window_size = (512, 256)
    aspect_ratio = 2.0
    title = "SIGK 3 - OpenGL Phong (lewa) vs Siec GAN (prawa)"

    generator = None
    encode_fn = None
    cond_mode = "relative"
    device = torch.device("cpu")

    @classmethod
    def add_arguments(cls, parser):
        super().add_arguments(parser)
        parser.add_argument("--frames", type=int, default=0)
        parser.add_argument("--seed", type=int, default=123)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.rng = np.random.default_rng(self.argv.seed)
        if self.generator is None or self.encode_fn is None:
            raise RuntimeError("Uruchom przez: python scripts/run_neural_renderer.py")

        self.ref_fbo = self.ctx.simple_framebuffer((128, 128), components=4)
        self.quad_prog = self.ctx.program(vertex_shader=_QUAD_VERT, fragment_shader=_QUAD_FRAG)
        verts = np.array([
            -1.0, -1.0, 0.0, 0.0,
             1.0, -1.0, 1.0, 0.0,
            -1.0,  1.0, 0.0, 1.0,
             1.0,  1.0, 1.0, 1.0,
        ], dtype="f4")
        self.quad_vao = self.ctx.simple_vertex_array(
            self.quad_prog, self.ctx.buffer(verts.tobytes()), "in_pos", "in_uv"
        )
        self.tex = self.ctx.texture((256, 128), 3)
        self.tex.filter = (moderngl.NEAREST, moderngl.NEAREST)

        self.current_pair = None
        self._render_new_pair()

    def _sample_params(self):
        cam = np.array([5.0, 5.0, 15.0], dtype=np.float32)
        forward = np.array([0.0, 0.0, 0.0], dtype=np.float32) - cam
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        up /= np.linalg.norm(up)

        fov = np.radians(45.0)
        tan_half = np.tan(fov / 2.0)
        margin = 1.0 / np.cos(fov / 2.0)

        while True:
            obj = self.rng.uniform(-20.0, 20.0, 3).astype(np.float32)
            rel = obj - cam
            d, h, v = np.dot(rel, forward), np.dot(rel, right), np.dot(rel, up)
            if d >= 1.1 and abs(h) <= d * tan_half - margin and abs(v) <= d * tan_half - margin:
                break

        diff = self.rng.integers(0, 256, 3).astype(np.float32)
        shininess = float(self.rng.uniform(3.0, 20.0))
        while True:
            light = self.rng.uniform(-20.0, 20.0, 3).astype(np.float32)
            if np.linalg.norm(light - obj) > 1.1:
                break
        return cam, obj, diff, shininess, light

    @torch.no_grad()
    def _render_new_pair(self):
        cam, obj, diff, shin, light = self._sample_params()

        self.ref_fbo.use()
        self.ctx.viewport = (0, 0, 128, 128)
        self.ctx.clear(0.0, 0.0, 0.0, 0.0)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

        model = Matrix44.from_translation(obj.tolist())
        proj = Matrix44.perspective_projection(45.0, 1.0, 0.1, 1000.0)
        view = Matrix44.look_at(cam, (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        self.model_view_projection.write((proj * view * model).astype("f4").tobytes())
        self.model_matrix.write(model.astype("f4").tobytes())
        self.material_diffuse.write((diff / 255.0).astype("f4").tobytes())
        self.material_shininess.write(np.array([shin], dtype="f4").tobytes())
        self.light_position.write(light.astype("f4").tobytes())
        self.camera_position.write(cam.astype("f4").tobytes())
        self.vao.render()

        raw = self.ref_fbo.read(components=3)
        ref = np.asarray(
            Image.frombuffer("RGB", (128, 128), raw).transpose(Image.Transpose.FLIP_TOP_BOTTOM),
            dtype=np.uint8,
        )

        vals = [*obj.tolist(), *diff.tolist(), shin, *light.tolist()]
        cond = torch.tensor(self.encode_fn(vals, mode=self.cond_mode), dtype=torch.float32, device=self.device)[None]
        pred = self.generator(cond)[0].cpu()
        gen = (((pred.clamp(-1, 1) + 1.0) / 2.0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)

        self.current_pair = np.concatenate([ref, gen], axis=1)
        self.tex.write(np.ascontiguousarray(np.flipud(self.current_pair)).tobytes())

    def _save_pair(self):
        out_dir = Path(self.output_path) if self.output_path else Path("results/live_comparisons")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"compare_{self.frame:04d}.png"
        Image.fromarray(self.current_pair).save(out_file)
        print("Zapisano:", out_file)

    def on_key_event(self, key, action, modifiers):
        if action != self.wnd.keys.ACTION_PRESS:
            return
        if key == self.wnd.keys.SPACE:
            self.frame += 1
            self._render_new_pair()
        elif key == self.wnd.keys.S:
            self._save_pair()

    def on_render(self, time: float, frame_time: float):
        if self.argv.frames > 0:
            if self.frame >= self.argv.frames:
                self.wnd.close()
                return
            if self.output_path:
                self._save_pair()
            self.frame += 1
            if self.frame < self.argv.frames:
                self._render_new_pair()

        self.wnd.use()
        self.ctx.viewport = (0, 0, *self.wnd.buffer_size)
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.tex.use(location=0)
        self.quad_prog["tex"].value = 0
        self.quad_vao.render(moderngl.TRIANGLE_STRIP)
