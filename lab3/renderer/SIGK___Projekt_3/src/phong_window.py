import csv
import os

import moderngl
import numpy as np
from PIL import Image
from pyrr import Matrix44

from base_window import BaseWindow


class PhongWindow(BaseWindow):
    image_count = 3000
    random_seed = 42

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.frame = 0
        self.rng = np.random.default_rng(self.random_seed)
        self.records = []

    def init_shaders_variables(self):
        self.model_view_projection = self.program["model_view_projection"]
        self.model_matrix = self.program["model_matrix"]
        self.material_diffuse = self.program["material_diffuse"]
        self.material_shininess = self.program["material_shininess"]
        self.light_position = self.program["light_position"]
        self.camera_position = self.program["camera_position"]

    def on_render(self, time: float, frame_time: float):

        if self.frame >= self.image_count:
            self._save_conditions()
            self.wnd.close()
            return

        self.ctx.clear(0.0, 0.0, 0.0, 0.0)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

        camera_position = np.array([5.0, 5.0, 15.0], dtype=np.float32)
        target = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        forward = target - camera_position
        forward /= np.linalg.norm(forward)

        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(forward, world_up)
        right /= np.linalg.norm(right)

        up = np.cross(right, forward)
        up /= np.linalg.norm(up)

        fov = np.radians(45.0)
        tan_half_fov = np.tan(fov / 2.0)
        sphere_radius = 1.0

        while True:
            object_position = self.rng.uniform(-20.0, 20.0, 3).astype(np.float32)
            relative_position = object_position - camera_position

            depth = np.dot(relative_position, forward)
            horizontal = np.dot(relative_position, right)
            vertical = np.dot(relative_position, up)
            margin = sphere_radius / np.cos(fov / 2.0)

            visible = (
                depth >= sphere_radius + 0.1
                and abs(horizontal) <= depth * tan_half_fov - margin
                and abs(vertical) <= depth * tan_half_fov - margin
            )
            if visible:
                break

        diffuse_rgb = self.rng.integers(0, 256, 3).astype(np.float32)
        shininess = float(self.rng.uniform(3.0, 20.0))

        while True:
            light_position = self.rng.uniform(-20.0, 20.0, 3).astype(np.float32)
            if np.linalg.norm(light_position - object_position) > sphere_radius + 0.1:
                break

        model_matrix = Matrix44.from_translation(object_position.tolist())
        projection = Matrix44.perspective_projection(45.0, self.aspect_ratio, 0.1, 1000.0)
        view = Matrix44.look_at(camera_position, (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        model_view_projection = projection * view * model_matrix

        self.model_view_projection.write(model_view_projection.astype("f4").tobytes())
        self.model_matrix.write(model_matrix.astype("f4").tobytes())
        self.material_diffuse.write((diffuse_rgb / 255.0).astype("f4").tobytes())
        self.material_shininess.write(np.array([shininess], dtype="f4").tobytes())
        self.light_position.write(light_position.astype("f4").tobytes())
        self.camera_position.write(camera_position.astype("f4").tobytes())

        self.vao.render()

        if self.output_path:
            image = (
                Image.frombuffer("RGBA", self.wnd.size, self.wnd.fbo.read(components=4))
                .transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            )
            filename = f"image_{self.frame:04d}.png"
            image.save(os.path.join(self.output_path, filename))

            self.records.append({
                "image": filename,
                "obj_x": float(object_position[0]),
                "obj_y": float(object_position[1]),
                "obj_z": float(object_position[2]),
                "diffuse_r": int(diffuse_rgb[0]),
                "diffuse_g": int(diffuse_rgb[1]),
                "diffuse_b": int(diffuse_rgb[2]),
                "shininess": shininess,
                "light_x": float(light_position[0]),
                "light_y": float(light_position[1]),
                "light_z": float(light_position[2]),
            })

        self.frame += 1

        if self.frame % 25 == 0:
            print(f"Zapisano {self.frame}/{self.image_count}")

        if self.frame >= self.image_count:
            self._save_conditions()
            self.wnd.close()

    def _save_conditions(self):
        if not self.records or not self.output_path:
            return

        csv_path = os.path.join(
            os.path.dirname(os.path.normpath(self.output_path)),
            "conditions.csv"
        )
        with open(csv_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.records[0].keys())
            writer.writeheader()
            writer.writerows(self.records)

        print(f"Gotowe: {len(self.records)} obrazów. CSV: {csv_path}")
