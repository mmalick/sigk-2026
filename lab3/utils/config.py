import numpy as np

IMAGE_SIZE = 128
NOISE_DIM = 0
COND_MODE = "relative"

CAMERA_POSITION = np.array([5.0, 5.0, 15.0], dtype=np.float32)
CAMERA_TARGET = np.array([0.0, 0.0, 0.0], dtype=np.float32)
CAMERA_UP = np.array([0.0, 1.0, 0.0], dtype=np.float32)
FOV_DEG = 45.0

_FORWARD = CAMERA_TARGET - CAMERA_POSITION
_FORWARD /= np.linalg.norm(_FORWARD)
_RIGHT = np.cross(_FORWARD, CAMERA_UP)
_RIGHT /= np.linalg.norm(_RIGHT)
_UP = np.cross(_RIGHT, _FORWARD)
_UP /= np.linalg.norm(_UP)
_TAN_HALF_FOV = float(np.tan(np.radians(FOV_DEG) / 2.0))

COND_MIN = [-20, -20, -20, 0, 0, 0, 3, -20, -20, -20]
COND_MAX = [20, 20, 20, 255, 255, 255, 20, 20, 20, 20]

COND_DIMS = {"raw": 10, "relative": 13}


def get_cond_dim(mode=COND_MODE):
    return COND_DIMS[mode]


def normalize_condition(values):
    lo = np.asarray(COND_MIN, dtype=np.float32)
    hi = np.asarray(COND_MAX, dtype=np.float32)
    return 2.0 * (np.asarray(values, dtype=np.float32) - lo) / (hi - lo) - 1.0


def encode_condition(values, mode=COND_MODE):
    arr = np.asarray(values, dtype=np.float32)
    if mode == "raw":
        return normalize_condition(arr)

    obj_pos = arr[0:3]
    diffuse_rgb = arr[3:6]
    shininess = arr[6]
    light_pos = arr[7:10]

    rel_cam = obj_pos - CAMERA_POSITION
    depth = float(np.dot(rel_cam, _FORWARD))
    horiz = float(np.dot(rel_cam, _RIGHT))
    vert = float(np.dot(rel_cam, _UP))
    denom = max(depth * _TAN_HALF_FOV, 1e-4)

    img_x = float(np.clip(horiz / denom, -1.5, 1.5))
    img_y = float(np.clip(-vert / denom, -1.5, 1.5))
    depth_norm = float(np.clip((depth - 1.0) / 20.0 - 1.0, -1.0, 1.0))

    rel_light = (light_pos - obj_pos) / 40.0
    rel_view = (CAMERA_POSITION - obj_pos) / 40.0

    diffuse_norm = 2.0 * (diffuse_rgb / 255.0) - 1.0
    shininess_norm = float(2.0 * (shininess - 3.0) / 17.0 - 1.0)

    return np.array(
        [
            img_x, img_y, depth_norm,
            rel_light[0], rel_light[1], rel_light[2],
            rel_view[0], rel_view[1], rel_view[2],
            diffuse_norm[0], diffuse_norm[1], diffuse_norm[2],
            shininess_norm,
        ],
        dtype=np.float32,
    )
