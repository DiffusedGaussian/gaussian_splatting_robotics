"""Parse COLMAP binary output: cameras.bin, images.bin, points3D.bin.

[infra] Phase 1 — see docs/plan.md.

Binary format reference:
https://colmap.github.io/format.html
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# model_id -> (name, number of params)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),  # f, cx, cy
    1: ("PINHOLE", 4),  # fx, fy, cx, cy
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


@dataclass
class ColmapCamera:
    camera_id: int
    model: str
    width: int
    height: int
    params: np.ndarray  # model-dependent, see CAMERA_MODELS


@dataclass
class ColmapImage:
    image_id: int
    qvec: np.ndarray  # (4,) world-to-camera rotation quaternion (qw, qx, qy, qz)
    tvec: np.ndarray  # (3,) world-to-camera translation
    camera_id: int
    name: str


def _read(fh, fmt: str):
    return struct.unpack(fmt, fh.read(struct.calcsize(fmt)))


def read_cameras_binary(path: Path) -> dict[int, ColmapCamera]:
    cameras = {}
    with open(path, "rb") as fh:
        (num_cameras,) = _read(fh, "<Q")
        for _ in range(num_cameras):
            camera_id, model_id, width, height = _read(fh, "<iiQQ")
            model_name, num_params = CAMERA_MODELS[model_id]
            params = np.array(_read(fh, f"<{num_params}d"))
            cameras[camera_id] = ColmapCamera(
                camera_id, model_name, int(width), int(height), params
            )
    return cameras


def read_images_binary(path: Path) -> dict[int, ColmapImage]:
    images = {}
    with open(path, "rb") as fh:
        (num_images,) = _read(fh, "<Q")
        for _ in range(num_images):
            image_id = _read(fh, "<i")[0]
            qvec = np.array(_read(fh, "<4d"))
            tvec = np.array(_read(fh, "<3d"))
            camera_id = _read(fh, "<i")[0]
            name = b""
            while (c := fh.read(1)) != b"\x00":
                name += c
            (num_points2d,) = _read(fh, "<Q")
            # 2D keypoints (x, y, point3D_id) — not needed for training, skip.
            fh.seek(num_points2d * 24, 1)
            images[image_id] = ColmapImage(
                image_id, qvec, tvec, camera_id, name.decode("utf-8")
            )
    return images


def read_points3d_binary(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Returns (xyz [N,3] float64, rgb [N,3] uint8)."""
    with open(path, "rb") as fh:
        (num_points,) = _read(fh, "<Q")
        xyz = np.empty((num_points, 3), dtype=np.float64)
        rgb = np.empty((num_points, 3), dtype=np.uint8)
        for i in range(num_points):
            data = _read(fh, "<Q3d3Bd")  # id, xyz, rgb, reprojection error
            xyz[i] = data[1:4]
            rgb[i] = data[4:7]
            (track_length,) = _read(fh, "<Q")
            # track = which images observe this point — not needed, skip.
            fh.seek(track_length * 8, 1)
    return xyz, rgb
