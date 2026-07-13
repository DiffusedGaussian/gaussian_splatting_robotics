"""Camera intrinsics/extrinsics and scene loading.

[infra] Phase 1 — see docs/plan.md.

Conventions: COLMAP stores world-to-camera rotation as a quaternion (qw, qx,
qy, qz) plus translation t, such that x_cam = R @ x_world + t. gsplat's
rasterizer takes exactly this world-to-camera ("viewmat") 4x4, so no
convention flip is needed.

Train/test split: every 8th image is held out for evaluation, following the
Mip-NeRF 360 protocol the paper uses (§7).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .colmap_loader import (
    read_cameras_binary,
    read_images_binary,
    read_points3d_binary,
)


def qvec_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


@dataclass
class Camera:
    name: str
    image_path: Path
    width: int
    height: int
    K: np.ndarray  # (3,3) intrinsics
    viewmat: np.ndarray  # (4,4) world-to-camera

    @property
    def cam_center(self) -> np.ndarray:
        """Camera position in world coordinates: -R^T @ t."""
        R, t = self.viewmat[:3, :3], self.viewmat[:3, 3]
        return -R.T @ t


def _intrinsics_matrix(model: str, params: np.ndarray) -> np.ndarray:
    if model == "SIMPLE_PINHOLE":
        f, cx, cy = params
        fx = fy = f
    elif model == "PINHOLE":
        fx, fy, cx, cy = params
    else:
        raise ValueError(
            f"Camera model {model} has distortion; undistort with COLMAP first."
        )
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


@dataclass
class Scene:
    train_cameras: list[Camera]
    test_cameras: list[Camera]
    points_xyz: np.ndarray  # (N,3) sparse SfM points
    points_rgb: np.ndarray  # (N,3) uint8

    @property
    def extent(self) -> float:
        """Scene scale = 1.1 x the radius of the camera rig (max distance of
        any camera center from their centroid). Position learning rates are
        expressed in world units, so they are multiplied by this — the same
        config then works for a 2-unit tabletop and a 200-unit street.
        """
        centers = np.stack([c.cam_center for c in self.train_cameras])
        centroid = centers.mean(axis=0)
        return 1.1 * float(np.linalg.norm(centers - centroid, axis=1).max())


def load_scene(scene_dir: str | Path, test_every: int = 8) -> Scene:
    scene_dir = Path(scene_dir)
    sparse = scene_dir / "sparse" / "0"
    colmap_cameras = read_cameras_binary(sparse / "cameras.bin")
    colmap_images = read_images_binary(sparse / "images.bin")
    xyz, rgb = read_points3d_binary(sparse / "points3D.bin")

    cameras = []
    for img in sorted(colmap_images.values(), key=lambda im: im.name):
        cam = colmap_cameras[img.camera_id]
        viewmat = np.eye(4)
        viewmat[:3, :3] = qvec_to_rotmat(img.qvec)
        viewmat[:3, 3] = img.tvec
        cameras.append(
            Camera(
                name=img.name,
                image_path=scene_dir / "images" / img.name,
                width=cam.width,
                height=cam.height,
                K=_intrinsics_matrix(cam.model, cam.params),
                viewmat=viewmat,
            )
        )

    train = [c for i, c in enumerate(cameras) if i % test_every != 0]
    test = [c for i, c in enumerate(cameras) if i % test_every == 0]
    return Scene(train, test, xyz, rgb)
