"""Modal deployment: container image, data/checkpoint Volume, GPU-backed
training function.

[learning] Phase 7 — see docs/plan.md.
"""

import modal

app = modal.App("gaussian-splatting")

# Layer order = slow/stable first, so image edits only rebuild the tail.
# torch cu124 wheels bundle the CUDA runtime and gsplat ships a prebuilt
# wheel for pt24cu124/py3.10, so no CUDA toolkit and no compile step.
image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch==2.4.1",
        "torchvision==0.19.1",
        index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "gsplat==1.5.3",
        index_url="https://docs.gsplat.studio/whl/pt24cu124",
        extra_index_url="https://pypi.org/simple",
    )
    .pip_install(
        "numpy",
        "scipy",
        "opencv-python-headless",
        "plyfile",
        "tqdm",
        "torchmetrics",
        "lpips",
    )
    # Local code ships with every run (not baked into a layer), so edits to
    # src/ never trigger an image rebuild.
    .add_local_python_source("src")
)

# Persistent storage: dataset + checkpoints survive across containers.
volume = modal.Volume.from_name("gaussian-splatting-data", create_if_missing=True)
VOLUME_PATH = "/vol"


@app.function(image=image, gpu="T4", timeout=300)
def smoke_test() -> str:
    """Verify the CUDA stack end-to-end: rasterize random Gaussians."""
    import time

    import torch
    from gsplat import rasterization

    device = torch.device("cuda")
    lines = [
        f"torch {torch.__version__}, gsplat OK",
        f"GPU: {torch.cuda.get_device_name(0)}",
    ]

    n = 100_000
    means = torch.randn(n, 3, device=device) * 2
    quats = torch.nn.functional.normalize(torch.randn(n, 4, device=device), dim=-1)
    scales = torch.rand(n, 3, device=device) * 0.02
    opacities = torch.rand(n, device=device)
    colors = torch.rand(n, 3, device=device)
    viewmat = torch.eye(4, device=device)[None]
    viewmat[0, 2, 3] = 8.0  # camera 8 units back
    K = torch.tensor(
        [[[500.0, 0, 256], [0, 500.0, 256], [0, 0, 1]]], device=device
    )

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    img, alpha, meta = rasterization(
        means, quats, scales, opacities, colors, viewmat, K, width=512, height=512
    )
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    lines.append(f"rasterized {n:,} Gaussians -> {tuple(img.shape)} in {ms:.1f} ms")
    return "\n".join(lines)


@app.function(
    image=image, gpu="T4", timeout=600, volumes={VOLUME_PATH: volume}
)
def render_untrained(camera_index: int = 0) -> bytes:
    """Phase 3 sanity check: rasterize the just-initialized Gaussians for one
    training camera. Verifies camera conventions + data plumbing end-to-end.
    Returns a PNG of the render."""
    import cv2
    import numpy as np
    import torch
    from gsplat import rasterization

    from src.cameras import load_scene
    from src.gaussians import GaussianModel

    device = torch.device("cuda")
    scene = load_scene(f"{VOLUME_PATH}/truck")
    g = GaussianModel.from_sfm_points(scene.points_xyz, scene.points_rgb).to(device)
    cam = scene.train_cameras[camera_index]
    print(f"{len(g):,} Gaussians -> camera {cam.name} ({cam.width}x{cam.height})")

    viewmat = torch.tensor(cam.viewmat, dtype=torch.float32, device=device)[None]
    K = torch.tensor(cam.K, dtype=torch.float32, device=device)[None]
    with torch.no_grad():
        img, _, _ = rasterization(
            g.means,
            g.quats,
            g.scales,
            g.opacities,
            g.sh_coeffs,
            viewmat,
            K,
            width=cam.width,
            height=cam.height,
            sh_degree=0,  # only the DC term is initialized
        )
    img = (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    ok, png = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    assert ok
    return png.tobytes()


@app.local_entrypoint()
def main():
    print(smoke_test.remote())


@app.local_entrypoint()
def sanity_render(camera_index: int = 0):
    """Save the untrained render next to the ground-truth photo locally."""
    from pathlib import Path

    png = render_untrained.remote(camera_index)
    out = Path("output/sanity")
    out.mkdir(parents=True, exist_ok=True)
    (out / "untrained_render.png").write_bytes(png)
    print(f"saved {out / 'untrained_render.png'}")
