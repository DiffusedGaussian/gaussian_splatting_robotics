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
        "pygltflib",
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


@app.function(
    image=image, gpu="L4", timeout=3600, volumes={VOLUME_PATH: volume}
)
def debug_train(iterations: int = 4000, downscale: int = 4) -> dict:
    """Phase 6: cheap correctness run at reduced resolution. Health checks:
    loss falls, PSNR climbs, Gaussian count grows then stabilizes."""
    import io
    import json

    import cv2
    import torch

    from src.cameras import load_scene
    from src.data import prepare_views
    from src.gaussians import GaussianModel
    from src.train import build_optimizer, render_view, sh_degree_at, train

    device = torch.device("cuda")
    scene = load_scene(f"{VOLUME_PATH}/truck")
    train_views = prepare_views(scene.train_cameras, device, downscale)
    test_views = prepare_views(scene.test_cameras, device, downscale)

    g = GaussianModel.from_sfm_points(scene.points_xyz, scene.points_rgb).to(device)
    optimizer = build_optimizer(g, scene.extent)
    history = train(
        g, optimizer, train_views, scene.extent, iterations, test_views=test_views
    )

    # Big + durable -> Volume (committed); small + wanted-now -> return value.
    torch.save(
        {"model": g.state_dict(), "iterations": iterations, "downscale": downscale},
        f"{VOLUME_PATH}/checkpoints_debug.pt",
    )
    volume.commit()

    renders = {}
    for view in test_views[:2]:
        with torch.no_grad():
            img, _ = render_view(g, view, sh_degree_at(iterations))
        bgr = cv2.cvtColor(
            (img.clamp(0, 1).cpu().numpy() * 255).astype("uint8"), cv2.COLOR_RGB2BGR
        )
        renders[view.name] = cv2.imencode(".png", bgr)[1].tobytes()
    return {"history": json.dumps(history), "renders": renders}


@app.function(
    image=image,
    gpu="L40S",
    timeout=2 * 3600,
    volumes={VOLUME_PATH: volume},
    # Retries are safe because the function resumes from the rolling
    # checkpoint on entry — a preempted run loses at most 5000 steps.
    retries=modal.Retries(max_retries=2),
)
def full_train(
    iterations: int = 30_000, downscale: int = 1, absgrad: bool = False
) -> dict:
    """Phase 8 (absgrad=False) / Phase 9 ablation (absgrad=True): full-res run.

    absgrad=True swaps the §5.2 densification signal for AbsGS's absolute
    per-pixel gradient sum (see src/densify.py ABSGRAD_THRESHOLD) — everything
    else (loss, LRs, SH schedule, clone/split/prune logic) is identical, so
    any PSNR/census delta against the absgrad=False run isolates that one
    change.
    """
    import io
    import json
    import os

    import cv2
    import torch

    from src.cameras import load_scene
    from src.data import prepare_views
    from src.densify import DensityController
    from src.gaussians import GaussianModel
    from src.train import build_optimizer, render_view, sh_degree_at, train

    device = torch.device("cuda")
    scene = load_scene(f"{VOLUME_PATH}/truck")
    train_views = prepare_views(scene.train_cameras, device, downscale)
    test_views = prepare_views(scene.test_cameras, device, downscale)

    ckpt_name = "ablation_absgrad.pt" if absgrad else "full_run.pt"
    ckpt_path = f"{VOLUME_PATH}/checkpoints/{ckpt_name}"
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        g = GaussianModel(**ckpt["model"]).to(device)
        optimizer = build_optimizer(g, scene.extent)
        optimizer.load_state_dict(ckpt["optimizer"])
        ctrl = DensityController(len(g), device)
        for k, v in ckpt["ctrl"].items():
            setattr(ctrl, k, v.to(device))
        start_step = ckpt["step"] + 1
        print(f"resuming from step {ckpt['step']} ({len(g):,} Gaussians)")
    else:
        g = GaussianModel.from_sfm_points(scene.points_xyz, scene.points_rgb).to(device)
        optimizer = build_optimizer(g, scene.extent)
        ctrl, start_step = DensityController(len(g), device), 1

    def save_checkpoint(step: int, ctrl: DensityController):
        os.makedirs(f"{VOLUME_PATH}/checkpoints", exist_ok=True)
        torch.save(
            {
                "step": step,
                "model": {k: v.detach() for k, v in g.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "ctrl": {
                    "grad_accum": ctrl.grad_accum,
                    "num_obs": ctrl.num_obs,
                    "max_radii": ctrl.max_radii,
                },
            },
            ckpt_path,
        )
        volume.commit()
        print(f"checkpoint saved at step {step}")

    history = train(
        g,
        optimizer,
        train_views,
        scene.extent,
        iterations,
        test_views=test_views,
        start_step=start_step,
        ctrl=ctrl,
        checkpoint_every=5000,
        checkpoint_fn=save_checkpoint,
        absgrad=absgrad,
    )
    save_checkpoint(iterations, ctrl)

    renders = {}
    for view in test_views[:2]:
        with torch.no_grad():
            img, _ = render_view(g, view, sh_degree_at(iterations))
        bgr = cv2.cvtColor(
            (img.clamp(0, 1).cpu().numpy() * 255).astype("uint8"), cv2.COLOR_RGB2BGR
        )
        renders[view.name] = cv2.imencode(".png", bgr)[1].tobytes()
    return {"history": json.dumps(history), "renders": renders}


@app.local_entrypoint()
def main():
    print(smoke_test.remote())


def _save_train_result(result: dict, out_dir: str):
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "history.json").write_text(result["history"])
    for name, png in result["renders"].items():
        (out / f"render_{name}.png").write_bytes(png)
    print(f"saved history + {len(result['renders'])} renders to {out}/")


@app.local_entrypoint()
def run_full_train(iterations: int = 30_000, downscale: int = 1):
    _save_train_result(full_train.remote(iterations, downscale), "output/full")


@app.local_entrypoint()
def run_ablation_absgrad(iterations: int = 30_000, downscale: int = 1):
    """Same run as Phase 8, only the densification gradient signal changes
    (see ABSGRAD_THRESHOLD in src/densify.py). Writes to a separate
    checkpoint/output dir so it never overwrites the Phase 8 baseline."""
    result = full_train.remote(iterations, downscale, absgrad=True)
    _save_train_result(result, "output/ablation_absgrad")


@app.local_entrypoint()
def run_debug_train(iterations: int = 4000, downscale: int = 4):
    from pathlib import Path

    result = debug_train.remote(iterations, downscale)
    out = Path("output/debug")
    out.mkdir(parents=True, exist_ok=True)
    (out / "history.json").write_text(result["history"])
    for name, png in result["renders"].items():
        (out / f"render_{name}.png").write_bytes(png)
    print(f"saved history + {len(result['renders'])} renders to {out}/")


@app.local_entrypoint()
def sanity_render(camera_index: int = 0):
    """Save the untrained render next to the ground-truth photo locally."""
    from pathlib import Path

    png = render_untrained.remote(camera_index)
    out = Path("output/sanity")
    out.mkdir(parents=True, exist_ok=True)
    (out / "untrained_render.png").write_bytes(png)
    print(f"saved {out / 'untrained_render.png'}")


@app.function(image=image, gpu="T4", timeout=600, volumes={VOLUME_PATH: volume})
def evaluate_checkpoint(checkpoint_name: str = "full_run.pt") -> dict:
    """Phase 9: PSNR/SSIM/LPIPS at the paper's matched 1600px-width protocol."""
    from src.evaluate import evaluate

    return evaluate(
        f"{VOLUME_PATH}/checkpoints/{checkpoint_name}", f"{VOLUME_PATH}/truck"
    )


@app.local_entrypoint()
def run_evaluate(checkpoint_name: str = "full_run.pt"):
    result = evaluate_checkpoint.remote(checkpoint_name)
    for k, v in result.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")


@app.function(image=image, volumes={VOLUME_PATH: volume})
def export_checkpoint(checkpoint_name: str = "full_run.pt", fmt: str = "ply") -> bytes:
    """Phase 9: export a checkpoint to .ply (universally supported) or .glb
    (KHR_gaussian_splatting, Release-Candidate spec — see src/export.py)."""
    import tempfile

    from src.export import export_glb, export_ply

    export_fn = export_glb if fmt == "glb" else export_ply
    with tempfile.NamedTemporaryFile(suffix=f".{fmt}") as tmp:
        export_fn(f"{VOLUME_PATH}/checkpoints/{checkpoint_name}", tmp.name)
        return open(tmp.name, "rb").read()


@app.local_entrypoint()
def run_export(checkpoint_name: str = "full_run.pt", fmt: str = "ply"):
    from pathlib import Path

    data = export_checkpoint.remote(checkpoint_name, fmt)
    out = Path(f"output/truck.{fmt}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    print(f"wrote {len(data):,} bytes to {out}")
