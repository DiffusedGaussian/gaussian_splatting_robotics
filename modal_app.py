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


@app.local_entrypoint()
def main():
    print(smoke_test.remote())
