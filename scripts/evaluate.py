"""CLI: PSNR/SSIM/LPIPS at the paper's matched protocol. Logic in src/evaluate.py.

Usage: uv run python scripts/evaluate.py <checkpoint.pt> <scene_dir>
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluate import evaluate

if __name__ == "__main__":
    result = evaluate(sys.argv[1], sys.argv[2])
    for k, v in result.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
