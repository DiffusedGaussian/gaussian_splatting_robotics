"""CLI: export a checkpoint to .ply or .glb. Logic lives in src/export.py.

Usage: uv run python scripts/export.py <checkpoint.pt> <out.ply|out.glb>
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.export import export_glb, export_ply

if __name__ == "__main__":
    ckpt, out = sys.argv[1], sys.argv[2]
    (export_glb if out.endswith(".glb") else export_ply)(ckpt, out)
