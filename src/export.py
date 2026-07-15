"""Export a training checkpoint to .ply or .glb.

[infra] Phase 9 — see docs/plan.md.

.ply layout matches the official implementation's save_ply (raw parameter
values: log scales, logit opacity, unnormalized wxyz quaternions), which is
what SuperSplat / web splat viewers parse.

.glb uses the Khronos KHR_gaussian_splatting extension (Release Candidate as
of 2026 — not yet ratified, not yet supported by mainstream viewers/engines;
included as a forward-looking export path). Unlike .ply, this extension
specifies *activated* values: linear scale, sigmoid'd opacity, a
already-unit quaternion — i.e. exactly GaussianModel's activated properties,
not its raw optimized parameters.
"""

import numpy as np
import torch
from plyfile import PlyData, PlyElement


def export_ply(checkpoint_path: str, out_path: str) -> None:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    m = ckpt["model"]
    n = m["means"].shape[0]

    f_dc = m["sh_dc"].transpose(1, 2).flatten(1).numpy()  # (N, 3)
    f_rest = m["sh_rest"].transpose(1, 2).flatten(1).numpy()  # (N, 45)

    names = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(f_dc.shape[1])]
        + [f"f_rest_{i}" for i in range(f_rest.shape[1])]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    data = np.concatenate(
        [
            m["means"].numpy(),
            np.zeros((n, 3), dtype=np.float32),  # normals, unused
            f_dc,
            f_rest,
            m["opacity_logits"].numpy()[:, None],
            m["log_scales"].numpy(),
            m["quats"].numpy(),
        ],
        axis=1,
    ).astype(np.float32)

    vertices = np.rec.fromarrays(data.T, names=names, formats=["f4"] * len(names))
    PlyData([PlyElement.describe(vertices, "vertex")]).write(out_path)
    print(f"wrote {n:,} Gaussians to {out_path}")


# SH rest-coefficient count per degree: degree d has 2d+1 coefficients.
_SH_DEGREE_SIZES = [3, 5, 7]  # degrees 1, 2, 3


def export_glb(checkpoint_path: str, out_path: str) -> None:
    """KHR_gaussian_splatting export. One VEC3/VEC4/SCALAR accessor per
    attribute, each backed by its own buffer view into one binary blob —
    the glTF layout gsplat.studio-family viewers expect once the extension
    lands.
    """
    from pygltflib import (
        Accessor,
        Buffer,
        BufferView,
        GLTF2,
        Mesh,
        Node,
        Primitive,
        Scene,
    )

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    m = ckpt["model"]
    n = m["means"].shape[0]

    quats = torch.nn.functional.normalize(m["quats"], dim=-1).numpy().astype(np.float32)
    scales = torch.exp(m["log_scales"]).numpy().astype(np.float32)
    opacities = torch.sigmoid(m["opacity_logits"]).numpy().astype(np.float32)[:, None]
    positions = m["means"].numpy().astype(np.float32)
    sh_dc = m["sh_dc"][:, 0].numpy().astype(np.float32)  # (N, 3)
    sh_rest = m["sh_rest"].numpy().astype(np.float32)  # (N, 15, 3)

    # attribute name -> (data, VEC-width) in the order they'll be packed.
    attributes: list[tuple[str, np.ndarray, int]] = [
        ("POSITION", positions, 3),
        ("KHR_gaussian_splatting:ROTATION", quats, 4),
        ("KHR_gaussian_splatting:SCALE", scales, 3),
        ("KHR_gaussian_splatting:OPACITY", opacities, 1),
        ("KHR_gaussian_splatting:SH_DEGREE_0_COEF_0", sh_dc, 3),
    ]
    offset = 0
    for degree, count in enumerate(_SH_DEGREE_SIZES, start=1):
        for coef in range(count):
            attributes.append(
                (
                    f"KHR_gaussian_splatting:SH_DEGREE_{degree}_COEF_{coef}",
                    sh_rest[:, offset],
                    3,
                )
            )
            offset += 1

    gltf = GLTF2()
    blob = bytearray()
    accessor_indices = {}
    for i, (name, data, width) in enumerate(attributes):
        byte_offset = len(blob)
        blob.extend(data.tobytes())
        gltf.bufferViews.append(
            BufferView(buffer=0, byteOffset=byte_offset, byteLength=data.nbytes)
        )
        gltf.accessors.append(
            Accessor(
                bufferView=i,
                componentType=5126,  # FLOAT
                count=n,
                type={1: "SCALAR", 3: "VEC3", 4: "VEC4"}[width],
                min=data.min(axis=0).tolist() if width > 1 else [float(data.min())],
                max=data.max(axis=0).tolist() if width > 1 else [float(data.max())],
            )
        )
        accessor_indices[name] = i

    gltf.buffers.append(Buffer(byteLength=len(blob)))
    gltf.set_binary_blob(bytes(blob))
    gltf.meshes.append(
        Mesh(
            primitives=[
                Primitive(
                    attributes=accessor_indices,
                    mode=0,  # POINTS
                    extensions={
                        "KHR_gaussian_splatting": {
                            "kernel": "ellipse",
                            "colorSpace": "srgb_rec709_display",
                        }
                    },
                )
            ]
        )
    )
    gltf.nodes.append(Node(mesh=0))
    gltf.scenes.append(Scene(nodes=[0]))
    gltf.scene = 0
    gltf.extensionsUsed.append("KHR_gaussian_splatting")
    gltf.save(out_path)
    print(f"wrote {n:,} Gaussians to {out_path} (KHR_gaussian_splatting, RC spec)")
