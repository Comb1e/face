"""Topology-preserving OBJ round trip for Blender hand correction."""

from pathlib import Path
import json
import numpy as np
from .config import CONTROLS
from .geometry import save_bundle, single_shapes


def write_obj(path, vertices, faces):
    with Path(path).open("w", encoding="utf-8") as f:
        for x, y, z in vertices:
            f.write(f"v {x:.9g} {y:.9g} {z:.9g}\n")
        for a, b, c in faces:
            f.write(f"f {a + 1} {b + 1} {c + 1}\n")


def read_obj(path):
    vertices = []
    faces = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            vertices.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            faces.append([int(x.split("/")[0]) - 1 for x in line.split()[1:]])
    if any(len(f) != 3 for f in faces):
        raise ValueError("Triangular FLAME topology is required")
    return np.array(vertices, dtype=np.float32), np.array(faces, dtype=np.int64)


def export_shapes(rig_path, out):
    """Control files hold linear deltas; a self-pair arc term lives in its corrective."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(rig_path, allow_pickle=False) as rig:
        neutral, faces = rig["neutral"], rig["faces"]
        write_obj(out / "neutral.obj", neutral, faces)
        for name, delta in zip(CONTROLS, rig["deltas"]):
            write_obj(out / (name + ".obj"), neutral + delta, faces)
        for i, delta in enumerate(rig["correctives"]):
            write_obj(out / f"corrective_{i:02}.obj", neutral + delta, faces)


def import_shapes(rig_path, folder, out):
    with np.load(rig_path, allow_pickle=False) as f:
        arrays = {k: f[k].copy() for k in f.files if k != "metadata"}
        metadata = json.loads(str(f["metadata"]))
    mapping = {name: ("deltas", i) for i, name in enumerate(CONTROLS)}
    mapping.update(
        {
            f"corrective_{i:02}": ("correctives", i)
            for i in range(len(arrays["correctives"]))
        }
    )
    updated = []
    for file in sorted(Path(folder).glob("*.obj")):
        if file.stem == "neutral":
            continue
        if file.stem not in mapping:
            raise ValueError(f"Unrecognized shape: {file.stem}")
        vertices, faces = read_obj(file)
        if vertices.shape != arrays["neutral"].shape or not np.array_equal(
            faces, arrays["faces"]
        ):
            raise ValueError(f"Topology/order changed in {file.name}")
        field, index = mapping[file.stem]
        arrays[field][index] = vertices - arrays["neutral"]
        updated.append(file.stem)
    if not updated:
        raise ValueError("No recognized correction files")
    full = single_shapes(
        arrays["deltas"], arrays["correctives"], arrays["corrective_pairs"]
    )
    lm = (
        (arrays["neutral"][None] + full)[:, arrays["lmk_triangles"]]
        * arrays["lmk_bary"][None, :, :, None]
    ).sum(-2)
    metadata["landmark_rms_m"] = np.sqrt(
        ((lm - arrays["target_landmarks"]) ** 2).sum(-1).mean(-1)
    ).tolist()
    metadata["calibrated"] = False
    metadata["hand_corrected"] = updated
    save_bundle(out, arrays, metadata)
    return updated
