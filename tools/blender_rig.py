"""Blender: --background --python tools/blender_rig.py -- --rig PATH --out PATH.blend.

Only creates its own FaceResearch collection. The output must not exist.
Use face export-shapes/import-shapes for a topology-preserving correction round trip.
"""

import argparse
import json
from pathlib import Path
import sys
import bpy
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--rig", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
out = Path(args.out).resolve()
if out.exists():
    raise FileExistsError(f"Refusing to overwrite {out}")
if bpy.data.collections.get("FaceResearch"):
    raise RuntimeError(
        "FaceResearch collection already exists; use a fresh Blender session"
    )
with np.load(args.rig, allow_pickle=False) as rig:
    meta = json.loads(str(rig["metadata"]))
    neutral = rig["neutral"]
    faces = rig["faces"]
    mesh = bpy.data.meshes.new("FaceResearchMesh")
    mesh.from_pydata(neutral.tolist(), [], faces.tolist())
    mesh.update()
    obj = bpy.data.objects.new("FaceResearchHead", mesh)
    collection = bpy.data.collections.new("FaceResearch")
    bpy.context.scene.collection.children.link(collection)
    collection.objects.link(obj)
    obj.shape_key_add(name="Basis")
    for name, delta in zip(meta["controls"], rig["deltas"]):
        key = obj.shape_key_add(name=name)
        key.data.foreach_set("co", (neutral + delta).flatten())
    for i, delta in enumerate(rig["correctives"]):
        key = obj.shape_key_add(name=f"corrective_{i:02}")
        key.data.foreach_set("co", (neutral + delta).flatten())
    # Shape inspection is intentionally in Solid shading. No preview cameras are created.
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.shading.type = "SOLID"
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out))
    print(
        json.dumps(
            {
                "output": str(out),
                "vertices": len(mesh.vertices),
                "triangles": len(mesh.polygons),
                "shape_keys": len(obj.data.shape_keys.key_blocks),
                "dimensions_m": list(obj.dimensions),
            }
        )
    )
