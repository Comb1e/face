"""Blender: --background --python tools/blender_rig.py -- --rig PATH --out PATH.blend.

Only creates its own FaceResearch collection. The output must not exist.
Use face export-shapes/import-shapes for a topology-preserving correction round trip.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import bpy
import numpy as np
from mathutils import Quaternion, Vector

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
    # A dedicated scene prevents the startup cube from obscuring this metre-scale
    # head, without deleting or hiding objects from an existing scene.
    scene = bpy.data.scenes.new("FaceResearchInspection")
    scene.collection.children.link(collection)
    collection.objects.link(obj)
    bpy.context.window.scene = scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.length_unit = "METERS"
    scene.view_layers[0].objects.active = obj
    obj.select_set(True)
    obj.shape_key_add(name="Basis")
    for name, delta in zip(meta["controls"], rig["deltas"]):
        key = obj.shape_key_add(name=name)
        key.data.foreach_set("co", (neutral + delta).flatten())
    for i, delta in enumerate(rig["correctives"]):
        key = obj.shape_key_add(name=f"corrective_{i:02}")
        key.data.foreach_set("co", (neutral + delta).flatten())
    obj["rig_sha256"] = hashlib.sha256(Path(args.rig).read_bytes()).hexdigest()
    obj["coordinates"] = "FLAME metres: +X right, +Y up, +Z forward"
    obj["corrective_pairs"] = json.dumps(
        [
            [meta["controls"][int(a)], meta["controls"][int(b)]]
            for a, b in rig["corrective_pairs"]
        ]
    )
    instructions = bpy.data.texts.new("FaceResearch.README")
    instructions.write(
        "Research rig inspection, not a trained face. Select FaceResearchHead, "
        "then Object Data Properties > Shape Keys. Set individual controls to "
        "0..1. Corrective keys are residuals: for each corrective_pairs entry, "
        "set its corrective weight to the product of the two control values. "
        "Gaze keys are intentionally zero: gaze is a separate runtime joint. "
        "Preserve topology and vertex order when correcting shapes. "
        "A self-pair corrective (for example jawOpen x jawOpen) holds the arc "
        "term, so the jawOpen key alone is not the full open pose.\n"
    )
    center = (neutral.min(0) + neutral.max(0)) / 2
    # Shape inspection is intentionally in Solid shading. No preview cameras are created.
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.shading.type = "SOLID"
                area.spaces.active.clip_start = 0.0001
                area.spaces.active.clip_end = 10.0
                view = area.spaces.active.region_3d
                # FLAME's Y-up coordinates face +Z, unlike Blender's front view.
                view.view_rotation = Quaternion((1.0, 0.0, 0.0, 0.0))
                view.view_location = Vector(center)
                view.view_distance = float(np.ptp(neutral, axis=0).max() * 1.8)
                view.view_perspective = "ORTHO"
    bpy.context.view_layer.update()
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
